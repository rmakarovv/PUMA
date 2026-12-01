"""Matched ordinary MDLM / PUMA / E fine-tuning on two allocated GPUs.

With --resume, an existing run folder is continued from its newest checkpoint (see prepare_resume)."""
import argparse
from collections import Counter
from datetime import timedelta
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import time
import traceback

import torch
import torch.distributed as dist

# Initialize before the pinned dLLM logger imports Accelerate. Visibility is
# inherited unchanged; LOCAL_RANK selects within the two allocated devices.
if __name__ == "__main__":
    if not os.environ.get("SLURM_JOB_ID") or int(os.environ.get("WORLD_SIZE", "0")) != 2:
        raise RuntimeError("Use torchrun with two workers inside a Slurm allocation")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError("Expected two GPUs allocated by Slurm")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(minutes=60),
                            device_id=torch.device("cuda", int(os.environ["LOCAL_RANK"])))

from puma_adapter import ROOT, PUMATrainer, gathered, parameter_digest, verify_puma_checkpoint
from datasets import load_from_disk
from transformers import AutoModelForMaskedLM, AutoTokenizer, TrainerCallback, set_seed
from mdlm_support import REFERENCE, atomic_json, sha256, verify_reference
from mdlm_trainer import MDLMConfig
from model_loader import register_checkpoint
from evaluate import check_model, wilson_interval
from evaluation import evaluate_distributed, read_jsonl
from telemetry import GPUMonitor, append_json
from validation import validate_loss


class Monitor(TrainerCallback):
    """Training callback that times each update, logs throughput, memory and masked-token statistics,
    runs the GSM8K and TinyGSM evaluations, and stops the run at its wall-time reserve.
    """
    def __init__(self, out, trainer, inference_model, tokenizer, test_rows, monitor_rows, protocol, cfg, gpu):
        """Keep handles to the trainer, the separate model used for generation, the evaluation rows and GPU telemetry."""
        self.out, self.trainer, self.inference_model = out, trainer, inference_model
        self.tokenizer, self.test_rows, self.monitor_rows = tokenizer, test_rows, monitor_rows
        self.protocol, self.cfg, self.gpu = protocol, cfg, gpu
        self.rank, self.device = dist.get_rank(), trainer.args.device
        self.original_digest = parameter_digest(trainer.model)
        self.curve, self.full_curve = [], []
        self.previous_examples = trainer.presentations
        self.previous_fresh = trainer.source.draws
        self.previous_observations = trainer.observations.copy()
        self.started = time.monotonic()
        self.wall_stop = False
        self.validation_rows = read_jsonl(ROOT / cfg["data_directory"] / "validation.jsonl")
        self.loss_curve = []

    def on_train_begin(self, args, state, control, **kwargs):
        """Record the counters at the start (or resume) so the per-update deltas are exact."""
        self.previous_examples = self.trainer.presentations
        self.previous_fresh = self.trainer.source.draws
        self.previous_observations = self.trainer.observations.copy()
        torch.cuda.reset_peak_memory_stats(self.device)
        self.gpu.sample("training_begin", state.global_step, physical=True)

    def on_step_begin(self, args, state, control, **kwargs):
        """Start the timer of one update once the GPU is idle."""
        torch.cuda.synchronize(self.device)
        self.step_started = time.monotonic()

    def on_step_end(self, args, state, control, **kwargs):
        """Append one throughput.jsonl row, check at step 2 that both DDP replicas updated identically, and request
        a checkpoint at the end or when stop_training_after_seconds is reached.
        """
        # AdvancePool is registered before this callback, so timings include
        # chain movement, fresh-row loading and the optimizer's real state.
        torch.cuda.synchronize(self.device)
        trainer = self.trainer
        observation = {key: value - self.previous_observations.get(key, 0)
                       for key, value in trainer.observations.items()}
        stats = gathered(dict(
            rank=self.rank, examples=trainer.presentations-self.previous_examples,
            fresh_rows=trainer.source.draws-self.previous_fresh,
            fresh_rows_loaded=trainer.source.draws, unique_rows_loaded=int(trainer.source.seen.sum()),
            seconds=time.monotonic()-self.step_started, observations=observation))
        self.previous_examples, self.previous_fresh = trainer.presentations, trainer.source.draws
        self.previous_observations = trainer.observations.copy()
        total, seconds = sum(x["examples"] for x in stats), max(x["seconds"] for x in stats)
        if total != self.cfg["effective_batch_size"]:
            raise RuntimeError(f"Unexpected effective batch: {total}")
        combined = Counter()
        for row in stats:
            combined.update(row["observations"])
        record = dict(step=state.global_step, state_presentations=total,
                      cumulative_state_presentations=state.global_step*total,
                      fresh_rows_this_update=sum(x["fresh_rows"] for x in stats),
                      fresh_rows_loaded=sum(x["fresh_rows_loaded"] for x in stats),
                      unique_rows_loaded=sum(x["unique_rows_loaded"] for x in stats),
                      compute_seconds=seconds, state_presentations_per_second=total/seconds,
                      algorithm=self.cfg["algorithm"],
                      puma_token_quota=trainer.pool.K if self.cfg["algorithm"] == "puma" else None,
                      puma_stages=trainer.pool.num_stages if self.cfg["algorithm"] in ("puma", "e") else None,
                      fresh_dataset_passes=sum(x["fresh_rows_loaded"] for x in stats)/self.cfg["train_examples"],
                      **dict(combined))
        self.gpu.sample("optimizer_step", state.global_step,
                        physical=state.global_step <= 3 or state.global_step % self.cfg["logging_steps"] == 0)
        if self.rank == 0:
            append_json(self.out / "throughput.jsonl", record)
        if state.global_step == 2:
            digests = gathered(parameter_digest(trainer.model))
            if len(set(digests)) != 1 or digests[0] == self.original_digest:
                raise RuntimeError("DDP replicas did not update identically")
            if not trainer.optimizer.state:
                raise RuntimeError("Optimizer state was not initialized")
            if self.rank == 0:
                atomic_json(self.out / "gpu_training_check.json", dict(
                    passed=True, step=2, backend=dist.get_backend(), effective_batch=total,
                    both_replicas_updated_identically=True, inference_model_resident=True,
                    optimizer_initialized=True, puma_buffer_size_per_rank=trainer.pool_size))
            if not self.cfg.get("benchmark", False):
                control.should_save = True
        if state.global_step == state.max_steps and not self.cfg.get("benchmark", False):
            control.should_save = True
        if not self.cfg.get("benchmark", False) and time.monotonic()-self.started >= self.cfg["stop_training_after_seconds"]:
            self.wall_stop = True
            control.should_training_stop = True
            control.should_save = True

    def on_log(self, args, state, control, logs=None, **kwargs):
        """Fail on non-finite metrics, append the HF training metrics and update status.json."""
        logs = logs or {}
        if any(isinstance(v, (int, float)) and not math.isfinite(v) for v in logs.values()):
            raise RuntimeError(f"Non-finite metrics: {logs}")
        if self.rank == 0:
            append_json(self.out / "training_metrics.jsonl", dict(step=state.global_step, **logs))
            atomic_json(self.out / "status.json", dict(phase="training", complete=False,
                        step=state.global_step, elapsed_seconds=time.monotonic()-self.started, **logs))

    def on_save(self, args, state, control, **kwargs):
        """Check the saved checkpoint and run the evaluation at every evaluation step and at the end."""
        if self.cfg.get("benchmark", False):
            return
        dist.barrier()
        verify_puma_checkpoint(Path(args.output_dir) / f"checkpoint-{state.global_step}", args.world_size)
        if state.global_step % self.cfg["evaluation_steps"] == 0 or state.global_step == state.max_steps or self.wall_stop:
            full = len(self.monitor_rows) == len(self.test_rows) or (
                (state.global_step == state.max_steps or self.wall_stop) and self.cfg["full_gsm8k_at_end"])
            self.run_validation(state.global_step, full=full)

    def run_validation(self, step, full=False):
        """Evaluate the current weights: TinyGSM holdout loss, then GSM8K generation on all questions (full) or on the
        fixed monitoring subset, and update the curves and the run's REPORT.md.
        """
        rows = self.test_rows if full else self.monitor_rows
        if self.rank == 0:
            atomic_json(self.out / "status.json", dict(phase="gsm8k_generation", complete=False,
                        step=step, evaluation_examples=len(rows)))
        with torch.random.fork_rng(devices=[self.device.index]):
            self.inference_model.load_state_dict(self.trainer.model.state_dict(), strict=True)
            loss_metrics = validate_loss(self.inference_model, self.tokenizer, self.validation_rows,
                                         self.device, self.cfg["validation_seed"], step)
            self.loss_curve.append(loss_metrics)
            if self.rank == 0:
                atomic_json(self.out / "tinygsm_validation_curve.json", self.loss_curve)
            path = self.out / "gsm8k" / f"step_{step:06d}"
            result = evaluate_distributed(self.inference_model, self.tokenizer, rows, self.protocol,
                path, step, "GSM8K test" if full else "GSM8K fixed monitoring subset", self.device)
        result["elapsed_run_seconds"] = time.monotonic()-self.started
        self.gpu.sample("validation_complete", step, physical=True)
        if self.rank == 0:
            if full:
                self.full_curve.append(result)
                atomic_json(self.out / "gsm8k_full_curve.json", self.full_curve)
                subset_ids = {row["row_id"] for row in self.monitor_rows}
                subset = [r for r in read_jsonl(path / "predictions.jsonl") if r["row_id"] in subset_ids]
                correct = sum(r["status"] == "correct" for r in subset)
                monitor_result = dict(result, examples=len(subset), expected_examples=len(subset),
                    correct=correct, accuracy=correct/len(subset),
                    accuracy_wilson_95=wilson_interval(correct, len(subset)),
                    status_counts=dict(Counter(r["status"] for r in subset)),
                    numeric_program_rate=sum(r["predicted_number"] is not None for r in subset)/len(subset),
                    syntax_valid_rate=sum(r["syntax_valid_after_extraction"] for r in subset)/len(subset),
                    mean_completion_tokens=sum(r["completion_tokens_before_stop"] for r in subset)/len(subset),
                    no_stop_token_rate=sum(not r["has_stop_token"] for r in subset)/len(subset),
                    elapsed_seconds=None, derived_from_full_evaluation=str(path),
                    split="GSM8K fixed monitoring subset (from complete test evaluation)")
            else:
                monitor_result = result
            self.curve.append(monitor_result)
            atomic_json(self.out / "gsm8k_monitor_curve.json", self.curve)
            from report import write_report
            write_report(self.out)
        return result


def prepare_resume(out, cfg):
    """Reopen a run folder for --resume (rank 0 only) and record why in resume_<n>.json.

    A run that its wall-time reserve stopped before max_steps gets checkpoint-final moved back to
    training/checkpoint-<step>. A resume job that died before training is simply retried. Either way
    the newest checkpoint must be the last step in throughput.jsonl and must already have its GSM8K
    evaluation, so no step or evaluation is lost or repeated. The previous job's training_result,
    runtime and preflight files are kept under a _job<id> suffix. Only stop_training_after_seconds
    may differ from the run's config.json. status.json then names the checkpoint for every rank.
    """
    status = json.loads((out / "status.json").read_text())
    saved = json.loads((out / "config.json").read_text())
    differing = sorted(k for k in set(saved) | set(cfg) if saved.get(k) != cfg.get(k))
    if set(differing) - {"stop_training_after_seconds"}:
        raise ValueError(f"Resume config differs from the run's config.json in {differing}")
    previous_job = json.loads((out / "runtime.json").read_text())["slurm_job_id"] if (out / "runtime.json").exists() else "unknown"
    result = json.loads((out / "training_result.json").read_text()) if (out / "training_result.json").exists() else None
    if status.get("phase") == "complete":
        if result is None or result.get("stop_reason") != "wall_time_reserve" or result["steps"] >= cfg["max_steps"]:
            raise ValueError("Only a run stopped early by its wall-time reserve can be resumed")
        target = out / "training" / f"checkpoint-{result['steps']}"
        if target.exists():
            raise FileExistsError(f"{target} already exists")
        (out / "checkpoint-final").rename(target)
    elif (out / "checkpoint-final").exists():
        raise ValueError(f"Unexpected checkpoint-final in a run with phase {status.get('phase')}")
    checkpoints = sorted((out / "training").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if not checkpoints:
        raise FileNotFoundError("No checkpoint to resume from")
    checkpoint, step = checkpoints[-1], int(checkpoints[-1].name.split("-")[1])
    verify_puma_checkpoint(checkpoint, cfg["world_size"])
    if json.loads((checkpoint / "trainer_state.json").read_text())["global_step"] != step:
        raise ValueError(f"{checkpoint} does not hold step {step}")
    logged = [json.loads(line)["step"] for line in (out / "throughput.jsonl").read_text().splitlines()]
    if logged[-1] != step or len(logged) != step or logged != list(range(1, step + 1)):
        raise ValueError(f"throughput.jsonl ends at step {logged[-1]}, the newest checkpoint is {step}")
    if json.loads((out / "gsm8k_monitor_curve.json").read_text())[-1]["step"] != step:
        raise ValueError(f"Step {step} has no completed GSM8K evaluation")
    for path in [out / "training_result.json", out / "runtime.json", *out.glob("preflight_rank_?.json")]:
        if path.exists():
            path.rename(path.with_name(f"{path.stem}_job{previous_job}.json"))
    index = len(list(out.glob("resume_*.json"))) + 1
    record = dict(index=index, slurm_job_id=os.environ.get("SLURM_JOB_ID"), started=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                  script=str(Path(__file__).resolve().relative_to(ROOT)),
                  from_step=step, checkpoint=str(checkpoint), max_steps=cfg["max_steps"], previous_job=previous_job,
                  previous_phase=status.get("phase"), previous_stop_reason=result and result.get("stop_reason"),
                  config_differences={k: dict(run=saved.get(k), resume=cfg.get(k)) for k in differing})
    atomic_json(out / f"resume_{index}.json", record)
    atomic_json(out / "status.json", dict(phase="resuming", complete=False, step=step,
                resume_checkpoint=str(checkpoint), resume_index=index))


def run(opts):
    """Load the config, data and model, build the MDLM, PUMA or E trainer, train with periodic evaluation and save the
    final checkpoint and training_result.json.
    """
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    cfg = json.loads(opts.config.read_text())
    assert cfg["world_size"] == world == 2 and cfg["training_mode"] == "full"
    assert cfg["training_padding"] == "max_length" and cfg["max_sequence_length"] == 512
    assert cfg["effective_batch_size"] == world*cfg["train_batch_size_per_gpu"]*cfg["gradient_accumulation_steps"]
    assert cfg["algorithm"] in ("puma", "mdlm", "e")
    assert cfg["collapse"] == (cfg["algorithm"] == "puma")
    assert cfg["right_shift_logits"] is False and cfg["ema"] is False
    opts.out_dir.mkdir(parents=True, exist_ok=True)
    data_path = ROOT / cfg["data_directory"]
    resume = None
    if opts.resume:
        if rank == 0:
            prepare_resume(opts.out_dir, cfg)
        dist.barrier()
        resume = json.loads((opts.out_dir / "status.json").read_text())
        resume = json.loads((opts.out_dir / f"resume_{resume['resume_index']}.json").read_text())
    if rank == 0:
        if not resume and ((opts.out_dir / "training").exists() or (opts.out_dir / "source").exists()):
            raise FileExistsError("Refusing to overwrite an existing training run")
        verify_reference()
        origin = json.loads((Path(__file__).parent / "ORIGIN.json").read_text())
        assert sha256(Path(__file__).parent / "progressive_reference.py") == origin["copied_reference_sha256"]
        for name, digest in json.loads((data_path / "prepared.json").read_text())["sha256"].items():
            assert sha256(data_path / name) == digest, name
        for name, digest in json.loads((ROOT / "data/prepared.json").read_text())["sha256"].items():
            assert sha256(name) == digest, name
        assert sha256(Path(__file__).parent / "mdlm_reference.py") == origin["random_masking_reference"]["file_sha256"]
        tag = f"_resume{resume['index']}" if resume else ""
        source = opts.out_dir / f"source{tag}"
        shutil.copytree(Path(__file__).parent, source / Path(__file__).parent.name, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(ROOT / "experiments/two_gpu", source / "two_gpu", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(ROOT / "scripts", source / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(REFERENCE, source / "mdlm_reference", ignore=shutil.ignore_patterns("__pycache__"))
        atomic_json(opts.out_dir / f"source_hashes{tag}.json", {str(p.relative_to(source)): sha256(p)
                    for p in source.rglob("*") if p.is_file()})
        if not resume:
            atomic_json(opts.out_dir / "config.json", cfg)
            shutil.copy2(data_path / "prepared.json", opts.out_dir / "data_manifest.json")
            shutil.copy2(ROOT / "requirements-train-resolved.txt", opts.out_dir / "requirements-resolved.txt")
    dist.barrier()
    set_seed(cfg["seed"])
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model_path = ROOT / cfg["model_directory"]
    register_checkpoint(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="right")

    def load_model(path, dtype):
        """Load the pinned checkpoint in the given dtype and fail on any missing or unexpected weights."""
        model, info = AutoModelForMaskedLM.from_pretrained(path, local_files_only=True,
            trust_remote_code=False, torch_dtype=dtype, attn_implementation="sdpa", output_loading_info=True)
        if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(f"Checkpoint mismatch: {info}")
        model.config.use_cache = False
        return model

    model = load_model(model_path, torch.float32).requires_grad_(True)
    inference_model = load_model(model_path, torch.bfloat16).requires_grad_(False).to(device).eval()
    dataset = load_from_disk(data_path / "dataset")["train"]
    assert len(dataset) == cfg["train_examples"]
    test_rows = read_jsonl(ROOT / "data/gsm8k_test.jsonl")
    assert len(test_rows) == cfg["gsm8k_full_examples"] == 1319
    monitor_ids = set(random.Random(cfg["validation_seed"]).sample(range(len(test_rows)), cfg["gsm8k_monitor_examples"]))
    monitor_rows = [row for i, row in enumerate(test_rows) if i in monitor_ids]
    protocol = json.loads((Path(__file__).parent / "gsm8k_protocol.json").read_text())
    if rank == 0:
        atomic_json(opts.out_dir / "validation_manifest.json", dict(
            gsm8k_sha256=sha256(ROOT / "data/gsm8k_test.jsonl"),
            monitor_row_ids=[row["row_id"] for row in monitor_rows],
            monitor_selection_seed=cfg["validation_seed"], protocol=protocol,
            test_monitoring_only=True, checkpoint_selection="final step; no GSM8K-based selection"))
    args = MDLMConfig(
        output_dir=str(opts.out_dir / "training"), seed=cfg["seed"], data_seed=cfg["seed"],
        max_steps=cfg["max_steps"], per_device_train_batch_size=cfg["train_batch_size_per_gpu"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"], warmup_steps=cfg["warmup_steps"], warmup_ratio=0.,
        lr_scheduler_type=cfg["lr_scheduler_type"], weight_decay=cfg["weight_decay"], max_grad_norm=cfg["max_grad_norm"],
        bf16=True, fp16=False, tf32=False, gradient_checkpointing=cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False}, optim="adamw_torch",
        ddp_find_unused_parameters=False, ddp_timeout=3600, dataloader_num_workers=0,
        report_to=[], disable_tqdm=True, logging_steps=cfg["logging_steps"],
        logging_first_step=True, logging_nan_inf_filter=False, eval_strategy="no",
        save_strategy="no" if cfg.get("benchmark", False) else "steps",
        save_steps=cfg["evaluation_steps"], save_total_limit=2,
        save_only_model=False, save_safetensors=True, remove_unused_columns=False)
    trainer = PUMATrainer(model=model, processing_class=tokenizer, args=args,
                         train_dataset=dataset, source_dataset=dataset, puma_cfg=cfg)
    assert trainer.args.device == device
    gpu = GPUMonitor(opts.out_dir, device)
    devices = gathered(dict(rank=rank, uuid=gpu.uuid, logical_device=str(device)))
    assert len({row["uuid"] for row in devices}) == 2
    with torch.inference_mode():
        checks = check_model(inference_model, tokenizer, [r["prompt_ids"] for r in monitor_rows], device)
    atomic_json(opts.out_dir / f"preflight_rank_{rank}.json", checks)
    gpu.sample("preflight", 0, physical=True)
    if rank == 0:
        atomic_json(opts.out_dir / "runtime.json", dict(
            slurm_job_id=os.environ["SLURM_JOB_ID"], host=platform.node(), devices=devices,
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), backend=dist.get_backend(),
            model_revision=cfg["model_revision"], effective_batch=cfg["effective_batch_size"],
            stream_buffer_per_rank=trainer.pool_size, total_parameters=sum(p.numel() for p in model.parameters()),
            packages={name: importlib.metadata.version(name) for name in
                      ["torch", "transformers", "accelerate", "datasets", "torchmetrics"]},
            **({"resume": resume} if resume else {})))
    monitor = Monitor(opts.out_dir, trainer, inference_model, tokenizer, test_rows, monitor_rows, protocol, cfg, gpu)
    trainer.add_callback(monitor)
    if resume:
        # Continue the curves; the resumed checkpoint's own evaluation is already in them.
        monitor.curve = json.loads((opts.out_dir / "gsm8k_monitor_curve.json").read_text())
        monitor.full_curve = json.loads((opts.out_dir / "gsm8k_full_curve.json").read_text())
        monitor.loss_curve = json.loads((opts.out_dir / "tinygsm_validation_curve.json").read_text())
    elif not cfg.get("benchmark", False):
        monitor.run_validation(0, full=cfg["full_gsm8k_at_start"])
    result = trainer.train(resume_from_checkpoint=resume and resume["checkpoint"])
    trainer.save_state()
    counts = gathered(dict(rank=rank, presentations=trainer.presentations, fresh_rows_loaded=trainer.source.draws,
                          unique_rows_loaded=int(trainer.source.seen.sum()),
                          sharing_detected=gpu.sharing_detected, telemetry_complete=gpu.telemetry_complete,
                          gpu=gpu.sample("training_complete", trainer.state.global_step, physical=True)))
    assert trainer.state.global_step == cfg["max_steps"] or monitor.wall_stop
    assert sum(r["presentations"] for r in counts) == trainer.state.global_step*cfg["effective_batch_size"]
    if cfg.get("benchmark", False):
        # Also exercise real held-out loss evaluation with the optimizer resident.
        with torch.random.fork_rng(devices=[device.index]):
            inference_model.load_state_dict(trainer.model.state_dict(), strict=True)
            validation_check = validate_loss(inference_model, tokenizer, monitor.validation_rows[:16],
                                             device, cfg["validation_seed"], trainer.state.global_step)
        if rank == 0:
            atomic_json(opts.out_dir / "benchmark_result.json", dict(
                complete=True, algorithm=cfg["algorithm"], batch=cfg["train_batch_size_per_gpu"],
                per_rank=counts, metrics=result.metrics, validation_check=validation_check))
            atomic_json(opts.out_dir / "status.json", dict(phase="complete", complete=True, benchmark=True))
        dist.barrier()
        return
    dist.barrier()
    checkpoint = opts.out_dir / "training" / f"checkpoint-{trainer.state.global_step}"
    verify_puma_checkpoint(checkpoint, world)
    dist.barrier()  # every rank finishes checking the checkpoint before rank 0 renames it
    if rank == 0:
        checkpoint.rename(opts.out_dir / "checkpoint-final")
        atomic_json(opts.out_dir / "training_result.json", dict(
            complete=True, steps=trainer.state.global_step, metrics=result.metrics,
            per_rank=counts, checkpoint="checkpoint-final", final_gsm8k=monitor.full_curve[-1],
            algorithm=cfg["algorithm"], stop_reason="wall_time_reserve" if monitor.wall_stop else "planned_steps",
            resumes=[json.loads(p.read_text()) for p in sorted(opts.out_dir.glob("resume_*.json"))]))
        atomic_json(opts.out_dir / "status.json", dict(phase="complete", complete=True,
                    step=trainer.state.global_step, gsm8k=monitor.full_curve[-1]))
        from report import write_report
        write_report(opts.out_dir)
    dist.barrier()


def main():
    """Parse --config, --out-dir and --resume, run on this rank and record any error in the run folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true",
                        help="continue this run folder from its newest checkpoint (see prepare_resume)")
    opts = parser.parse_args()
    opts.out_dir = opts.out_dir.resolve()
    try:
        run(opts)
    except BaseException as exc:
        opts.out_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(opts.out_dir / f"error_rank_{dist.get_rank()}.json", dict(
            error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()))
        if dist.get_rank() == 0:
            atomic_json(opts.out_dir / "status.json", dict(phase="failed", complete=False,
                        error=f"{type(exc).__name__}: {exc}"))
        raise
    else:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

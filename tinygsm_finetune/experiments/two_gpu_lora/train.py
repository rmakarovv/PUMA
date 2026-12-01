"""Two-GPU ordinary MDLM LoRA fine-tuning, adapted from the tested full run."""
import argparse
from datetime import timedelta
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import time
import traceback

import torch
import torch.distributed as dist

# The pinned upstream logger initializes Accelerate at import time. Establish
# the correct local device/backend first, while preserving Slurm GPU visibility.
if __name__ == "__main__":
    if not os.environ.get("SLURM_JOB_ID") or int(os.environ.get("WORLD_SIZE", "0")) != 2:
        raise RuntimeError("Launch with torchrun, two processes, inside a Slurm allocation")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError("Expected exactly two GPUs allocated by Slurm")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(minutes=60),
                            device_id=torch.device("cuda", int(os.environ["LOCAL_RANK"])))

from common import (ROOT, CountingCollator, ExactDDPTrainer, RankMaskSeed,
                    expected_updates, gathered, parameter_digest, verify_checkpoint,
                    attach_lora, check_trainable_parameters, frozen_probe_digest)
from datasets import load_from_disk
from transformers import AutoModelForMaskedLM, AutoTokenizer, TrainerCallback, set_seed
from mdlm_support import REFERENCE, atomic_json, sha256, verify_reference
from mdlm_trainer import AuditedCollator, MDLMConfig
from model_loader import register_checkpoint
from evaluate import check_model
from benchmark_mdlm_batch import gpu_process_snapshot
from evaluation import evaluate_distributed, read_jsonl
from peft import PeftModel


def append_json(path, value):
    with open(path, "a", buffering=1) as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")


class GPUMonitor:
    def __init__(self, out, device):
        self.rank, self.device = dist.get_rank(), device
        self.out = out
        # PyTorch returns the bare UUID here; nvidia-smi -i requires GPU- prefix.
        self.uuid = "GPU-" + str(torch.cuda.get_device_properties(device).uuid).removeprefix("GPU-")
        self.job_pids = set(gathered(os.getpid()))
        self.started = time.monotonic()
        self.max_external_bytes = 0
        self.sharing_detected = False
        self.telemetry_complete = True

    def sample(self, phase, step, physical=False, **extra):
        free, total = torch.cuda.mem_get_info(self.device)
        self.max_external_bytes = max(self.max_external_bytes, total - free - torch.cuda.memory_reserved(self.device))
        result = dict(rank=self.rank, pid=os.getpid(), gpu_uuid=self.uuid,
                      device=str(self.device), phase=phase, step=step,
                      elapsed_seconds=time.monotonic() - self.started,
                      allocated_gib=torch.cuda.memory_allocated(self.device) / 1024**3,
                      reserved_gib=torch.cuda.memory_reserved(self.device) / 1024**3,
                      peak_allocated_gib=torch.cuda.max_memory_allocated(self.device) / 1024**3,
                      peak_reserved_gib=torch.cuda.max_memory_reserved(self.device) / 1024**3,
                      device_used_gib=(total - free) / 1024**3,
                      free_gib=free / 1024**3, total_gib=total / 1024**3, **extra)
        if physical:
            try:
                snapshot_info = gpu_process_snapshot(self.uuid)
                # HF saves RNG states for all visible allocated devices, which
                # can create a small context for the peer worker on this GPU.
                # That peer is part of this job, not external GPU contention.
                snapshot_info["job_worker_pids"] = sorted(self.job_pids)
                snapshot_info["foreign_pids"] = [p["pid"] for p in snapshot_info["processes"]
                                                   if p["pid"] not in self.job_pids]
                result["process_snapshot"] = snapshot_info
                self.sharing_detected |= bool(snapshot_info["foreign_pids"])
                snapshot = subprocess.run(
                    ["nvidia-smi", "-i", self.uuid,
                     "--query-gpu=memory.used,memory.total,utilization.gpu,utilization.memory",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, check=True, timeout=10)
                result["nvidia_smi_fields"] = ["memory_used_mib", "memory_total_mib", "gpu_util_percent", "memory_util_percent"]
                result["nvidia_smi_values"] = [v.strip() for v in snapshot.stdout.strip().split(",")]
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                self.telemetry_complete = False
                result["telemetry_error"] = str(exc)
        append_json(self.out / f"vram_rank_{self.rank}.jsonl", result)
        if physical:
            print("VRAM", json.dumps(result), flush=True)
        return result


class Monitor(TrainerCallback):
    def __init__(self, out, trainer, collator, inference_model, tokenizer, validation, protocol, cfg, gpu, benchmark=False):
        self.out, self.trainer, self.collator, self.inference_model = out, trainer, collator, inference_model
        self.tokenizer, self.validation, self.protocol, self.cfg, self.gpu = tokenizer, validation, protocol, cfg, gpu
        self.rank, self.device = dist.get_rank(), trainer.args.device
        self.original_digest = parameter_digest(trainer.model)
        self.original_frozen_digest = frozen_probe_digest(trainer.model)
        self.benchmark = benchmark
        self.curve, self.timings = [], []
        self.started = time.monotonic()
        self.previous_examples = 0

    def on_train_begin(self, args, state, control, **kwargs):
        torch.cuda.reset_peak_memory_stats(self.device)
        self.gpu.sample("training_begin", state.global_step, physical=True)

    def on_step_begin(self, args, state, control, **kwargs):
        torch.cuda.synchronize(self.device)
        self.step_started = time.monotonic()

    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize(self.device)
        elapsed = time.monotonic() - self.step_started
        local_examples = self.collator.examples - self.previous_examples
        self.previous_examples = self.collator.examples
        stats = gathered(dict(rank=self.rank, examples=local_examples, compute_seconds=elapsed))
        total = sum(row["examples"] for row in stats)
        seconds = max(row["compute_seconds"] for row in stats)
        record = dict(step=state.global_step, global_examples_this_update=total,
                      global_examples_seen=self.collator.examples * args.world_size,
                      compute_seconds=seconds, compute_examples_per_second=total / seconds)
        self.timings.append(record)
        self.gpu.sample("optimizer_step", state.global_step,
                        physical=state.global_step <= 3 or state.global_step % self.cfg["logging_steps"] == 0,
                        **{k: v for k, v in record.items() if k != "step"})
        if self.rank == 0:
            append_json(self.out / "throughput.jsonl", record)
        if state.global_step == 2:
            digests = gathered(parameter_digest(self.trainer.model))
            if len(set(digests)) != 1 or digests[0] == self.original_digest:
                raise RuntimeError("DDP weights did not update identically on both ranks")
            if frozen_probe_digest(self.trainer.model) != self.original_frozen_digest:
                raise RuntimeError("Frozen base weights changed during LoRA training")
            if not self.trainer.optimizer.state:
                raise RuntimeError("Optimizer state was not initialized")
            if self.rank == 0:
                atomic_json(self.out / "gpu_training_check.json", dict(
                    passed=True, backend=dist.get_backend(), step=2,
                    both_replicas_updated_identically=True, optimizer_initialized=True,
                    only_lora_trainable=True, frozen_base_probe_unchanged=True,
                    inference_model_resident=True, effective_batch=total))
            if not self.benchmark:
                control.should_save = True  # Early recovery point, before later generation.

    def on_log(self, args, state, control, logs=None, **kwargs):
        values = logs or {}
        if any(isinstance(v, (float, int)) and not math.isfinite(v) for v in values.values()):
            raise RuntimeError(f"Non-finite training metrics: {values}")
        if self.rank == 0:
            record = dict(step=state.global_step, elapsed_seconds=time.monotonic() - self.started,
                          global_examples_seen=self.collator.examples * args.world_size, **values)
            append_json(self.out / "training_metrics.jsonl", record)
            atomic_json(self.out / "status.json", dict(phase="training", complete=False, **record))

    def on_save(self, args, state, control, **kwargs):
        dist.barrier()
        verify_checkpoint(Path(args.output_dir) / f"checkpoint-{state.global_step}", args.world_size)
        if state.global_step % self.cfg["evaluation_steps"] == 0 or state.global_step == state.max_steps:
            self.run_validation(state.global_step)

    def run_validation(self, step):
        if self.rank == 0:
            atomic_json(self.out / "status.json", dict(phase="validation_generation", complete=False, step=step))
        with torch.random.fork_rng(devices=[self.device.index]):
            self.inference_model.load_state_dict(self.trainer.model.state_dict(), strict=True)
            result = evaluate_distributed(self.inference_model, self.tokenizer, self.validation, self.protocol,
                self.out / "validation" / f"step_{step:06d}", step, "TinyGSM held-out", self.device)
        self.curve.append(result)
        self.gpu.sample("validation_complete", step, physical=True)
        if self.rank == 0:
            atomic_json(self.out / "validation_curve.json", self.curve)


def run(opts):
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    cfg = json.loads(opts.config.read_text())
    assert world == cfg["world_size"] == 2
    assert cfg["example_presentations_budget"] == cfg["train_examples"] == 50000
    assert cfg["training_mode"] == "lora" and cfg["training_padding"] == "max_length"
    assert cfg["max_sequence_length"] == 512 and cfg["num_train_epochs"] == 1
    assert cfg["train_batch_size_per_gpu"] in {16, 32}
    assert world * cfg["train_batch_size_per_gpu"] * cfg["gradient_accumulation_steps"] == cfg["effective_batch_size"]
    updates = expected_updates(cfg["train_examples"], world, cfg["train_batch_size_per_gpu"], cfg["gradient_accumulation_steps"])
    assert updates == cfg["expected_optimizer_updates"]
    opts.out_dir.mkdir(parents=True, exist_ok=True)
    data_path = ROOT / cfg["data_directory"]
    if rank == 0:
        if (opts.out_dir / "training").exists() or (opts.out_dir / "source").exists():
            raise FileExistsError("Refusing to overwrite an existing run")
        origin = verify_reference()
        assert cfg["upstream_commit"] == origin["commit"]
        manifest = json.loads((data_path / "prepared.json").read_text())
        for name in ("seed", "model_revision", "upstream_commit", "train_examples", "validation_examples",
                     "max_sequence_length", "loss_weight_type", "loss_norm_type", "time_epsilon", "right_shift_logits"):
            assert cfg[name] == manifest["config"][name], name
        for filename, digest in manifest["sha256"].items():
            assert sha256(data_path / filename) == digest, filename
        for filename, digest in json.loads((ROOT / "data/prepared.json").read_text())["sha256"].items():
            assert sha256(filename) == digest, filename
        source = opts.out_dir / "source"
        shutil.copytree(Path(__file__).parent, source / "two_gpu_lora", ignore=shutil.ignore_patterns("__pycache__"))
        (source / "two_gpu").mkdir()
        shutil.copy2(ROOT / "experiments/two_gpu/common.py", source / "two_gpu/common.py")
        shutil.copytree(ROOT / "scripts", source / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(REFERENCE, source / "mdlm_reference", ignore=shutil.ignore_patterns("__pycache__"))
        atomic_json(opts.out_dir / "source_hashes.json", {str(p.relative_to(source)): sha256(p)
                    for p in source.rglob("*") if p.is_file()})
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
        model, info = AutoModelForMaskedLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, torch_dtype=dtype,
            attn_implementation="sdpa", output_loading_info=True)
        if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(f"Checkpoint mismatch: {info}")
        model.config.use_cache = False
        return model

    model = attach_lora(load_model(model_path, torch.bfloat16), cfg)
    parameter_info = check_trainable_parameters(model)
    inference_model = attach_lora(load_model(model_path, torch.bfloat16), cfg).requires_grad_(False).to(device).eval()
    dataset = load_from_disk(data_path / "dataset")
    assert len(dataset["train"]) == cfg["train_examples"]
    validation = read_jsonl(data_path / "validation.jsonl")
    assert len(validation) == cfg["validation_examples"]
    protocol = json.loads((ROOT / "configs/qwen_coder_gsm8k.json").read_text())
    assert protocol["batch_size"] == cfg["generation_batch_size"]
    audited = AuditedCollator(tokenizer, padding="max_length", max_length=cfg["max_sequence_length"])
    collator = CountingCollator(audited)
    train_args = MDLMConfig(
        output_dir=str(opts.out_dir / "training"), overwrite_output_dir=False,
        seed=cfg["seed"], data_seed=cfg["seed"],
        max_steps=cfg["benchmark_updates"] if opts.benchmark else -1, num_train_epochs=1,
        per_device_train_batch_size=cfg["train_batch_size_per_gpu"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"], warmup_steps=0 if opts.benchmark else cfg["warmup_steps"], warmup_ratio=0.,
        lr_scheduler_type=cfg["lr_scheduler_type"], weight_decay=cfg["weight_decay"], max_grad_norm=cfg["max_grad_norm"],
        bf16=True, fp16=False, tf32=False, gradient_checkpointing=cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False}, optim="adamw_torch",
        ddp_find_unused_parameters=False, ddp_timeout=3600, group_by_length=False,
        dataloader_num_workers=0, report_to=[], disable_tqdm=True,
        logging_steps=cfg["logging_steps"], logging_first_step=True, logging_nan_inf_filter=False,
        eval_strategy="no", prediction_loss_only=True, label_names=["labels"],
        save_strategy="no" if opts.benchmark else "steps", save_steps=cfg["evaluation_steps"], save_total_limit=1,
        save_only_model=False, save_safetensors=True, remove_unused_columns=True,
        loss_weight_type=cfg["loss_weight_type"], loss_norm_type=cfg["loss_norm_type"],
        time_epsilon=cfg["time_epsilon"], right_shift_logits=cfg["right_shift_logits"])
    trainer = ExactDDPTrainer(model=model, processing_class=tokenizer, args=train_args,
                             train_dataset=dataset["train"], data_collator=collator, callbacks=[RankMaskSeed()])
    assert trainer.args.world_size == world and trainer.args.device == device
    gpu = GPUMonitor(opts.out_dir, device)
    devices = gathered(dict(rank=rank, uuid=gpu.uuid, logical_device=str(device)))
    assert len({row["uuid"] for row in devices}) == world, "Both ranks are using the same physical GPU"
    with torch.inference_mode():
        checks = check_model(inference_model, tokenizer, [row["prompt_ids"] for row in validation], device)
    atomic_json(opts.out_dir / f"preflight_rank_{rank}.json", checks)
    gpu.sample("preflight", 0, physical=True)
    if rank == 0:
        atomic_json(opts.out_dir / "runtime.json", dict(
            slurm_job_id=os.environ["SLURM_JOB_ID"], host=platform.node(), devices=devices,
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), backend=dist.get_backend(),
            global_batch_size=cfg["effective_batch_size"],
            total_presentations=cfg["benchmark_updates"] * cfg["effective_batch_size"] if opts.benchmark else cfg["train_examples"],
            training_mode="lora", benchmark_only=opts.benchmark, **parameter_info,
            model_revision=cfg["model_revision"], upstream_commit=cfg["upstream_commit"],
            packages={name: importlib.metadata.version(name) for name in
                      ["torch", "transformers", "peft", "accelerate", "datasets", "torchmetrics"]}))
    monitor = Monitor(opts.out_dir, trainer, collator, inference_model, tokenizer, validation, protocol, cfg, gpu,
                      benchmark=opts.benchmark)
    trainer.add_callback(monitor)
    if opts.benchmark:
        # Exercise inference allocations before measuring training, with the
        # largest held-out prompts and the resident evaluation copy, as in the
        # real baseline-then-training sequence. Accuracy is not used for sizing.
        longest = sorted(validation, key=lambda row: (len(row["prompt_ids"]), row["row_id"]))[-world * cfg["generation_batch_size"]:]
        with torch.random.fork_rng(devices=[device.index]):
            evaluate_distributed(inference_model, tokenizer, longest, protocol,
                opts.out_dir / "generation_probe", 0, "TinyGSM capacity probe", device)
    else:
        monitor.run_validation(0)
    result = trainer.train()
    if frozen_probe_digest(trainer.model) != monitor.original_frozen_digest:
        raise RuntimeError("Frozen base weights changed")
    if opts.benchmark:
        memory = gpu.sample("benchmark_complete", trainer.state.global_step, physical=True)
        estimated_peak_device = memory["peak_reserved_gib"] + gpu.max_external_bytes / 1024**3
        measured = monitor.timings[cfg["benchmark_warmup_updates"]:]
        assert len(measured) == cfg["benchmark_updates"] - cfg["benchmark_warmup_updates"]
        assert trainer.optimizer.state and collator.examples * world == cfg["benchmark_updates"] * cfg["effective_batch_size"]
        ranks = gathered(dict(rank=rank, memory=memory, estimated_peak_device_gib=estimated_peak_device,
                              headroom_gib=memory["total_gib"] - estimated_peak_device,
                              sharing_detected=gpu.sharing_detected, telemetry_complete=gpu.telemetry_complete))
        if rank == 0:
            seconds = statistics.median(row["compute_seconds"] for row in measured)
            atomic_json(opts.out_dir / "benchmark_result.json", dict(
                complete=True, outcome="ok", batch_per_gpu=cfg["train_batch_size_per_gpu"],
                accumulation=cfg["gradient_accumulation_steps"], effective_batch=cfg["effective_batch_size"],
                warmup_updates=cfg["benchmark_warmup_updates"], measured_updates=len(measured),
                median_compute_seconds=seconds, compute_examples_per_second=cfg["effective_batch_size"] / seconds,
                fits_with_headroom=all(row["headroom_gib"] >= cfg["minimum_headroom_gib"] for row in ranks),
                uncontended=all(not row["sharing_detected"] and row["telemetry_complete"] for row in ranks), per_rank=ranks,
                optimizer_initialized=True, inference_model_resident=True,
                note="Discarded benchmark weights; the main 50k run starts from the released base again."))
        dist.barrier()
        return
    trainer.save_state()
    counts = gathered(dict(rank=rank, examples=collator.examples, batches=collator.batches,
                           targets=dict(audited.counts), gpu=gpu.sample("training_complete", updates, physical=True)))
    if trainer.state.global_step != updates or sum(row["examples"] for row in counts) != cfg["example_presentations_budget"]:
        raise RuntimeError(f"Training budget mismatch: {counts}")
    dist.barrier()
    checkpoint = opts.out_dir / "training" / f"checkpoint-{updates}"
    verify_checkpoint(checkpoint, world)
    if rank == 0:
        checkpoint.rename(opts.out_dir / "checkpoint-final")
        atomic_json(opts.out_dir / "training_result.json", dict(
            complete=True, updates=updates, examples=cfg["train_examples"], per_rank=counts,
            metrics=result.metrics, checkpoint="checkpoint-final"))
        atomic_json(opts.out_dir / "checkpoint-final/training_provenance.json", dict(
            training_mode="lora", base_model_revision=cfg["model_revision"],
            model_revision=cfg["model_revision"], config_sha256=sha256(opts.out_dir / "config.json"),
            presentations=cfg["train_examples"], world_size=world, exact_epoch=True))
        atomic_json(opts.out_dir / "status.json", dict(phase="final_gsm8k_evaluation", complete=False, step=updates))
    dist.barrier()
    # Evaluate a fresh checkpoint reload; free the training and resident copy first.
    monitor.inference_model = None
    del trainer, monitor, model, inference_model
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    final_model = PeftModel.from_pretrained(
        load_model(model_path, torch.bfloat16), opts.out_dir / "checkpoint-final", is_trainable=False
    ).requires_grad_(False).to(device).eval()
    test_rows = read_jsonl(ROOT / "data/gsm8k_test.jsonl")
    assert len(test_rows) == 1319
    final_metrics = {}
    for config_name, name in [("qwen_coder_gsm8k.json", "gsm8k_final"),
                              ("qwen_coder_gsm8k_total512.json", "gsm8k_total512")]:
        final_protocol = json.loads((ROOT / "configs" / config_name).read_text())
        final_metrics[name] = evaluate_distributed(final_model, tokenizer, test_rows, final_protocol,
            opts.out_dir / name, updates, "GSM8K test", device)
        gpu.sample(name, updates, physical=True)
    if rank == 0:
        atomic_json(opts.out_dir / "status.json", dict(phase="complete", complete=True, step=updates,
                    training_examples=cfg["train_examples"], gsm8k={k: v["accuracy"] for k, v in final_metrics.items()}))
        (opts.out_dir / "RESULTS.md").write_text(
            "# Two-GPU 50,000-example MDLM LoRA pilot\n\n"
            f"LoRA fine-tuning; 512 total positions; {cfg['train_batch_size_per_gpu']} examples/GPU; "
            f"{cfg['gradient_accumulation_steps']} accumulation steps; "
            "effective batch 256; 196 updates (last update 80 examples).\n\n" +
            "\n".join(f"- {name}: {value['correct']}/{value['examples']} ({value['accuracy']:.2%})."
                      for name, value in final_metrics.items()) +
            "\n\nVRAM and throughput: vram_rank_0.jsonl, vram_rank_1.jsonl, throughput.jsonl. "
            "The two generation budgets are distinct evaluation protocols.\n")
    dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--benchmark", action="store_true", help="Short discarded-weight capacity/throughput probe")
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

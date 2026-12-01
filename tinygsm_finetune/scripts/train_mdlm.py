"""Adapt dLLM's examples/a2d/mdlm/sft.py: sbatch scripts/train_mdlm.sbatch RUN_DIR."""
import argparse
import copy
from collections import Counter
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import time

import torch
from datasets import load_from_disk
from transformers import AutoModelForMaskedLM, AutoTokenizer, TrainerCallback, set_seed

from mdlm_support import ROOT, REFERENCE, atomic_json, sha256, verify_reference, validate_training_config
from mdlm_trainer import AuditedCollator, MDLMConfig, PilotMDLMTrainer
from dllm.utils.configs import ModelArguments
from dllm.utils.utils import load_peft
from decoder import generate, trim_completion
from evaluate import check_model, execute_batch, wilson_interval
from model_loader import register_checkpoint


@torch.inference_mode()
def evaluate_generation(model, tokenizer, rows, protocol, out, step):
    """Reuse the frozen decoder/scorer on the held-out TinyGSM questions."""
    out.mkdir(parents=True, exist_ok=False)
    predictions = []
    started = time.monotonic()
    rows = sorted(rows, key=lambda row: (len(row["prompt_ids"]), row["row_id"]))
    with open(out / "predictions.jsonl", "w", buffering=1) as stream, \
            open(out / "generations.jsonl", "w", buffering=1) as raw_stream:
        for start in range(0, len(rows), protocol["batch_size"]):
            batch = rows[start:start + protocol["batch_size"]]
            outputs, calls = generate(model, [row["prompt_ids"] for row in batch],
                                      generation_length=protocol["max_new_tokens"], unmasking_num=1,
                                      pad_id=tokenizer.pad_token_id, mask_id=tokenizer.mask_token_id,
                                      device="cuda:0")
            saved = []
            for row, ids in zip(batch, outputs):
                trimmed, stopped = trim_completion(ids, {tokenizer.eos_token_id, tokenizer.pad_token_id})
                saved.append(dict(row_id=row["row_id"], source_row_id=row["source_row_id"],
                                  question=row["question"], answer=row["answer"], output_ids=ids,
                                  completion=tokenizer.decode(trimmed, skip_special_tokens=True),
                                  raw_completion=tokenizer.decode(ids, skip_special_tokens=False),
                                  completion_tokens_before_stop=len(trimmed), has_stop_token=stopped,
                                  denoising_steps=calls))
            for row in saved:
                raw_stream.write(json.dumps(row) + "\n")
            scored = execute_batch(saved, protocol["scoring_timeout_seconds"], out)
            for row, score in zip(saved, scored):
                if row["row_id"] != score["row_id"]:
                    raise RuntimeError("Scorer row order changed")
                row.update(score)
                predictions.append(row)
                stream.write(json.dumps(row) + "\n")
            counts = Counter(row["status"] for row in predictions)
            total = len(predictions)
            status = dict(step=step, complete=total == len(rows), examples=total,
                          expected_examples=len(rows), correct=counts["correct"],
                          accuracy=counts["correct"] / total,
                          accuracy_wilson_95=wilson_interval(counts["correct"], total),
                          numeric_program_rate=sum(row["predicted_number"] is not None for row in predictions) / total,
                          syntax_valid_rate=sum(row["syntax_valid_after_extraction"] for row in predictions) / total,
                          mean_completion_tokens=sum(row["completion_tokens_before_stop"] for row in predictions) / total,
                          no_stop_token_rate=sum(not row["has_stop_token"] for row in predictions) / total,
                          status_counts=dict(counts), elapsed_seconds=time.monotonic() - started)
            atomic_json(out / "progress.json", status)
            if total % 64 == 0:
                print(f"VALIDATION step={step} examples={total}/{len(rows)} correct={counts['correct']}", flush=True)
    if len({row["row_id"] for row in predictions}) != len(rows):
        raise RuntimeError("Incomplete validation")
    atomic_json(out / "metrics.json", dict(status, protocol=protocol, split="TinyGSM held-out"))
    return status


class Monitor(TrainerCallback):
    def __init__(self, out, trainer, validation, tokenizer, protocol, collator, mode):
        self.out, self.trainer, self.validation = out, trainer, validation
        self.tokenizer, self.protocol, self.collator = tokenizer, protocol, collator
        self.started = time.monotonic()
        self.curve = []
        self.mode = mode
        probe_suffix = "lora_B.default.weight" if mode == "lora" else "self_attn.q_proj.weight"
        self.probe_name, self.probe_parameter = next(
            (name, p) for name, p in trainer.model.named_parameters()
            if name.endswith(probe_suffix) and p.requires_grad)
        self.original_probe = self.probe_parameter.detach().reshape(-1)[:4096].clone()
        self.inference_model = None
        self.pending_metrics = None

    def on_log(self, args, state, control, logs=None, **kwargs):
        logs = dict(logs or {})
        if any(isinstance(value, (float, int)) and not math.isfinite(value) for value in logs.values()):
            raise RuntimeError(f"Non-finite training metric: {logs}")
        entry = dict(step=state.global_step, elapsed_seconds=time.monotonic() - self.started, **logs)
        with open(self.out / "training_metrics.jsonl", "a") as stream:
            stream.write(json.dumps(entry) + "\n")
        atomic_json(self.out / "status.json", dict(phase="training", complete=False, **entry,
                    peak_gpu_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
                    collated_targets=dict(self.collator.counts)))

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == 2:
            current = self.probe_parameter.detach().reshape(-1)[:4096]
            if torch.equal(current, self.original_probe):
                raise RuntimeError(f"Trainable weights did not change: {self.probe_name}")
            print(f"TRAINING_CHECK: {self.mode} weights changed after optimizer updates", flush=True)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if state.global_step == 0:
            self.run_generation(state, metrics)
        else:
            # HF evaluates before saving. Defer generation to on_save, when
            # weights, optimizer, scheduler and RNG state are already on disk.
            self.pending_metrics = (state.global_step, dict(metrics))

    def on_save(self, args, state, control, **kwargs):
        if self.pending_metrics is None or self.pending_metrics[0] != state.global_step:
            raise RuntimeError("Checkpoint does not have matching validation loss")
        checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        for filename in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json"):
            if not (checkpoint / filename).is_file():
                raise RuntimeError(f"Missing resumable checkpoint file: {checkpoint / filename}")
        self.run_generation(state, self.pending_metrics[1])
        self.pending_metrics = None

    def run_generation(self, state, metrics):
        atomic_json(self.out / "status.json", dict(phase="validation_generation", complete=False,
                                                  step=state.global_step))
        model = self.trainer.model
        with torch.random.fork_rng(devices=[0]):
            # A separate BF16 inference model keeps the generation protocol
            # identical to a fresh final-checkpoint reload. Full training uses
            # FP32 master weights, and Accelerate wraps the training forward.
            if self.inference_model is None:
                self.inference_model = AutoModelForMaskedLM.from_pretrained(
                    ROOT / self.protocol["model_directory"], trust_remote_code=False,
                    local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
                if self.mode == "lora":
                    from peft import get_peft_model
                    self.inference_model = get_peft_model(
                        self.inference_model, copy.deepcopy(model.peft_config["default"]))
                self.inference_model.requires_grad_(False).to("cuda:0")
                self.inference_model.config.use_cache = False
            self.inference_model.load_state_dict(model.state_dict(), strict=True)
            self.inference_model.eval()
            result = evaluate_generation(self.inference_model, self.tokenizer, self.validation, self.protocol,
                self.out / "validation" / f"step_{state.global_step:06d}", state.global_step)
        result["masked_diffusion_loss"] = metrics["eval_loss"]
        result["elapsed_seconds_since_start"] = time.monotonic() - self.started
        self.curve.append(result)
        atomic_json(self.out / "validation_curve.json", self.curve)
        atomic_json(self.out / "status.json", dict(phase="training", complete=False,
                    step=state.global_step, last_validation=result))
        print("VALIDATION_RESULT", json.dumps(result), flush=True)


def run(args):
    cfg = json.loads(args.config.read_text())
    mode = cfg.get("training_mode", "lora")
    origin = verify_reference()
    if cfg["upstream_commit"] != origin["commit"]:
        raise RuntimeError("Unexpected upstream revision")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one allocated CUDA GPU is required")
    if (args.out_dir / "training").exists():
        raise FileExistsError("Refusing to overwrite an existing training run")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((ROOT / "configs/qwen_coder_gsm8k.json").read_text())
    if cfg["max_response_tokens"] != protocol["max_new_tokens"] or cfg["generation_batch_size"] != protocol["batch_size"]:
        raise RuntimeError("Pilot evaluation differs from frozen full/256 protocol")
    for filename, expected in json.loads((ROOT / "data/prepared.json").read_text())["sha256"].items():
        if sha256(filename) != expected:
            raise RuntimeError(f"Baseline artifact changed: {filename}")
    data_path = ROOT / cfg["data_directory"]
    manifest = json.loads((data_path / "prepared.json").read_text())
    validate_training_config(cfg, manifest["config"], allow_padding_change=True)
    for filename, expected in manifest["sha256"].items():
        if sha256(data_path / filename) != expected:
            raise RuntimeError(f"Training data changed: {filename}")
    source = args.out_dir / "source"
    source.mkdir()
    for path in (ROOT / "scripts").glob("*.py"):
        shutil.copy2(path, source / path.name)
    shutil.copytree(REFERENCE, source / "mdlm_reference", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(args.config, args.out_dir / "config.json")
    shutil.copy2(data_path / "prepared.json", args.out_dir / "data_manifest.json")
    shutil.copy2(ROOT / "requirements-train-resolved.txt", args.out_dir / "requirements-resolved.txt")
    set_seed(cfg["seed"])
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model_path = ROOT / cfg["model_directory"]
    register_checkpoint(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="right")
    model, info = AutoModelForMaskedLM.from_pretrained(model_path, local_files_only=True,
        trust_remote_code=False, torch_dtype=torch.float32 if mode == "full" else torch.bfloat16,
        attn_implementation="sdpa", output_loading_info=True)
    if any(info.get(name) for name in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"Checkpoint mismatch: {info}")
    model.config.use_cache = False
    if mode == "lora":
        model = load_peft(model, ModelArguments(model_name_or_path=str(model_path), lora=True,
                          r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"],
                          lora_dropout=cfg["lora_dropout"], target_modules=cfg["lora_target_modules"]))
    else:
        # Keep full-model trainable weights/Adam states in FP32; BF16 autocast
        # handles computation, avoiding tiny updates rounded away in BF16 weights.
        model.requires_grad_(True)
    dataset = load_from_disk(data_path / "dataset")
    validation = [json.loads(row) for row in (data_path / "validation.jsonl").read_text().splitlines()]
    training_padding = cfg.get("training_padding", "longest")
    collator = AuditedCollator(tokenizer, padding=training_padding,
                              max_length=cfg["max_sequence_length"] if training_padding == "max_length" else None)
    training_args = MDLMConfig(
        output_dir=str(args.out_dir / "training"), overwrite_output_dir=False,
        seed=cfg["seed"], data_seed=cfg["seed"], max_steps=cfg["max_steps"],
        per_device_train_batch_size=cfg["train_batch_size"], per_device_eval_batch_size=4,
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"], warmup_steps=cfg["warmup_steps"], warmup_ratio=0.,
        lr_scheduler_type="cosine", weight_decay=cfg["weight_decay"], max_grad_norm=cfg["max_grad_norm"],
        bf16=True, fp16=False, tf32=False, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, optim="adamw_torch",
        group_by_length=True, length_column_name="length", dataloader_num_workers=0,
        report_to=[], disable_tqdm=True, logging_steps=25, logging_first_step=True,
        logging_nan_inf_filter=False, eval_strategy="steps", eval_steps=cfg["evaluation_steps"],
        prediction_loss_only=True, label_names=["labels"],
        save_strategy="steps", save_steps=cfg["evaluation_steps"], save_total_limit=1,
        save_only_model=False, save_safetensors=True, remove_unused_columns=True,
        loss_weight_type=cfg["loss_weight_type"], loss_norm_type=cfg["loss_norm_type"],
        time_epsilon=cfg["time_epsilon"], right_shift_logits=cfg["right_shift_logits"])
    trainer = PilotMDLMTrainer(model=model, processing_class=tokenizer, args=training_args,
                              train_dataset=dataset["train"], eval_dataset=dataset["validation"],
                              data_collator=collator)
    monitor = Monitor(args.out_dir, trainer, validation, tokenizer, protocol, collator, mode)
    trainer.add_callback(monitor)
    model.eval()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        checks = check_model(model, tokenizer, [row["prompt_ids"] for row in validation], "cuda:0")
    # Probe the longest microbatch with the same autocast/checkpointing as training.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lengths = list(dataset["train"]["length"])
    longest = sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True)[:cfg["train_batch_size"]]
    features = [{key: dataset["train"][i][key] for key in ("input_ids", "labels")} for i in longest]
    probe = trainer._prepare_inputs(collator(features))
    with torch.random.fork_rng(devices=[0]):
        model.train()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = trainer.compute_loss(model, probe)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite preflight loss")
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        if not gradients or not all(torch.isfinite(g).all() for g in gradients) or not any(g.abs().sum() > 0 for g in gradients):
            raise RuntimeError("Missing or non-finite trainable gradients")
        checks.update(preflight_loss=float(loss.detach()), finite_nonzero_trainable_gradients=True,
                      preflight_shape=list(probe["input_ids"].shape),
                      gradient_accumulation_scaling=not trainer.model_accepts_loss_kwargs)
    model.zero_grad(set_to_none=True)
    del loss, gradients, probe
    runtime = dict(slurm_job_id=os.environ.get("SLURM_JOB_ID"), host=platform.node(),
                   cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), gpu=torch.cuda.get_device_name(0),
                   total_parameters=sum(p.numel() for p in model.parameters()),
                   trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                   training_mode=mode, master_weight_dtype="float32", compute_dtype="bfloat16",
                   training_padding=training_padding,
                   fixed_training_length=collator.max_length,
                   supervised_padding_token_id=tokenizer.pad_token_id,
                   global_batch_size=cfg["train_batch_size"] * cfg["gradient_accumulation_steps"],
                   packages={n: importlib.metadata.version(n) for n in
                       ["torch", "transformers", "peft", "accelerate", "datasets", "torchmetrics"]},
                   source_sha256={str(p.relative_to(source)): sha256(p) for p in source.rglob("*") if p.is_file()},
                   upstream_commit=origin["commit"], model_revision=cfg["model_revision"])
    atomic_json(args.out_dir / "runtime.json", runtime)
    atomic_json(args.out_dir / "preflight.json", checks)
    print("PREFLIGHT", json.dumps(dict(runtime=runtime, checks=checks)), flush=True)
    # Initial held-out loss and generation. Fork the RNG so this does not consume
    # the random masking stream used for the start of training.
    with torch.random.fork_rng(devices=[0]):
        trainer.evaluate()
    result = trainer.train()
    trainer.save_state()
    final = args.out_dir / "training" / f"checkpoint-{trainer.state.global_step}"
    if trainer.state.global_step != cfg["max_steps"] or not (final / "optimizer.pt").exists():
        raise RuntimeError("Missing completed, resumable final checkpoint")
    final.rename(args.out_dir / "checkpoint-final")
    checkpoint = args.out_dir / "checkpoint-final"
    atomic_json(checkpoint / "training_provenance.json", dict(
        training_mode=mode, base_model_revision=cfg["model_revision"],
        config_sha256=sha256(args.config), steps=trainer.state.global_step,
        source_data_manifest_sha256=sha256(data_path / "prepared.json")))
    atomic_json(args.out_dir / "training_result.json", dict(complete=True, steps=trainer.state.global_step,
                metrics=result.metrics, peak_gpu_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
                target_composition=dict(collator.counts), checkpoint="checkpoint-final"))
    atomic_json(args.out_dir / "status.json", dict(phase="training_complete_pending_gsm8k", complete=False,
                                                  step=trainer.state.global_step))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/tinygsm_mdlm_pilot.json")
    args = parser.parse_args()
    if (args.out_dir / "training").exists() or (args.out_dir / "source").exists():
        raise FileExistsError("Refusing to overwrite an existing training run")
    try:
        run(args)
    except BaseException as exc:
        if args.out_dir.is_dir():
            previous = args.out_dir / "status.json"
            state = json.loads(previous.read_text()) if previous.exists() else {}
            atomic_json(previous, dict(phase="failed", complete=False,
                step=state.get("step"), failed_phase=state.get("phase"),
                error=f"{type(exc).__name__}: {exc}",
                checkpoints=[str(p.relative_to(args.out_dir)) for p in
                             sorted((args.out_dir / "training").glob("checkpoint-*"))]))
        raise


if __name__ == "__main__":
    main()

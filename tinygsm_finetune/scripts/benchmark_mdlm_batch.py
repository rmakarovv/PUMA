"""Measure full-MDLM microbatches on a Slurm GPU; do not save trained weights.

Every case runs in a fresh process, using the existing trainer/loss and collator.
An inference copy stays resident to match the training job's memory footprint.
"""
import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

from mdlm_support import ROOT, atomic_json, sha256, verify_reference


def gpu_process_snapshot(gpu_uuid):
    """Read NVML process metadata for the allocated UUID without changing visibility."""
    devices = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10, check=True)
    normalized = str(gpu_uuid).removeprefix("GPU-").lower()
    known = {line.strip().removeprefix("GPU-").lower() for line in devices.stdout.splitlines()}
    if not normalized or normalized not in known:
        raise RuntimeError("Cannot match the allocated GPU UUID to nvidia-smi")
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
         "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10, check=True)
    processes = []
    for row in csv.reader(io.StringIO(result.stdout)):
        if len(row) != 3:
            continue
        uuid, pid, memory = [value.strip() for value in row]
        if uuid.removeprefix("GPU-").lower() == normalized:
            processes.append(dict(pid=int(pid), memory_mib=memory))
    return dict(gpu_uuid=str(gpu_uuid), processes=processes,
                foreign_pids=[row["pid"] for row in processes if row["pid"] != os.getpid()])


def run_case(args):
    import torch
    from datasets import load_from_disk
    from transformers import AutoModelForMaskedLM, AutoTokenizer, TrainerCallback, set_seed
    from mdlm_trainer import AuditedCollator, MDLMConfig, PilotMDLMTrainer
    from model_loader import register_checkpoint

    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("Run this benchmark in a Slurm GPU allocation")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("This benchmark requires exactly one allocated GPU")
    gpu_uuid = torch.cuda.get_device_properties(0).uuid
    sharing_before = gpu_process_snapshot(gpu_uuid)
    if sharing_before["foreign_pids"]:
        return dict(outcome="shared_gpu", batch=args.batch,
                    effective_batch=args.effective_batch, checkpointing=args.checkpointing,
                    sharing_before=sharing_before, uncontended=False,
                    gpu_sharing_detected=True, usable_for_recommendation=False,
                    note="Benchmark skipped: another process is on the allocated physical GPU.")
    cfg = json.loads(args.config.read_text())
    assert cfg.get("training_mode") == "full" and cfg["training_padding"] == "max_length"
    assert cfg["max_sequence_length"] == 512 and args.effective_batch % args.batch == 0
    origin = verify_reference()
    assert cfg["upstream_commit"] == origin["commit"]
    set_seed(cfg["seed"])
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model_path = ROOT / cfg["model_directory"]
    register_checkpoint(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="right")
    model = AutoModelForMaskedLM.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False,
        torch_dtype=torch.float32, attn_implementation="sdpa")
    model.config.use_cache = False
    model.requires_grad_(True)
    # The real monitor retains this copy between generation evaluations.
    inference_copy = AutoModelForMaskedLM.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    inference_copy.requires_grad_(False).to("cuda:0").eval()
    data_path = ROOT / cfg["data_directory"]
    manifest = json.loads((data_path / "prepared.json").read_text())
    for filename, expected in manifest["sha256"].items():
        if sha256(data_path / filename) != expected:
            raise RuntimeError(f"Prepared data changed: {filename}")
    dataset = load_from_disk(data_path / "dataset")
    collator = AuditedCollator(tokenizer, padding="max_length", max_length=512)
    train_args = MDLMConfig(
        output_dir=str(args.out_dir / "trainer"), seed=cfg["seed"], data_seed=cfg["seed"],
        max_steps=args.warmup + args.measured, per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.effective_batch // args.batch, learning_rate=cfg["learning_rate"],
        warmup_steps=cfg["warmup_steps"], warmup_ratio=0., lr_scheduler_type="cosine",
        weight_decay=cfg["weight_decay"], max_grad_norm=cfg["max_grad_norm"],
        bf16=True, fp16=False, tf32=False, gradient_checkpointing=args.checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False}, optim="adamw_torch",
        group_by_length=True, length_column_name="length", dataloader_num_workers=0,
        report_to=[], disable_tqdm=True, logging_steps=1, logging_nan_inf_filter=False,
        eval_strategy="no", save_strategy="no", remove_unused_columns=True,
        label_names=["labels"], prediction_loss_only=True,
        loss_weight_type=cfg["loss_weight_type"], loss_norm_type=cfg["loss_norm_type"],
        time_epsilon=cfg["time_epsilon"], right_shift_logits=cfg["right_shift_logits"])
    trainer = PilotMDLMTrainer(model=model, processing_class=tokenizer, args=train_args,
                              train_dataset=dataset["train"], data_collator=collator)

    class Timer(TrainerCallback):
        def __init__(self):
            self.times = []
            self.overhead = 0
            self.previous_end = None

        def on_train_begin(self, args, state, control, **kwargs):
            torch.cuda.reset_peak_memory_stats()

        def on_step_begin(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            self.started = time.perf_counter()

        def on_step_end(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            ended = time.perf_counter()
            # Consecutive step ends include data loading and trainer bookkeeping.
            seconds = ended - (self.previous_end if self.previous_end is not None else self.started)
            self.previous_end = ended
            if state.global_step > args_bench.warmup:
                self.times.append(seconds)
            free, total = torch.cuda.mem_get_info()
            self.overhead = max(self.overhead, total - free - torch.cuda.memory_reserved())

        def on_log(self, args, state, control, logs=None, **kwargs):
            if any(isinstance(v, (float, int)) and not math.isfinite(v) for v in (logs or {}).values()):
                raise RuntimeError("Non-finite benchmark training metric")

    args_bench = args
    timer = Timer()
    trainer.add_callback(timer)
    trainer.train()
    assert len(timer.times) == args.measured
    assert trainer.optimizer is not None and trainer.optimizer.state
    peak_reserved = torch.cuda.max_memory_reserved()
    total = torch.cuda.get_device_properties(0).total_memory
    estimated_peak_device = peak_reserved + timer.overhead
    median = statistics.median(timer.times)
    sharing_after = gpu_process_snapshot(gpu_uuid)
    uncontended = not sharing_after["foreign_pids"]
    fits = estimated_peak_device <= min(total - 4 * 1024**3, .9 * total)
    return dict(
        outcome="ok", batch=args.batch, accumulation=args.effective_batch // args.batch,
        effective_batch=args.effective_batch, checkpointing=args.checkpointing, sequence_length=512,
        warmup_updates=args.warmup, measured_updates=args.measured,
        step_seconds=timer.times, median_step_seconds=median,
        p90_step_seconds=sorted(timer.times)[math.ceil(.9 * len(timer.times)) - 1],
        examples_per_second=args.effective_batch / median,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
        peak_reserved_gib=peak_reserved / 1024**3,
        estimated_peak_device_gib=estimated_peak_device / 1024**3,
        total_device_gib=total / 1024**3,
        headroom_gib=(total - estimated_peak_device) / 1024**3,
        fits_with_headroom=fits, uncontended=uncontended,
        gpu_sharing_detected=not uncontended, usable_for_recommendation=fits and uncontended,
        sharing_before=sharing_before, sharing_after=sharing_after,
        inference_copy_resident=True, gpu=torch.cuda.get_device_name(0),
        host=platform.node(), slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        config_sha256=sha256(args.config), data_manifest_sha256=sha256(data_path / "prepared.json"),
        note="Short throughput benchmark, not an accuracy comparison; no checkpoints saved.")


def run_sweep(args):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Submit scripts/benchmark_mdlm_batch.sbatch")
    if (args.out_dir / "summary.json").exists():
        raise FileExistsError("Refusing to overwrite a benchmark")
    # Effective batch 32 is a reference only. The candidate run targets 256.
    cases = [(4, True, 32), (4, True, 256), (8, True, 256), (16, True, 256),
             (32, True, 256), (4, False, 256), (8, False, 256), (16, False, 256)]
    results = []
    started = time.monotonic()
    for index, (batch, checkpointing, effective_batch) in enumerate(cases):
        remaining = args.budget_seconds - (time.monotonic() - started)
        if remaining < 240:
            break
        case_dir = args.out_dir / f"case_{index:02d}_b{batch}_gc{int(checkpointing)}_e{effective_batch}"
        case_dir.mkdir(parents=True, exist_ok=False)
        command = [sys.executable, str(Path(__file__).resolve()), "--worker",
                   "--config", str(args.config.resolve()), "--out-dir", str(case_dir.resolve()),
                   "--batch", str(batch), "--warmup", str(args.warmup),
                   "--effective-batch", str(effective_batch),
                   "--measured", str(args.measured),
                   "--checkpointing" if checkpointing else "--no-checkpointing"]
        with (case_dir / "worker.log").open("w") as log:
            try:
                process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                         timeout=min(420, remaining), check=False)
                code = process.returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
        result_path = case_dir / "result.json"
        result = json.loads(result_path.read_text()) if result_path.exists() else {
            "outcome": "failed", "exit_code": code, "batch": batch,
            "checkpointing": checkpointing, "effective_batch": effective_batch}
        result["case"] = case_dir.name
        results.append(result)
        summary = dict(complete=len(results) == len(cases), cases=results,
                       config=str(args.config), slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                       source_sha256={name: sha256(ROOT / "scripts" / name) for name in
                                      ["benchmark_mdlm_batch.py", "mdlm_trainer.py", "train_mdlm.py"]})
        atomic_json(args.out_dir / "summary.json", summary)
        print(json.dumps(result), flush=True)
        if result.get("gpu_sharing_detected"):
            # Do not spend the remaining allocation collecting contaminated timings.
            break
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/tinygsm_mdlm_full_fixed512.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--batch", type=int, choices=[4, 8, 16, 32], default=4)
    parser.add_argument("--effective-batch", type=int, choices=[32, 128, 256], default=256)
    parser.add_argument("--checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--measured", type=int, default=3)
    parser.add_argument("--budget-seconds", type=int, default=1650)
    args = parser.parse_args()
    if args.warmup < 2 or args.measured < 3:
        parser.error("At least two warmup and three measured updates are required")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.worker:
        try:
            result = run_case(args)
        except Exception as exc:
            import torch
            atomic_json(args.out_dir / "result.json", dict(
                outcome="oom" if isinstance(exc, torch.OutOfMemoryError) else "failed",
                batch=args.batch, checkpointing=args.checkpointing, effective_batch=args.effective_batch,
                error=f"{type(exc).__name__}: {exc}"))
            raise
        atomic_json(args.out_dir / "result.json", result)
    else:
        results = run_sweep(args)
        if any(row.get("gpu_sharing_detected") for row in results):
            print("No recommendation: shared GPU detected. See summary.json.", flush=True)
        elif not any(row.get("usable_for_recommendation") for row in results):
            raise RuntimeError("No successful configuration with memory headroom")


if __name__ == "__main__":
    main()

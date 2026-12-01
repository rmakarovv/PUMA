"""Benchmark 16/32 per GPU, select capacity, then start a fresh 50k LoRA run.

Standard-library supervisor: each GPU probe gets a fresh torchrun process group,
so an OOM cannot leave a failed NCCL group or allocator in the training process.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def choose_batch(cases, preferred=32, fallback=16):
    for batch in (preferred, fallback):
        case = cases[batch]
        if case.get("complete") and case.get("fits_with_headroom") and case.get("uncontended"):
            return batch
    raise RuntimeError("Neither batch size passed the memory/headroom and contention checks")


def run(opts):
    out = opts.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "benchmark").exists() or (out / "training").exists():
        raise FileExistsError("Use a fresh run directory")
    verification = json.loads(opts.verification.read_text())
    assert verification["passed"] and verification["only_lora_parameters_trainable"]
    cfg = json.loads(opts.config.read_text())
    assert cfg["world_size"] == 2 and cfg["train_batch_size_per_gpu"] == 32
    assert cfg["fallback_batch_size_per_gpu"] == 16 and cfg["effective_batch_size"] == 256
    write_json(out / "requested_config.json", cfg)
    write_json(out / "status.json", dict(phase="benchmarking_lora_batches", complete=False,
                                        slurm_job_id=os.environ.get("SLURM_JOB_ID")))
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
               str(Path(__file__).with_name("train.py"))]
    cases = {}
    for batch in (16, 32):
        case_out = out / "benchmark" / f"batch_{batch}"
        case_out.mkdir(parents=True)
        case_cfg = dict(cfg, train_batch_size_per_gpu=batch,
                        gradient_accumulation_steps=cfg["effective_batch_size"] // (cfg["world_size"] * batch))
        config_path = case_out / "requested_config.json"
        write_json(config_path, case_cfg)
        print(f"LORA_CAPACITY_PROBE batch_per_gpu={batch}", flush=True)
        with open(case_out / "launcher.log", "w", buffering=1) as stream:
            result = subprocess.run(command + ["--benchmark", "--config", str(config_path), "--out-dir", str(case_out)],
                                    cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode == 0:
            cases[batch] = json.loads((case_out / "benchmark_result.json").read_text())
        else:
            log = (case_out / "launcher.log").read_text()
            if "CUDA out of memory" not in log and "CUDAOutOfMemoryError" not in log:
                raise RuntimeError(f"Batch {batch} benchmark failed for a non-OOM reason; see {case_out / 'launcher.log'}")
            cases[batch] = dict(complete=False, outcome="oom", batch_per_gpu=batch,
                                launcher_exit_code=result.returncode, log=str(case_out / "launcher.log"))
            write_json(case_out / "benchmark_result.json", cases[batch])
        print("LORA_CAPACITY_RESULT", json.dumps(cases[batch]), flush=True)
        write_json(out / "benchmark/summary.json", dict(complete=False, cases=cases))
    batch = choose_batch(cases)
    choice = dict(complete=True, preferred_batch_per_gpu=32, selected_batch_per_gpu=batch,
                  effective_batch=256, minimum_headroom_gib=cfg["minimum_headroom_gib"],
                  reason="Requested batch fits" if batch == 32 else "Batch 32 failed the capacity check; using verified batch 16",
                  cases=cases)
    write_json(out / "benchmark/summary.json", choice)
    selected = dict(cfg, train_batch_size_per_gpu=batch, gradient_accumulation_steps=256 // (2 * batch),
                    selected_after_capacity_probe=True)
    write_json(out / "config.json", selected)
    write_json(out / "status.json", dict(phase="launching_training", complete=False, batch_selection=choice["reason"],
                                        selected_batch_per_gpu=batch, slurm_job_id=os.environ.get("SLURM_JOB_ID")))
    print("LORA_BATCH_SELECTED", json.dumps({k: v for k, v in choice.items() if k != "cases"}), flush=True)
    # Fresh model, RNG and optimizer; capacity probe updates are discarded.
    subprocess.run(command + ["--config", str(out / "config.json"), "--out-dir", str(out)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    opts = parser.parse_args()
    try:
        run(opts)
    except BaseException as exc:
        opts.out_dir.mkdir(parents=True, exist_ok=True)
        state_path = opts.out_dir / "status.json"
        previous = json.loads(state_path.read_text()) if state_path.exists() else {}
        write_json(state_path, dict(previous, phase="failed", complete=False,
                                   failed_phase=previous.get("phase"), error=f"{type(exc).__name__}: {exc}"))
        raise


if __name__ == "__main__":
    main()

"""Fresh-process 16/32 microbatch probes, then a common 24-hour run plan."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def read_lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    opts = parser.parse_args()
    root = opts.root.resolve()
    assert os.environ.get("SLURM_JOB_ID"), "Benchmark on allocated compute nodes only"
    verification = json.loads((root / "verification/passed.json").read_text())
    assert verification["passed"] and verification["both_algorithms_resume_bitwise_identically"]
    results = []
    for batch in (16, 32):
        for algorithm in ("mdlm", "puma"):
            cfg = json.loads((Path(__file__).parent / f"{algorithm}_template.json").read_text())
            cfg.update(benchmark=True, train_batch_size_per_gpu=batch, gradient_accumulation_steps=128//batch,
                       data_directory="data/tinygsm_mdlm_50k_seed2026", train_examples=50000,
                       max_steps=8, warmup_steps=2, evaluation_steps=9999,
                       logging_steps=2, full_gsm8k_at_start=False, full_gsm8k_at_end=False)
            name = f"{algorithm}_b{batch}"
            out = root / "benchmark" / name
            config_path = root / "benchmark" / f"{name}.json"
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(json.dumps(cfg, indent=2)+"\n")
            command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
                       str(Path(__file__).parent / "train.py"), "--config", str(config_path), "--out-dir", str(out)]
            log = root / "benchmark" / f"{name}.log"
            print("BENCHMARK", name, flush=True)
            with open(log, "w") as stream:
                result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                errors = [json.loads(p.read_text()).get("error", "") for p in out.glob("error_rank_*.json")]
                if not any("OutOfMemoryError" in e or "out of memory" in e.lower() for e in errors):
                    raise RuntimeError(f"Unexpected benchmark failure in {name}; inspect {log}")
                results.append(dict(algorithm=algorithm, batch=batch, passed=False, reason="CUDA OOM", errors=errors))
                print("BENCHMARK_OOM", name, flush=True)
                continue
            completed = json.loads((out / "benchmark_result.json").read_text())
            timings = [p for p in read_lines(out / "throughput.jsonl") if p["step"] > 3]
            memory = sum([read_lines(out / f"vram_rank_{rank}.jsonl") for rank in (0, 1)], [])
            shared = any(p.get("process_snapshot", {}).get("foreign_pids") for p in memory)
            telemetry = not any(p.get("telemetry_error") for p in memory)
            # Reserved allocator cache is reclaimable: do not reject a fit by a
            # tiny nvidia-smi free-memory shortfall, as happened in the LoRA pilot.
            margins = []
            for rank in (0, 1):
                samples = [p for p in memory if p["rank"] == rank]
                external = max(p["device_used_gib"]-p["reserved_gib"] for p in samples)
                margins.append(min(p["total_gib"] for p in samples)
                               -max(p["peak_allocated_gib"] for p in samples)-external)
            seconds = statistics.mean(p["compute_seconds"] for p in timings)
            record = dict(algorithm=algorithm, batch=batch, passed=True,
                          suitable=not shared and telemetry and min(margins)>=2,
                          seconds_per_update=seconds, states_per_second=256/seconds,
                          headroom_gib_per_rank=margins, shared_gpu=shared, telemetry_complete=telemetry,
                          peak_allocated_gib=max(p["peak_allocated_gib"] for p in memory),
                          validation_check=completed["validation_check"])
            results.append(record)
            print("BENCHMARK_RESULT", json.dumps(record), flush=True)
    eligible = []
    for batch in (16, 32):
        pair = [r for r in results if r["batch"] == batch]
        if len(pair) == 2 and all(r.get("suitable") for r in pair):
            eligible.append((max(r["seconds_per_update"] for r in pair), batch))
    if not eligible:
        (root / "benchmark/results.json").write_text(json.dumps(results, indent=2)+"\n")
        raise RuntimeError("No uncontended, fully observed common microbatch with memory headroom")
    worst_seconds, selected = min(eligible)
    prior = json.loads((ROOT / "runs/puma_smoke_20260918/gpu/capacity_24h.json").read_text())
    eval_seconds = max(1200, prior["full_gsm8k_seconds"]+60)
    # Keep both runs within 24h at the same update count. 18k is an upper cap;
    # include 15% training-time margin, full test passes, checkpoints and 1h reserve.
    def projected(steps):
        evaluations = 1 + math.ceil(steps/2000)
        return steps*worst_seconds*1.15 + evaluations*eval_seconds + (evaluations+1)*60 + 3600
    feasible = [steps for steps in range(2000, 18001, 1000) if projected(steps) <= 24*3600]
    if not feasible:
        raise RuntimeError("Measured training too slow for the proposed 24-hour comparison")
    steps = max(feasible)
    plan = dict(passed=True, slurm_job_id=os.environ["SLURM_JOB_ID"], benchmark_results=results,
                selected_microbatch=selected, effective_batch=256, gradient_accumulation_steps=128//selected,
                max_steps=steps, sequence_state_presentations=steps*256, train_examples=800000,
                warmup_steps=steps//20, worst_measured_seconds_per_update=worst_seconds,
                projected_hours_with_margin=projected(steps)/3600,
                full_gsm8k_passes=1+math.ceil(steps/2000), full_gsm8k_budget_seconds=eval_seconds,
                resource_budget="two GPUs per job, 24h each", source_smoke="258763")
    (root / "benchmark/plan.json").write_text(json.dumps(plan, indent=2)+"\n")
    for algorithm in ("mdlm", "puma"):
        cfg = json.loads((Path(__file__).parent / f"{algorithm}_template.json").read_text())
        cfg.update(train_batch_size_per_gpu=selected, gradient_accumulation_steps=128//selected,
                   max_steps=steps, warmup_steps=steps//20, benchmark=False)
        (root / f"{algorithm}_config.json").write_text(json.dumps(cfg, indent=2)+"\n")
    print("MATCHED_PLAN", json.dumps(plan), flush=True)


if __name__ == "__main__":
    main()

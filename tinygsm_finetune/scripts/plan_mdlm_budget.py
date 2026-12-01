"""Compute a 24-hour, single-A100 plan from observed timings; stdlib only."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics

from mdlm_support import ROOT, atomic_json


def wilson(correct, n):
    z = 1.959963984540054
    p = correct / n
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return [center - half, center + half]


def budget(step_seconds, validation_256_seconds, *, effective_batch=256, reserve_seconds=5400):
    # Hold validation frequency fixed in example presentations, not optimizer steps.
    assert 32000 % effective_batch == 0 and 160000 % effective_batch == 0
    small_interval, large_interval = 32000 // effective_batch, 160000 // effective_batch
    def cost(steps):
        large = set(range(0, steps + 1, large_interval)) | {steps}
        small = set(range(small_interval, steps + 1, small_interval)) - large
        evaluation_seconds = (len(small) + 4 * len(large)) * validation_256_seconds
        return dict(steps=steps, effective_batch=effective_batch,
                    example_presentations=effective_batch * steps,
                    sequence_positions=effective_batch * steps * 512,
                    train_seconds=steps * step_seconds, validation_seconds=evaluation_seconds,
                    validation_256_passes=len(small), validation_1024_passes=len(large),
                    reserve_seconds=reserve_seconds,
                    total_seconds=steps * step_seconds + evaluation_seconds + reserve_seconds)
    fitting = [cost(s) for s in range(10, int(86400 / step_seconds) + 1, 10)
               if cost(s)["total_seconds"] <= 86400]
    return max(fitting, key=lambda item: item["steps"]) if fitting else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/mdlm_fixed512_20260917/full")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--effective-batch", type=int, choices=[128, 256], default=256)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((args.run_dir / "config.json").read_text())
    assert cfg["train_batch_size"] * cfg["gradient_accumulation_steps"] == 32
    rows = [json.loads(s) for s in (args.run_dir / "training_metrics.jsonl").read_text().splitlines()]
    train = [r for r in rows if "loss" in r]
    times = [(b["elapsed_seconds"] - a["elapsed_seconds"]) / (b["step"] - a["step"])
             for a, b in zip(train, train[1:]) if a["step"] % cfg["evaluation_steps"] != 0]
    current_step_seconds = statistics.median(times)
    projected_step_seconds = current_step_seconds * args.effective_batch / 32
    validations = [json.loads(p.read_text()) for p in sorted((args.run_dir / "validation").glob("step_*/metrics.json"))]
    eval_seconds = statistics.median(v["elapsed_seconds"] for v in validations)
    runtime = json.loads((args.run_dir / "runtime.json").read_text())
    if (args.run_dir / "training_result.json").exists():
        peak = json.loads((args.run_dir / "training_result.json").read_text())["peak_gpu_allocated_gib"]
    else:
        # Read the latest training log status when available; fallback is a recorded observation.
        peak = json.loads((args.run_dir / "status.json").read_text()).get("peak_gpu_allocated_gib", 12.249497413635254)
    fixed_memory = runtime["total_parameters"] * (4 * 4 + 2) / 1024**3
    memory_estimates = [{"batch": b, "estimated_allocated_gib": fixed_memory + b / 4 * (peak - fixed_memory)}
                        for b in [4, 8, 16, 32]]
    precision = []
    for n in [256, 1024, 2048]:
        lo, hi = wilson(n / 4, n)
        precision.append(dict(examples=n, accuracy_assumption=.25, wilson_95=[lo, hi],
                              half_width_percentage_points=50 * (hi-lo),
                              estimated_evaluation_minutes=eval_seconds * n / 256 / 60))
    report = dict(
        updated_utc=datetime.now(timezone.utc).isoformat(), source_run=str(args.run_dir),
        hardware="One A100-SXM4-40GB", current_step_seconds=current_step_seconds,
        current_effective_batch=32, proposed_effective_batch=args.effective_batch,
        projected_step_seconds=projected_step_seconds,
        projection_note="Before the benchmark, project the larger effective batch from observed examples/second; fewer optimizer updates may improve throughput. This is not a measured batch-256 timing.",
        current_examples_per_second=32 / current_step_seconds,
        train_only_24h_presentations=int(86400 / current_step_seconds) * 32,
        validation_256_seconds=eval_seconds, memory_estimates=memory_estimates,
        memory_estimate_caveat="First-order extrapolation from one measured batch size; not a fit guarantee. Ignores changing temporary allocations and allocator/runtime overhead.",
        validation_precision=precision,
        current_speed_plan=budget(projected_step_seconds, eval_seconds, effective_batch=args.effective_batch),
        current_speed_plan_with_10pct_training_margin=budget(projected_step_seconds * 1.1, eval_seconds, effective_batch=args.effective_batch),
        evaluation_schedule=f"256 validation examples every 32,000 training presentations ({32000//args.effective_batch} updates), replaced by 1024 every 160,000 ({160000//args.effective_batch} updates); 1024 also at step 0 and final.",
        reserve_note="1.5 hours for final GSM8K evaluation(s), checkpoint IO, startup and contingency; confirm final-evaluation duration before launch.",
        current_validation=[{k:v[k] for k in ["step", "correct", "examples", "accuracy", "accuracy_wilson_95"]} for v in validations],
        benchmark_status="pending")
    if args.benchmark and args.benchmark.exists():
        bench = json.loads(args.benchmark.read_text())
        eligible = [r for r in bench["cases"] if r.get("usable_for_recommendation") and r.get("effective_batch") == args.effective_batch]
        report["benchmark_status"] = "complete" if bench["complete"] else "partial"
        if any(r.get("gpu_sharing_detected") for r in bench["cases"]):
            report["benchmark_status"] = "blocked_shared_gpu"
            eligible = []
        report["benchmark_cases"] = bench["cases"]
        if eligible:
            best = min(eligible, key=lambda r:r["median_step_seconds"])
            report["benchmark_recommendation"] = best
            conservative_step = max(best["p90_step_seconds"], 1.1 * best["median_step_seconds"])
            report["benchmarked_plan_with_margin"] = budget(conservative_step, eval_seconds, effective_batch=args.effective_batch)
    atomic_json(args.out_dir / "plan.json", report)
    plan = report["current_speed_plan"]
    safer = report["current_speed_plan_with_10pct_training_margin"]
    lines = ["# Full MDLM: batch sizing and 24-hour plan", "",
             f"Updated: {report['updated_utc']}. One A100-40GB; 512 total training positions; proposed effective batch {args.effective_batch}.", "",
             f"Measured pilot (effective batch 32): {current_step_seconds:.3f} seconds/update, {32/current_step_seconds:.2f} examples/second.",
             f"Training alone for 24 hours: {report['train_only_24h_presentations']:,} example presentations.", "",
             "## Batch sizing", "",
             "PUMA's reported global batch is 32 per GPU × 8 GPUs = 256. The pilot's effective batch 32 is only a reference. Benchmark microbatches 4/8/16/32 with accumulation 64/32/16/8 to reach 256 on one GPU, also testing whether activation checkpointing is still beneficial. Accumulation matches examples per update; it does not provide eight GPUs' throughput. Keep at least 4 GiB and 10% device-memory headroom. Select throughput, not maximum memory occupancy.", "",
             "Check compute-process IDs on the allocated GPU UUID before and after each benchmark case. If another process is detected, stop the sweep and withhold a recommendation. These snapshots cannot exclude every transient competing process. GPU memory occupancy is not an exclusivity mechanism.", "",
             "The following memory values are provisional estimates, not measured capacities. Fixed FP32 weights, gradients and Adam states plus the resident BF16 inference copy are estimated at " + f"{fixed_memory:.2f} GiB.", "",
             "| Microbatch | Estimated allocated GiB |", "| --- | ---: |"]
    lines += [f"| {r['batch']} | {r['estimated_allocated_gib']:.1f} |" for r in memory_estimates]
    lines += ["", report["memory_estimate_caveat"], "", "## Validation", "",
              "Approximate precision at 25% accuracy, using [Wilson 95% intervals](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm). These intervals measure sampling uncertainty over examples, not variation across training seeds.", "",
              "| Examples | Approximate half-width, percentage points | Estimated minutes/pass |", "| --- | ---: | ---: |"]
    lines += [f"| {r['examples']} | {r['half_width_percentage_points']:.1f} | {r['estimated_evaluation_minutes']:.1f} |" for r in precision]
    lines += ["", "Keep the current 256 as a frequent monitor; expand to a fixed 1,024-example validation set for milestones. Add 768 examples never used in the existing training set. Exclude the entire validation set from future training, including normalized question duplicates. Simply increasing validation_examples in the current preparation script would move previously trained examples into validation; that is unsuitable for continued training or comparison with existing checkpoints.", "",
              "TinyGSM validation references are executions of supplied Python solutions, not independently verified math labels. Keep all 1,319 official GSM8K test questions for final evaluation; do not tune or select checkpoints on that test set.", "", "## 24-hour allocation", "",
              report["evaluation_schedule"], report["reserve_note"], "",
              report["projection_note"], "",
              f"At current speed: {plan['steps']:,} updates / {plan['example_presentations']:,} presentations / {plan['sequence_positions']/1e6:.1f} million total sequence positions.",
              f"Allowing training to be 10% slower: {safer['steps']:,} updates / {safer['example_presentations']:,} presentations.",
              f"The current-speed plan uses {plan['train_seconds']/3600:.2f} hours training, {plan['validation_seconds']/3600:.2f} hours validation and 1.5 hours reserve.", "",
              "These are presentations, not unique examples. Reusing 50k examples would mean roughly 10–11 passes. A 250k–500k unique-example pool is a more useful next scale-up (roughly 1–2 passes); the existing source cache contains one million rows, though final eligibility and deduplication must be checked. Total positions include prompt and terminal padding, not just useful answer tokens.", "", "## Current full-tuning curve", "",
              "| Step | Correct / 256 | Accuracy |", "| --- | ---: | ---: |"]
    lines += [f"| {r['step']} | {r['correct']} | {r['accuracy']:.2%} |" for r in validations]
    lines += ["", f"Benchmark status: **{report['benchmark_status']}**. No 24-hour training job is launched by this planner."]
    if "benchmark_recommendation" in report:
        b = report["benchmark_recommendation"]
        p = report["benchmarked_plan_with_margin"]
        lines += ["", f"Best short benchmark: microbatch {b['batch']} × accumulation {b['accumulation']}, activation checkpointing {b['checkpointing']}; {b['median_step_seconds']:.3f} s/update, {b['headroom_gib']:.1f} GiB estimated headroom.",
                  f"Revised budget with a throughput margin: {p['steps']:,} updates / {p['example_presentations']:,} presentations. Validate sustained speed and generation after adopting the new configuration."]
    (args.out_dir / "PLAN.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k:report[k] for k in ["current_step_seconds", "train_only_24h_presentations", "current_speed_plan", "current_speed_plan_with_10pct_training_margin", "benchmark_status"]}, indent=2))


if __name__ == "__main__":
    main()

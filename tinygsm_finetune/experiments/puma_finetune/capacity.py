"""Derive a 24-hour planning envelope from the actual PUMA GPU smoke logs."""
import argparse
import json
import math
from pathlib import Path
import statistics


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def write_report(out):
    out = Path(out)
    cfg = json.loads((out / "config.json").read_text())
    rows = read_jsonl(out / "throughput.jsonl")
    stable = [r for r in rows if r["step"] > max(5, cfg["warmup_steps"])]
    if len(stable) < 3:
        raise ValueError("Need at least three post-warmup updates to estimate capacity")
    seconds = statistics.mean(r["compute_seconds"] for r in stable)
    batch = cfg["effective_batch_size"]
    rate = batch / seconds
    recent = stable[len(stable)//2:]
    fresh_fraction = sum(r["fresh_rows_this_update"] for r in recent) / sum(r["state_presentations"] for r in recent)
    full_path = out / "gsm8k_full_curve.json"
    full = json.loads(full_path.read_text()) if full_path.exists() else []
    monitor = json.loads((out / "gsm8k_monitor_curve.json").read_text())
    if full:
        eval_seconds = statistics.mean(r["elapsed_seconds"] for r in full)
        evaluation_basis = "measured full 1,319-question GSM8K evaluation"
    else:
        eval_seconds = max(r["elapsed_seconds"] * 1319 / r["examples"] for r in monitor) * 1.25
        evaluation_basis = "subset extrapolation, with 25% added; full-test timing pending"
    vram = sum([read_jsonl(out / f"vram_rank_{rank}.jsonl") for rank in range(2)], [])
    shared = any(r.get("process_snapshot", {}).get("foreign_pids") for r in vram)
    telemetry_errors = any(r.get("telemetry_error") for r in vram)
    budget, interval, reserve, checkpoint_seconds = 24*3600, 2000, 3600, 60
    # Start + every 2,000 updates + final, avoiding a duplicate final evaluation.
    def project(steps, slowdown):
        evals = 1 + math.ceil(steps/interval)
        total = steps*seconds*slowdown + evals*eval_seconds + (evals+1)*checkpoint_seconds + reserve
        return dict(optimizer_steps=steps, state_presentations=steps*batch,
                    fresh_row_draws_estimate=round(steps*batch*fresh_fraction),
                    full_gsm8k_evaluations=evals, train_hours=steps*seconds*slowdown/3600,
                    gsm8k_hours=evals*eval_seconds/3600, reserve_hours=reserve/3600,
                    checkpoint_hours=(evals+1)*checkpoint_seconds/3600,
                    total_hours=total/3600, throughput_slowdown_factor=slowdown)

    scenarios = {}
    for name, slowdown in [("measured_throughput", 1.), ("conservative_15_percent_slower", 1.15)]:
        steps = 100
        while project(steps+100, slowdown)["total_hours"]*3600 <= budget:
            steps += 100
        scenarios[name] = project(steps, slowdown)
    result = dict(
        valid_for_capacity_recommendation=not shared and not telemetry_errors,
        shared_gpu_detected=shared, telemetry_errors=telemetry_errors,
        effective_batch=batch, steady_seconds_per_optimizer_step=seconds,
        steady_state_presentations_per_second=rate,
        recent_fresh_draws_per_state=fresh_fraction,
        recent_states_per_fresh_draw=1/fresh_fraction if fresh_fraction else None,
        full_gsm8k_seconds=eval_seconds, evaluation_basis=evaluation_basis,
        peak_allocated_gib_per_rank={str(rank): max(r["peak_allocated_gib"] for r in vram if r["rank"]==rank)
                                     for rank in range(2)},
        peak_device_used_gib_per_rank={str(rank): max(r["device_used_gib"] for r in vram if r["rank"]==rank)
                                       for rank in range(2)},
        scenarios=scenarios,
        caveats=["Fresh draws are estimated from the end of a short smoke test; collapse and learning change chain length.",
                 "Fresh rows loaded include the next stream buffer; loading a row does not guarantee it has already been trained.",
                 "Fresh draws may repeat corpus rows after a source epoch. They are not unique-example counts.",
                 "Capacity does not establish that a longer fine-tune improves accuracy.",
                 "A large run needs its own LR horizon/warmup and microbatch validation before submission."])
    (out / "capacity_24h.json").write_text(json.dumps(result, indent=2)+"\n")
    lines = ["# PUMA fine-tuning smoke and 24-hour estimate", "",
             f"Measured: {rate:.2f} sequence states/s, {seconds:.3f} s/update, effective batch {batch}.", "",
             f"GSM8K (512 total, greedy top-2): {eval_seconds/60:.2f} min per full test ({evaluation_basis}).", "",
             "| Plan | Updates | Training state presentations | Estimated fresh draws | GSM8K passes | Total hours |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, row in scenarios.items():
        lines.append(f"| {name} | {row['optimizer_steps']:,} | {row['state_presentations']:,} | "
                     f"{row['fresh_row_draws_estimate']:,} | {row['full_gsm8k_evaluations']} | {row['total_hours']:.2f} |")
    lines += ["", "Every plan reserves one hour plus 60 seconds per checkpoint; full GSM8K at the start, "
              "every 2,000 updates and at the end.", "", "Fresh-example estimates change as collapse changes chain length. "
              "Track fresh draws, unique rows loaded, and sequence-state presentations separately.", "",
              "| Smoke step | Fixed GSM8K subset correct | Accuracy |", "| ---: | ---: | ---: |"]
    for row in monitor:
        lines.append(f"| {row['step']} | {row['correct']}/{row['examples']} | {row['accuracy']:.2%} |")
    if full:
        row = full[-1]
        lines += ["", f"Final complete GSM8K test: {row['correct']}/{row['examples']} = {row['accuracy']:.2%}."]
    lines += ["", "This is a full fine-tuning smoke, not a controlled accuracy comparison with the earlier MDLM pilots. "
              "Those used different optimizer-step budgets, loss normalization and/or decoding policies. "
              "The reference PUMA loss is mean NLL over masked positions per sequence; the previous dLLM "
              "baseline used sampled-time 1/t token normalization.", ""]
    (out / "REPORT.md").write_text("\n".join(lines))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs, ys = [r["step"] for r in monitor], [100*r["accuracy"] for r in monitor]
    lower = [100*(r["accuracy"]-r["accuracy_wilson_95"][0]) for r in monitor]
    upper = [100*(r["accuracy_wilson_95"][1]-r["accuracy"]) for r in monitor]
    ax.errorbar(xs, ys, yerr=[lower, upper], marker="o", capsize=4,
                label=f"Fixed GSM8K subset ({monitor[0]['examples']} questions)")
    if full and monitor[0]["examples"] != 1319:
        ax.scatter([r["step"] for r in full], [100*r["accuracy"] for r in full], marker="s",
                   label="Complete GSM8K test (1,319 questions)", zorder=4)
    ax.set(xlabel="Optimizer steps", ylabel="Numeric answer accuracy (%)",
           title="Qwen MDLM PUMA smoke · 512 total tokens · two reveals")
    ax.grid(axis="y", alpha=.3)
    ax.legend()
    fig.text(.5, .01, "Bars: 95% Wilson intervals over questions; one training seed.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(out / "gsm8k_curve.png", dpi=160)
    fig.savefig(out / "gsm8k_curve.pdf")
    plt.close(fig)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    print(json.dumps(write_report(parser.parse_args().out_dir), indent=2))

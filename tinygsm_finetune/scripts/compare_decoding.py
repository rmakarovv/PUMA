#!/usr/bin/env python3
"""Validate completed decoding runs, then write a table and comparison plot."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_run(variant, base_protocol, baseline_prepared):
    directory = Path(variant.get("reuse", variant.get("run_directory")))
    metrics = json.loads((directory / "metrics.json").read_text())
    cfg = json.loads((directory / "config.json").read_text())
    prepared = json.loads((directory / "prepared.json").read_text())
    if prepared["sha256"] != baseline_prepared["sha256"]:
        raise ValueError(f"Data/model/scorer artifacts changed for {variant['name']}")
    if prepared["packages"] != baseline_prepared["packages"]:
        raise ValueError(f"Prepared environment changed for {variant['name']}")
    allowed = {"max_new_tokens", "diffusion_layout", "block_size"}
    changed = {k for k in set(base_protocol) | set(cfg) if base_protocol.get(k) != cfg.get(k)}
    if changed - allowed or metrics["protocol"] != cfg:
        raise ValueError(f"Uncontrolled protocol change for {variant['name']}")
    if (cfg["max_new_tokens"], cfg["diffusion_layout"], cfg.get("block_size")) != (
            variant["budget"], variant["layout"], variant["block_size"]):
        raise ValueError("Run settings do not match the experiment manifest")
    if "config_sha256" in variant:
        if sha256(directory / "config.json") != variant["config_sha256"]:
            raise ValueError("Submitted configuration changed")
    n = cfg["expected_examples"]
    rows = [json.loads(line) for line in (directory / "predictions.jsonl").read_text().splitlines()]
    if not metrics["complete"] or len(rows) != n or {r["row_id"] for r in rows} != set(range(n)):
        raise ValueError(f"Missing or duplicate predictions for {variant['name']}")
    if any(len(r["output_ids"]) != cfg["max_new_tokens"] or
           r["denoising_steps"] != cfg["max_new_tokens"] for r in rows):
        raise ValueError("Unexpected generation budget or reveal count")
    correct = sum(r["correct"] for r in rows)
    numeric = sum(r["predicted_number"] is not None for r in rows)
    if metrics["examples"] != n or metrics["correct"] != correct or metrics["accuracy"] != correct / n:
        raise ValueError("Prediction correctness does not match final metrics")
    if metrics["numeric_program_rate"] != numeric / n:
        raise ValueError("Numeric-program count does not match final metrics")
    if metrics["status_counts"] != dict(Counter(r["status"] for r in rows)):
        raise ValueError("Prediction statuses do not match final metrics")
    summary = {"variant": variant["name"], "layout": variant["layout"],
               "block_size": variant["block_size"], "response_tokens": variant["budget"],
               "correct": correct, "total": n, "accuracy_percent": 100 * correct / n,
               "wilson_lower_percent": 100 * metrics["accuracy_wilson_95"][0],
               "wilson_upper_percent": 100 * metrics["accuracy_wilson_95"][1],
               "numeric_program_percent": 100 * numeric / n,
               "syntax_valid_percent": 100 * metrics["syntax_valid_rate"],
               "no_stop_percent": 100 * metrics["no_stop_token_rate"],
               "mean_completion_tokens": metrics["mean_completion_tokens"],
               "elapsed_minutes": metrics["elapsed_seconds"] / 60,
               "peak_gpu_allocated_gib": metrics["peak_gpu_allocated_gib"],
               "job_id": metrics["runtime"]["slurm_job_id"], "directory": str(directory)}
    return summary, {r["row_id"]: r for r in rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.experiment / "manifest.json").read_text())
    reference = Path(next(v["reuse"] for v in manifest["variants"] if v["name"] == "full_256"))
    base_protocol = json.loads((reference / "config.json").read_text())
    baseline_prepared = json.loads((reference / "prepared.json").read_text())
    summaries, predictions = [], {}
    for variant in manifest["variants"]:
        summary, rows = read_run(variant, base_protocol, baseline_prepared)
        summaries.append(summary)
        predictions[variant["name"]] = rows
    # All methods must answer exactly the same questions with the same prompt lengths.
    baseline = predictions["full_256"]
    for name, rows in predictions.items():
        for row_id, row in rows.items():
            for field in ("question", "answer", "prompt_tokens"):
                if row[field] != baseline[row_id][field]:
                    raise ValueError(f"Evaluation sample changed: {name} row {row_id} {field}")
    paired = []
    for before, after in [("full_256", "block64_256"), ("full_512", "block64_512"),
                          ("full_256", "full_512"), ("block64_256", "block64_512")]:
        gains = sum(not predictions[before][i]["correct"] and predictions[after][i]["correct"] for i in baseline)
        losses = sum(predictions[before][i]["correct"] and not predictions[after][i]["correct"] for i in baseline)
        paired.append({"before": before, "after": after, "newly_correct": gains,
                       "newly_wrong": losses, "accuracy_difference_pp": 100 * (gains - losses) / len(baseline)})
    (args.experiment / "comparison.json").write_text(json.dumps({"variants": summaries, "paired": paired}, indent=2) + "\n")
    with open(args.experiment / "comparison.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    report = ["# Qwen-Coder MDLM decoding comparison", "",
              "All 1,319 GSM8K test questions; zero-shot Python answers; one token revealed per step.",
              "Budgets count response tokens, excluding the prompt. Same checkpoint, questions, prompt and scorer.", "",
              "| Decoding | Response budget | Correct | Accuracy | Numeric programs | Minutes |",
              "|---|---:|---:|---:|---:|---:|"]
    for s in summaries:
        label = "Full sequence" if s["layout"] == "full" else "64-token blocks"
        report.append(f"| {label} | {s['response_tokens']} | {s['correct']}/{s['total']} | "
                      f"{s['accuracy_percent']:.2f}% | {s['numeric_program_percent']:.2f}% | {s['elapsed_minutes']:.1f} |")
    report += ["", "The full-sequence/256 result reuses completed job 248641.",
               "Plot intervals are Wilson 95% intervals over test questions, not training seeds."]
    (args.experiment / "RESULTS.md").write_text("\n".join(report) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    width = .34
    indexed = {s["variant"]: s for s in summaries}
    for label, prefix, offset, color in [("Full sequence", "full", -width / 2, "#637ff5"),
                                          ("64-token blocks", "block64", width / 2, "#109f7d")]:
        values = [indexed[f"{prefix}_{budget}"] for budget in (256, 512)]
        x = [i + offset for i in range(2)]
        accuracy = [s["accuracy_percent"] for s in values]
        errors = [[s["accuracy_percent"] - s["wilson_lower_percent"] for s in values],
                  [s["wilson_upper_percent"] - s["accuracy_percent"] for s in values]]
        bars = axes[0].bar(x, accuracy, width, label=label, color=color, yerr=errors, capsize=4)
        axes[0].bar_label(bars, labels=[f"{s['correct']}/{s['total']}" for s in values], padding=16, fontsize=8)
        axes[1].bar(x, [s["numeric_program_percent"] for s in values], width, label=label, color=color)
    for ax, title in zip(axes, ("Correct answers", "Programs returning a number")):
        ax.set_xticks([0, 1], ["256", "512"])
        ax.set_xlabel("Response-token budget")
        ax.set_title(title)
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.grid(axis="y", alpha=.25)
        ax.set_axisbelow(True)
    axes[0].set_ylim(0, max(s["wilson_upper_percent"] for s in summaries) * 1.35 + 1)
    axes[1].set_ylim(0, 100)
    axes[1].legend(loc="lower right")
    fig.suptitle("Qwen2.5-Coder MDLM · GSM8K · pretrained weights")
    fig.text(.5, .015, "1,319 questions · one reveal per step · 95% Wilson intervals over questions", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .95))
    fig.savefig(args.experiment / "comparison.png", dpi=180)
    fig.savefig(args.experiment / "comparison.pdf")
    plt.close(fig)
    print("\n".join(report), flush=True)


if __name__ == "__main__":
    main()

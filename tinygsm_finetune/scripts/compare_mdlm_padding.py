"""Compare matched dynamic versus fixed-512 training and report the extra decoder."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from mdlm_support import ROOT, atomic_json, sha256


def read_evaluation(directory, *, total512=False):
    metrics = json.loads((directory / "metrics.json").read_text())
    protocol = metrics["protocol"]
    if not metrics["complete"] or metrics["examples"] != 1319:
        raise ValueError(f"Incomplete evaluation: {directory}")
    expected = json.loads((ROOT / "configs" / (
        "qwen_coder_gsm8k_total512.json" if total512 else "qwen_coder_gsm8k.json")).read_text())
    if protocol != expected:
        raise ValueError(f"Different evaluation protocol: {directory}")
    rows = [json.loads(line) for line in (directory / "predictions.jsonl").read_text().splitlines()]
    if len(rows) != 1319 or {r["row_id"] for r in rows} != set(range(1319)):
        raise ValueError(f"Incomplete predictions: {directory}")
    if sum(r["correct"] for r in rows) != metrics["correct"]:
        raise ValueError(f"Inconsistent accuracy: {directory}")
    if total512 and any(r["prompt_tokens"] + len(r["output_ids"]) != 512 for r in rows):
        raise ValueError(f"Not exactly 512 total tokens: {directory}")
    if not total512 and any(len(r["output_ids"]) != 256 for r in rows):
        raise ValueError(f"Not exactly 256 response positions: {directory}")
    return metrics


def read_case(path, mode, padding):
    run = Path(path)
    config = json.loads((run / "config.json").read_text())
    train = json.loads((run / "training_result.json").read_text())
    curve = json.loads((run / "validation_curve.json").read_text())
    if config.get("training_mode", "lora") != mode or config.get("training_padding", "longest") != padding:
        raise ValueError(f"Unexpected training variant: {run}")
    if not train["complete"] or train["steps"] != 2000 or config["max_sequence_length"] != 512:
        raise ValueError(f"Incomplete training: {run}")
    if [r["step"] for r in curve] != [0, 500, 1000, 1500, 2000] or any(
            not r["complete"] or r["examples"] != 256 for r in curve):
        raise ValueError(f"Incomplete held-out curve: {run}")
    evaluation = read_evaluation(run / "gsm8k_final")
    extra = read_evaluation(run / "gsm8k_total512", total512=True) if padding == "max_length" else None
    counts = train["target_composition"]
    summary = dict(mode=mode, padding=padding, run=str(run),
                   held_out_correct=curve[-1]["correct"], gsm8k_correct=evaluation["correct"],
                   gsm8k_accuracy=evaluation["accuracy"], numeric_program_rate=evaluation["numeric_program_rate"],
                   mean_completion_tokens=evaluation["mean_completion_tokens"],
                   gsm8k_total512_correct=extra["correct"] if extra else None,
                   gsm8k_total512_accuracy=extra["accuracy"] if extra else None,
                   recorded_padding_fraction=counts["pad_target_tokens"] / counts["target_tokens"],
                   peak_gpu_allocated_gib=train["peak_gpu_allocated_gib"])
    return config, curve, summary, sha256(run / "data_manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.comparison / "manifest.json").read_text())
    records = []
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    colors = {"lora": "#6381ed", "full": "#179b76"}
    for mode in ("lora", "full"):
        previous, previous_hash = None, None
        for padding, paths in (("longest", manifest["reference_runs"]), ("max_length", manifest["runs"])):
            config, curve, summary, data_hash = read_case(paths[mode], mode, padding)
            if previous is not None:
                changed = {k for k in set(config) | set(previous) if config.get(k) != previous.get(k)}
                if changed - {"experiment", "training_padding"} or data_hash != previous_hash:
                    raise ValueError(f"Unmatched padding ablation for {mode}: {sorted(changed)}")
            previous, previous_hash = config, data_hash
            label = f"{'LoRA' if mode == 'lora' else 'Full'} · {'dynamic' if padding == 'longest' else 'fixed 512'}"
            style = "--" if padding == "longest" else "-"
            axes[0, 0].plot([r["step"] for r in curve], [r["accuracy"] for r in curve],
                            style, marker="o", color=colors[mode], label=label)
            axes[1, 0].plot([r["step"] for r in curve], [r["mean_completion_tokens"] for r in curve],
                            style, marker="o", color=colors[mode], label=label)
            records.append(dict(label=label, **summary))
    axes[0, 0].set(title="Held-out TinyGSM · 256 response positions", xlabel="Optimizer steps", ylabel="Correct answers")
    axes[0, 0].legend(fontsize=9)
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1))
    rates = [r["gsm8k_accuracy"] for r in records]
    axes[0, 1].bar([r["label"].replace(" · ", "\n") for r in records], rates,
                   color=[colors[r["mode"]] for r in records], alpha=.85)
    for i, row in enumerate(records):
        axes[0, 1].text(i, rates[i]+.005, f"{row['gsm8k_correct']}/1319", ha="center", fontsize=9)
    baseline = json.loads((ROOT / "runs/qwen_coder_baseline_248641/metrics.json").read_text())["accuracy"]
    axes[0, 1].axhline(baseline, color="gray", linestyle=":", label="Pretrained baseline")
    axes[0, 1].legend(fontsize=9)
    axes[0, 1].set(title="GSM8K · matched 256-response evaluation", ylim=(0, min(1, max(rates+[baseline])+.10)))
    axes[0, 1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 0].set(title="Mean completion length before stop", xlabel="Optimizer steps", ylabel="Tokens", ylim=(0, 260))
    fixed = [r for r in records if r["padding"] == "max_length"]
    axes[1, 1].bar([r["mode"] for r in fixed], [r["gsm8k_total512_accuracy"] for r in fixed],
                   color=[colors[r["mode"]] for r in fixed])
    for i, row in enumerate(fixed):
        axes[1, 1].text(i, row["gsm8k_total512_accuracy"]+.005,
                        f"{row['gsm8k_total512_correct']}/1319", ha="center", fontsize=9)
    axes[1, 1].set(title="GSM8K · 512 total positions\nFixed-512 trained models only",
                   ylim=(0, min(1, max(r["gsm8k_total512_accuracy"] for r in fixed)+.10)))
    axes[1, 1].yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.25)
    fig.suptitle("Qwen-Coder MDLM · dynamic versus fixed-512 training padding · seed 2026")
    fig.tight_layout()
    fig.savefig(args.comparison / "padding_comparison.png", dpi=180)
    fig.savefig(args.comparison / "padding_comparison.pdf")
    atomic_json(args.comparison / "padding_comparison.json", dict(complete=True, records=records,
        note="One seed. Padding ablation uses the same 256-response decoder; total512 is an additional decoding experiment. Losses include padding and are not directly comparable across training padding strategies."))
    with open(args.comparison / "padding_comparison.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    report = "# Fixed-512 training padding comparison\n\n"
    for row in records:
        report += f"- {row['label']}: GSM8K {row['gsm8k_correct']}/1319 ({row['gsm8k_accuracy']:.2%}); TinyGSM validation {row['held_out_correct']}/256.\n"
    report += "\nAdditional 512-total-token evaluation on the fixed-512 trained checkpoints:\n\n"
    for row in fixed:
        report += f"- {row['mode']}: {row['gsm8k_total512_correct']}/1319 ({row['gsm8k_total512_accuracy']:.2%}).\n"
    report += "\nWithin each LoRA/full pair, only training padding changes. The data, seed, learning rate, batch, steps and primary evaluation are matched. The additional evaluation changes decoding length and has no matched pretrained baseline here. One training seed; losses include different amounts of padding.\n"
    (args.comparison / "RESULTS.md").write_text(report)
    print(report, flush=True)


if __name__ == "__main__":
    main()

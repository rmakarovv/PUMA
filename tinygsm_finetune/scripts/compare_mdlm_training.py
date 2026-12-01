"""Compare completed matched pilots: python scripts/compare_mdlm_training.py COMPARISON_DIR."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from mdlm_support import atomic_json, sha256, validate_training_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.comparison / "manifest.json").read_text())
    records = []
    reference_cfg = None
    reference_data = None
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for mode, path in manifest["runs"].items():
        run = Path(path)
        cfg = json.loads((run / "config.json").read_text())
        validate_training_config(cfg, reference_cfg or cfg)
        reference_cfg = reference_cfg or cfg
        data_hash = sha256(run / "data_manifest.json")
        if reference_data is not None and data_hash != reference_data:
            raise RuntimeError("Training datasets differ")
        reference_data = data_hash
        curve = json.loads((run / "validation_curve.json").read_text())
        test = json.loads((run / "gsm8k_final/metrics.json").read_text())
        runtime = json.loads((run / "runtime.json").read_text())
        train = json.loads((run / "training_result.json").read_text())
        if not test["complete"] or test["examples"] != 1319 or train["steps"] != 2000:
            raise RuntimeError("Training/evaluation incomplete")
        if [r["step"] for r in curve] != [0, 500, 1000, 1500, 2000]:
            raise RuntimeError("Incomplete held-out curve")
        if any(not r["complete"] or r["examples"] != 256 for r in curve):
            raise RuntimeError("Incomplete held-out evaluation")
        label = "LoRA r=32" if mode == "lora" else "Full fine-tuning"
        axes[0].plot([r["step"] for r in curve], [r["accuracy"] for r in curve], marker="o", label=label)
        axes[1].plot([r["elapsed_seconds_since_start"] / 3600 for r in curve],
                     [r["accuracy"] for r in curve], marker="o", label=label)
        records.append(dict(mode=mode, label=label, learning_rate=cfg["learning_rate"],
                            trainable_parameters=runtime["trainable_parameters"],
                            validation_correct=curve[-1]["correct"], gsm8k_correct=test["correct"],
                            gsm8k_accuracy=test["accuracy"],
                            numeric_program_rate=test["numeric_program_rate"],
                            peak_gpu_allocated_gib=train["peak_gpu_allocated_gib"],
                            training_seconds=train["metrics"]["train_runtime"],
                            evaluation_seconds=test["elapsed_seconds"]))
    axes[0].set(title="Held-out TinyGSM", xlabel="Optimizer steps", ylabel="Correct answers")
    axes[1].set(title="Held-out TinyGSM versus elapsed time", xlabel="Hours (includes periodic evaluation)")
    axes[2].bar([r["label"] for r in records], [r["gsm8k_accuracy"] for r in records], color=["#6381ed", "#179b76"])
    for i, row in enumerate(records):
        axes[2].text(i, row["gsm8k_accuracy"] + .005,
                     f"{row['gsm8k_correct']}/1319\n{row['gsm8k_accuracy']:.2%}", ha="center")
    axes[2].set(title="Final GSM8K", ylim=(0, min(1, max(r["gsm8k_accuracy"] for r in records) + .12)))
    for ax in axes:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.25)
    axes[0].legend()
    fig.suptitle("Ordinary MDLM fine-tuning · LoRA LR=1e-4 vs full LR=2e-5 · seed 2026")
    fig.tight_layout()
    fig.savefig(args.comparison / "comparison.png", dpi=180)
    fig.savefig(args.comparison / "comparison.pdf")
    atomic_json(args.comparison / "comparison.json", dict(complete=True, records=records,
        note="Two practical recipes, different learning rates and trainable parameterizations. One seed, equal data/batch/steps, not equal compute or a pure rank ablation."))
    with open(args.comparison / "comparison.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    text = "# LoRA versus full MDLM fine-tuning\n\n"
    for row in records:
        text += f"- {row['label']}, LR {row['learning_rate']:g}: GSM8K {row['gsm8k_correct']}/1319 ({row['gsm8k_accuracy']:.2%}); held-out TinyGSM {row['validation_correct']}/256.\n"
    text += "\nSame initial checkpoint, fixed data, seed, batch and 2,000 steps; full/256 one-token decoding. Learning rates differ. One seed per recipe; this is not evidence of a universal LoRA/full ranking.\n"
    (args.comparison / "RESULTS.md").write_text(text)
    print(text, flush=True)


if __name__ == "__main__":
    main()

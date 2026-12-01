"""Write the pilot's final report and plot: python scripts/report_mdlm.py RUN_DIR."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from mdlm_support import ROOT, atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    cfg = json.loads((args.run / "config.json").read_text())
    method = "Full fine-tuning" if cfg.get("training_mode", "lora") == "full" else f"LoRA rank {cfg['lora_rank']}"
    curve = json.loads((args.run / "validation_curve.json").read_text())
    test = json.loads((args.run / "gsm8k_final/metrics.json").read_text())
    baseline = json.loads((ROOT / "runs/qwen_coder_baseline_248641/metrics.json").read_text())
    if not test["complete"] or test["examples"] != 1319 or curve[-1]["step"] != cfg["max_steps"]:
        raise RuntimeError("Missing completed training or test evaluation")
    for row in curve:
        if not row["complete"] or row["examples"] != cfg["validation_examples"]:
            raise RuntimeError("Incomplete validation curve")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    steps = [r["step"] for r in curve]
    axes[0].plot(steps, [r["accuracy"] for r in curve], marker="o", label="Correct answer")
    axes[0].plot(steps, [r["numeric_program_rate"] for r in curve], marker="o", label="Returns a number")
    axes[0].set(title="Held-out TinyGSM (256 examples)", xlabel="Optimizer steps", ylim=(0, 1))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend()
    axes[1].plot(steps, [r["masked_diffusion_loss"] for r in curve], marker="o")
    axes[1].set(title="Held-out masked diffusion loss", xlabel="Optimizer steps", ylabel="Time-weighted token loss")
    rates = [baseline["accuracy"], test["accuracy"]]
    axes[2].bar(["Before SFT", "After SFT"], rates, color=["#8092a8", "#159b76"])
    for i, (rate, metrics) in enumerate(zip(rates, [baseline, test])):
        axes[2].text(i, rate + .01, f"{metrics['correct']}/1319\n{rate:.2%}", ha="center")
    axes[2].set(title="GSM8K test · full sequence, 256 tokens", ylim=(0, min(1, max(rates) + .15)))
    axes[2].yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes:
        ax.grid(axis="y", alpha=.25)
    fig.suptitle(f"Qwen2.5-Coder MDLM · ordinary MDLM SFT · {method} · seed {cfg['seed']}")
    fig.tight_layout()
    fig.savefig(args.run / "results.png", dpi=180)
    fig.savefig(args.run / "results.pdf")
    result = dict(complete=True, gsm8k_before=baseline["accuracy"], gsm8k_after=test["accuracy"],
                  gsm8k_correct_before=baseline["correct"], gsm8k_correct_after=test["correct"],
                  validation_before=curve[0]["accuracy"], validation_after=curve[-1]["accuracy"],
                  config=cfg)
    atomic_json(args.run / "results.json", result)
    text = (f"# Ordinary MDLM TinyGSM fine-tuning pilot\n\n"
            f"GSM8K: {baseline['correct']}/1319 ({baseline['accuracy']:.2%}) before → "
            f"{test['correct']}/1319 ({test['accuracy']:.2%}) after.\n\n"
            f"Held-out TinyGSM: {curve[0]['correct']}/256 → {curve[-1]['correct']}/256. "
            f"These references are outputs of the supplied TinyGSM Python solutions.\n\n"
            f"50,000 filtered training examples, 2,000 optimizer steps, global batch 32, "
            f"{method}, LR {cfg['learning_rate']:g}, seed {cfg['seed']}. Full-sequence one-token confidence decoding, "
            f"256 response positions; unchanged scorer and GSM8K questions. "
            f"The final fixed-step checkpoint was evaluated; GSM8K was not used for checkpoint selection.\n\n"
            f"One training seed. The experiment measures ordinary MDLM fine-tuning, "
            f"not a comparison of PUMA/GT-margin or collapse.\n")
    (args.run / "RESULTS.md").write_text(text)
    atomic_json(args.run / "status.json", dict(phase="complete", complete=True, step=cfg["max_steps"],
                                              gsm8k_accuracy=test["accuracy"]))
    print(text, flush=True)


if __name__ == "__main__":
    main()

"""Small reports and plots from completed validation points, with no GPU use."""
import argparse
import json
from pathlib import Path


def read(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def write_report(out):
    out = Path(out)
    config = read(out / "config.json", {})
    curve = read(out / "gsm8k_full_curve.json", [])
    loss = read(out / "tinygsm_validation_curve.json", [])
    lines = [f"# {config.get('algorithm', 'Training').upper()} — matched 512-token fine-tuning", "",
             f"Seed {config.get('seed')}; effective batch {config.get('effective_batch_size')}; "
             f"{config.get('train_examples', 0):,} available training examples.", "",
             "| Step | GSM8K correct / 1,319 | Accuracy |", "| ---: | ---: | ---: |"]
    for point in curve:
        lines.append(f"| {point['step']:,} | {point['correct']}/{point['examples']} | {point['accuracy']:.2%} |")
    lines += ["", "GSM8K: greedy top-2 decoding, 512 total positions, native Qwen chat prompt and Python numeric-answer scoring. "
              "Test scores are monitored; checkpoints are not selected using test accuracy.", "",
              "TinyGSM validation uses the fixed 256-example holdout, fixed random masks, and separate content/padding NLL. "
              "All training checkpoints include optimizer, scheduler, rank RNGs and rank stream/buffer state.", ""]
    (out / "REPORT.md").write_text("\n".join(lines))
    if not curve:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot([r["step"] for r in curve], [100*r["accuracy"] for r in curve], marker="o")
    axes[0].set(ylabel="GSM8K answer accuracy (%)", xlabel="Optimizer steps")
    if loss:
        axes[1].plot([r["step"] for r in loss], [r["content_masked_nll"] for r in loss], marker="o", label="Content")
        axes[1].plot([r["step"] for r in loss], [r["padding_masked_nll"] for r in loss], marker="o", label="Terminal padding")
        axes[1].legend()
    axes[1].set(ylabel="Held-out masked-token NLL", xlabel="Optimizer steps")
    for ax in axes:
        ax.grid(alpha=.3)
    fig.suptitle(f"{config['algorithm'].upper()} · one seed · 512 total tokens · two-token decoding")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"validation_curve.{suffix}", dpi=160)
    plt.close(fig)


def compare(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root = Path(root)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    summary = {}
    for algorithm in ("mdlm", "puma"):
        out = root / algorithm
        curves = read(out / "gsm8k_full_curve.json", [])
        losses = read(out / "tinygsm_validation_curve.json", [])
        summary[algorithm] = dict(status=read(out / "status.json", {}),
                                  config=read(out / "config.json", {}), gsm8k=curves, validation=losses)
        if curves:
            write_report(out)
            axes[0].plot([p["step"] for p in curves], [100*p["accuracy"] for p in curves], marker="o", label=algorithm.upper())
        if losses:
            axes[1].plot([p["step"] for p in losses], [p["content_masked_nll"] for p in losses], marker="o", label=algorithm.upper())
    axes[0].set(xlabel="Optimizer steps", ylabel="GSM8K answer accuracy (%)")
    axes[1].set(xlabel="Optimizer steps", ylabel="TinyGSM held-out content NLL")
    for ax in axes:
        ax.grid(alpha=.3)
        if ax.lines:
            ax.legend()
    fig.suptitle("MDLM vs PUMA · seed 2026 · 512 total tokens · greedy two-token decoding")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(root / f"comparison.{suffix}", dpi=180)
    plt.close(fig)
    (root / "comparison.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    compare(parser.parse_args().root)

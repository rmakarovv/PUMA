"""Three-seed summary of runs/mdlm_puma_e_20261115: result tables, paired tests and figures.

Reads only finished run folders (seeds 2026 and 2027 trained on our main cluster account, seed 2028 on a second account,
whose result files were copied here without checkpoint-final). Writes report_3seeds/summary.json and the
figures. Run on any node: python3 experiments/mdlm_puma_e/three_seed_report.py runs/mdlm_puma_e_20261115
"""
import json
import math
import re
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats as scipy_stats  # noqa: E402

ROOT = Path(sys.argv[1])
OUT = ROOT / "report_3seeds"
OUT.mkdir(exist_ok=True)
ARMS = ["puma", "mdlm", "e_s8", "e_s4"]
LABEL = {"puma": "PUMA", "mdlm": "MDLM", "e_s8": "E s8", "e_s4": "E s4"}
COLOR = {"puma": "#2a78d6", "mdlm": "#eb6834", "e_s8": "#1baf7a", "e_s4": "#eda100"}
MARKER = {"puma": "o", "mdlm": "s", "e_s8": "^", "e_s4": "D"}
SEEDS = [2026, 2027, 2028]
STEPS = list(range(0, 18001, 2000))
N = 1319


def folder(arm, seed):
    return ROOT / (arm if seed == 2026 else f"{arm}_seed{seed}")


def jsonl(path):
    with open(path) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def gsm8k(arm, seed, step):
    return json.load(open(folder(arm, seed) / f"gsm8k/step_{step:06d}/metrics.json"))


def correct_by_question(arm, seed, step=18000):
    rows = jsonl(folder(arm, seed) / f"gsm8k/step_{step:06d}/predictions.jsonl")
    assert len(rows) == N, (arm, seed, len(rows))
    return {row["row_id"]: bool(row["correct"]) for row in rows}


def mcnemar(a, b):
    """Exact two-sided McNemar test: questions only a solved, only b solved, p."""
    only_a = sum(a[k] and not b[k] for k in a)
    only_b = sum(b[k] and not a[k] for k in a)
    n = only_a + only_b
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1))
    log10_p = math.log10(2 * tail) - n * math.log10(2) if n else 0.0
    return {"only_first": only_a, "only_second": only_b, "p": min(1.0, 10 ** log10_p), "log10_p": min(0.0, log10_p)}


def wilson(k, n, z=1.959964):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [centre - half, centre + half]


RETURN_LINE = re.compile(r"^\s*return\b", re.M)


def code_after_docstring(completion):
    """The program text after the question docstring, so a question mentioning 'return' does not count."""
    match = re.search(r"(\"\"\"|''')(.*?)(\1)", completion, re.S)
    return completion[match.end():] if match else completion


def first_stop_is_endoftext(text):
    end_of_turn, end_of_text = text.find("<|im_end|>"), text.find("<|endoftext|>")
    return end_of_text != -1 and (end_of_turn == -1 or end_of_text < end_of_turn)


def status_group(counts):
    other = sum(v for k, v in counts.items() if k not in ("correct", "wrong_number", "non_numeric", "NameError"))
    return {"correct": counts.get("correct", 0), "wrong_number": counts.get("wrong_number", 0),
            "non_numeric": counts.get("non_numeric", 0), "NameError": counts.get("NameError", 0), "other_error": other}


runs = {}
for arm in ARMS:
    for seed in SEEDS:
        path = folder(arm, seed)
        status = json.load(open(path / "status.json"))
        result = json.load(open(path / "training_result.json"))
        assert status["phase"] == "complete" and status["step"] == 18000, (arm, seed)
        final = gsm8k(arm, seed, 18000)
        curve = {step: gsm8k(arm, seed, step)["correct"] for step in STEPS}
        holdout = {row["step"]: row for row in json.load(open(path / "tinygsm_validation_curve.json"))}
        compute = [row["compute_seconds"] for row in jsonl(path / "throughput.jsonl") if "compute_seconds" in row]
        best_step = max(STEPS[1:], key=lambda s: (curve[s], -s))
        predictions = jsonl(path / "gsm8k/step_018000/predictions.jsonl")
        generations = jsonl(path / "gsm8k/step_018000/generations.jsonl")
        bodies = [code_after_docstring(row["completion"]).strip() for row in predictions]
        steps_logged = [row for row in jsonl(path / "throughput.jsonl") if row.get("content_masked_tokens") is not None]
        runs[f"{arm}/{seed}"] = {
            "arm": arm, "seed": seed, "folder": str(path),
            "trained_on": "second account (partition long)" if seed == 2028 else "main account (cscc-gpu-p)",
            "final_correct": final["correct"], "final_accuracy": final["correct"] / N,
            "wilson_95": wilson(final["correct"], N),
            "curve": curve, "best_step": best_step, "best_correct": curve[best_step],
            "numeric_program_rate": final["numeric_program_rate"], "syntax_valid_rate": final["syntax_valid_rate"],
            "mean_completion_tokens": final["mean_completion_tokens"], "no_stop_token_rate": final["no_stop_token_rate"],
            "status": status_group(final["status_counts"]), "status_counts": final["status_counts"],
            "no_return_rate": sum(not RETURN_LINE.search(body) for body in bodies) / N,
            "empty_body": sum(body == "" for body in bodies),
            "mean_code_chars": statistics.mean(len(body) for body in bodies),
            "first_stop_endoftext": sum(first_stop_is_endoftext(row["raw_completion"]) for row in generations),
            "content_masked_per_state": statistics.mean(r["content_masked_tokens"] / r["state_presentations"]
                                                        for r in steps_logged),
            "padding_masked_per_state": statistics.mean(r["padding_masked_tokens"] / r["state_presentations"]
                                                        for r in steps_logged),
            "holdout_final": {k: holdout[18000][k] for k in ("mean_masked_nll", "content_masked_nll", "padding_masked_nll")},
            # train_loss and train_runtime are left out: a resumed run reports only its last segment, and the
            # training losses of the arms are not on one scale.
            "fresh_rows_loaded": sum(r["fresh_rows_loaded"] for r in result["per_rank"]),
            "unique_rows_loaded": sum(r["unique_rows_loaded"] for r in result["per_rank"]),
            "stop_reason": result.get("stop_reason"), "resumes": len(result.get("resumes") or []),
            "median_seconds_per_update": statistics.median(compute[5:]),
        }

answers = {(arm, seed): correct_by_question(arm, seed) for arm in ARMS for seed in SEEDS}
arms = {}
for arm in ARMS:
    finals = [runs[f"{arm}/{s}"]["final_correct"] for s in SEEDS]
    solved = [sum(answers[(arm, s)][q] for s in SEEDS) for q in answers[(arm, 2026)]]
    arms[arm] = {
        "finals": finals, "mean": statistics.mean(finals), "sd": statistics.stdev(finals),
        "mean_accuracy": statistics.mean(finals) / N,
        "solved_by_all_seeds": solved.count(3), "solved_by_any_seed": sum(1 for x in solved if x),
        "seed_pairs": {f"{a}-{b}": mcnemar(answers[(arm, a)], answers[(arm, b)])
                       for a, b in [(2026, 2027), (2026, 2028), (2027, 2028)]},
        "status_mean": {k: statistics.mean(runs[f"{arm}/{s}"]["status"][k] for s in SEEDS)
                        for k in runs[f"{arm}/2026"]["status"]},
        "mean_completion_tokens": statistics.mean(runs[f"{arm}/{s}"]["mean_completion_tokens"] for s in SEEDS),
        "no_return_rate": statistics.mean(runs[f"{arm}/{s}"]["no_return_rate"] for s in SEEDS),
        "holdout_mean_nll": statistics.mean(runs[f"{arm}/{s}"]["holdout_final"]["mean_masked_nll"] for s in SEEDS),
        "holdout_content_nll": statistics.mean(runs[f"{arm}/{s}"]["holdout_final"]["content_masked_nll"] for s in SEEDS),
    }
pairs = {}
for i, a in enumerate(ARMS):
    for b in ARMS[i + 1:]:
        pairs[f"{a} vs {b}"] = {str(s): mcnemar(answers[(a, s)], answers[(b, s)]) for s in SEEDS}
# Method-level comparison over the n = 3 training runs per arm (the McNemar tests above compare checkpoints).
seed_level = {}
for a, b in [("puma", "mdlm"), ("mdlm", "e_s8"), ("e_s8", "e_s4")]:
    test = scipy_stats.ttest_ind(arms[a]["finals"], arms[b]["finals"], equal_var=False)
    seed_level[f"{a} vs {b}"] = {"difference": arms[a]["mean"] - arms[b]["mean"], "welch_t": float(test.statistic),
                                 "p": float(test.pvalue), "min_a_minus_max_b": min(arms[a]["finals"]) - max(arms[b]["finals"])}
# Same seed, same config, same protocol, run in September: a pure rerun of the seed-2026 PUMA and MDLM runs.
september = ROOT.parent / "mdlm_puma_pair_20260918"
replicates = {}
for arm in ("puma", "mdlm"):
    if (september / arm / "gsm8k/step_018000/predictions.jsonl").exists():
        old = {json.loads(l)["row_id"]: bool(json.loads(l)["correct"])
               for l in open(september / arm / "gsm8k/step_018000/predictions.jsonl")}
        replicates[arm] = {"september": sum(old.values()), "november": runs[f"{arm}/2026"]["final_correct"],
                           "november_vs_september": mcnemar(answers[(arm, 2026)], old)}
answer_tokens = 2 * statistics.mean(runs[f"mdlm/{s}"]["content_masked_per_state"] for s in SEEDS)
for arm in ARMS:
    arms[arm]["content_masked_per_state"] = statistics.mean(runs[f"{arm}/{s}"]["content_masked_per_state"] for s in SEEDS)
    arms[arm]["content_masked_share"] = arms[arm]["content_masked_per_state"] / answer_tokens
    arms[arm]["empty_body"] = [runs[f"{arm}/{s}"]["empty_body"] for s in SEEDS]
    arms[arm]["no_return_by_seed"] = [runs[f"{arm}/{s}"]["no_return_rate"] for s in SEEDS]
    arms[arm]["mean_code_chars"] = statistics.mean(runs[f"{arm}/{s}"]["mean_code_chars"] for s in SEEDS)
    arms[arm]["first_stop_endoftext"] = [runs[f"{arm}/{s}"]["first_stop_endoftext"] for s in SEEDS]

json.dump({"runs": runs, "arms": arms, "arm_pairs": pairs, "seed_level": seed_level, "replicates": replicates,
           "answer_tokens_per_state_estimate": answer_tokens,
           "answer_tokens_note": "MDLM masks a uniform share of the answer region, so on average half the answer tokens; "
                                 "twice MDLM's masked answer tokens per state estimates the answer length."},
          open(OUT / "summary.json", "w"), indent=1)

# Long-format result table: GSM8K correct answers (of 1,319) for every run and evaluation step.
with open(OUT / "gsm8k_curves.csv", "w") as stream:
    stream.write("arm,seed,step,gsm8k_correct,gsm8k_total\n")
    for arm in ARMS:
        for seed in SEEDS:
            for step in STEPS:
                stream.write(f"{arm},{seed},{step},{runs[f'{arm}/{seed}']['curve'][step]},{N}\n")

# Figures. Light surface, thin lines, direct labels, recessive grid.
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a8984", "axes.labelcolor": "#52514e", "xtick.color": "#52514e",
                     "ytick.color": "#52514e", "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})

fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
for arm in ARMS:
    per_seed = [[runs[f"{arm}/{s}"]["curve"][st] for st in STEPS] for s in SEEDS]
    mean = [statistics.mean(v) for v in zip(*per_seed)]
    ax.fill_between(STEPS, [min(v) for v in zip(*per_seed)], [max(v) for v in zip(*per_seed)],
                    color=COLOR[arm], alpha=0.15, linewidth=0)
    ax.plot(STEPS, mean, color=COLOR[arm], linewidth=2, marker=MARKER[arm], markersize=4.5)
    ax.annotate(f"{LABEL[arm]}  {mean[-1]:.0f}", (STEPS[-1], mean[-1]), xytext=(8, 0), textcoords="offset points",
                va="center", color="#0b0b0b", fontsize=9.5)
ax.set_xlim(0, 18000)
ax.set_ylim(0, 450)
ax.set_xticks(STEPS)
ax.set_xticklabels([f"{s // 1000}k" for s in STEPS])
ax.set_xlabel("Training step")
ax.set_ylabel("GSM8K correct (of 1,319)")
ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
ax.set_title("GSM8K during training: mean of 3 seeds, band = min to max", loc="left", fontsize=10.5, color="#0b0b0b")
fig.tight_layout()
fig.savefig(OUT / "fig1_gsm8k_curves.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=160)
for row, arm in enumerate(reversed(ARMS)):
    finals = arms[arm]["finals"]
    ax.plot([min(finals), max(finals)], [row, row], color=COLOR[arm], linewidth=2, alpha=0.5)
    ax.scatter(finals, [row] * 3, s=46, color=COLOR[arm], marker=MARKER[arm], edgecolors="#fcfcfb", linewidths=1.5,
               zorder=3)
    ax.text(max(finals) + 8, row, f"{arms[arm]['mean']:.1f} ± {arms[arm]['sd']:.1f}", va="center", fontsize=9.5,
            color="#0b0b0b")
ax.set_yticks(range(len(ARMS)))
ax.set_yticklabels([LABEL[a] for a in reversed(ARMS)])
ax.set_xlim(0, 480)
ax.set_xlabel("GSM8K correct at step 18,000 (of 1,319), one dot per seed")
ax.grid(axis="x", color="#e4e3df", linewidth=0.8)
ax.set_title("Final accuracy by seed (label: mean ± SD)", loc="left", fontsize=10.5, color="#0b0b0b")
fig.tight_layout()
fig.savefig(OUT / "fig2_final_by_seed.png")
plt.close(fig)

groups = ["correct", "wrong_number", "non_numeric", "NameError", "other_error"]
group_label = {"correct": "correct", "wrong_number": "wrong number", "non_numeric": "no numeric answer",
               "NameError": "NameError", "other_error": "other error"}
group_color = {"correct": "#2a78d6", "wrong_number": "#e87ba4", "non_numeric": "#6250d6", "NameError": "#e34948",
               "other_error": "#a3a29c"}
fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=160)
for row, arm in enumerate(reversed(ARMS)):
    left = 0
    for g in groups:
        width = arms[arm]["status_mean"][g]
        ax.barh(row, width - 2, left=left + 1, height=0.62, color=group_color[g])
        if width >= 70:
            ax.text(left + width / 2, row, f"{width:.0f}", ha="center", va="center", fontsize=8.5, color="#ffffff")
        left += width
ax.set_yticks(range(len(ARMS)))
ax.set_yticklabels([LABEL[a] for a in reversed(ARMS)])
ax.set_xlim(0, N)
ax.set_xlabel("GSM8K questions at step 18,000 (mean of 3 seeds)")
handles = [plt.Rectangle((0, 0), 1, 1, color=group_color[g]) for g in groups]
ax.legend(handles, [group_label[g] for g in groups], ncol=5, loc="lower left", bbox_to_anchor=(0, 1.0),
          frameon=False, fontsize=8.5, handlelength=1.0, columnspacing=1.0)
fig.tight_layout()
fig.savefig(OUT / "fig3_outcome_mix.png")
plt.close(fig)
print(json.dumps({a: {k: arms[a][k] for k in ("finals", "mean", "sd")} for a in ARMS}))

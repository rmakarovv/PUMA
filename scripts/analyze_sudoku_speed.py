"""Updates to accuracy targets and the recovery ratio for the fp32-evaluated Sudoku runs.

Reads metrics.jsonl of every run in the given experiment directories (<exp>/<COND>/seed<S>/) and, optionally,
Timur's B/D retrains from a git ref (results/sudoku/raw/<exp>/seed<S>/, no condition folder). A target counts as
reached at the first of two consecutive evaluations at or above it (top_k_unmasking_1 by default).
Writes per-run and per-condition CSVs and prints the per-condition table and the recovery ratio
(T_A - T_D) / (T_A - T_E), from mean times over the seeds every condition has.
Usage: python scripts/analyze_sudoku_speed.py runs/sudoku_fp32eval_20261101 runs/sudoku_states_20261101 \
           --bd-ref origin/sudoku-b-d --out runs/analysis_fp32_speed
"""
import argparse
import csv
import glob
import json
import os
import statistics
import subprocess

TARGETS = (50, 75, 90)


def crossing(evals, decoder, target):
    for a, b in zip(evals, evals[1:]):
        if 100 * a["val_acc"][decoder] >= target and 100 * b["val_acc"][decoder] >= target:
            return a["step"]
    return None


def summarize(cond, seed, source, lines, decoder):
    evals = [r for r in (json.loads(l) for l in lines if l.strip()) if "val_loss" in r]
    if not evals:
        return None
    last = evals[-1]
    row = dict(condition=cond, seed=seed, source=source, final_step=last["step"],
               final_acc=100 * last["val_acc"][decoder], final_val_loss=last["val_loss"])
    for t in TARGETS:
        row[f"updates_to_{t}"] = crossing(evals, decoder, t)
    return row


def git_runs(ref, exps):
    """Yield (cond, seed, source, lines) for <exp>/seed<S>/metrics.jsonl stored under results/sudoku/raw in a git ref."""
    for exp in exps:
        cond = exp.split("_")[1]  # sudoku_B_20261022 -> B
        prefix = f"results/sudoku/raw/{exp}/"
        names = subprocess.run(["git", "ls-tree", "-r", "--name-only", ref, prefix], capture_output=True, text=True,
                               check=True).stdout.split()
        for name in names:
            if name.endswith("/metrics.jsonl"):
                seed = int(name.split("/")[-2][len("seed"):])
                text = subprocess.run(["git", "show", f"{ref}:{name}"], capture_output=True, text=True, check=True).stdout
                yield cond, seed, f"{ref}:{prefix}", text.splitlines()


def mean_std(xs, fmt="{:.1f}"):
    if not xs:
        return ""
    return fmt.format(statistics.mean(xs)) + (" ± " + fmt.format(statistics.stdev(xs)) if len(xs) > 1 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dirs", nargs="*")
    ap.add_argument("--bd-ref", default=None, help="git ref with Timur's fp32-eval B/D retrains")
    ap.add_argument("--bd-exps", nargs="*", default=["sudoku_B_20261022", "sudoku_D_20261022"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[1000, 2000, 3000, 4000, 5000])
    ap.add_argument("--decoder", default="top_k_unmasking_1")
    ap.add_argument("--out", default="runs/analysis_fp32_speed")
    args = ap.parse_args()

    rows = []
    for exp_dir in args.exp_dirs:
        for run_dir in sorted(glob.glob(os.path.join(exp_dir, "*", "seed*"))):
            path = os.path.join(run_dir, "metrics.jsonl")
            if not os.path.exists(os.path.join(run_dir, "DONE")) or not os.path.exists(path):
                continue
            cond, seed = os.path.basename(os.path.dirname(run_dir)), int(os.path.basename(run_dir)[len("seed"):])
            row = summarize(cond, seed, exp_dir, open(path).read().splitlines(), args.decoder)
            if row:
                rows.append(row)
    if args.bd_ref:
        for cond, seed, source, lines in git_runs(args.bd_ref, args.bd_exps):
            row = summarize(cond, seed, source, lines, args.decoder)
            if row:
                rows.append(row)
    rows = [r for r in rows if r["seed"] in args.seeds]
    rows.sort(key=lambda r: (r["condition"], r["seed"]))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "per_run.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    conds = sorted({r["condition"] for r in rows}, key=lambda c: (c.split("_")[0], len(c), c))
    summary = []
    print(f"{'condition':12s} {'n':>2s}  {'final acc %':>12s}  " + "  ".join(f"{'to ' + str(t) + '%':>16s}" for t in TARGETS))
    for c in conds:
        rs = [r for r in rows if r["condition"] == c]
        cells = {"condition": c, "n": len(rs), "final_acc": mean_std([r["final_acc"] for r in rs]),
                 "final_val_loss": mean_std([r["final_val_loss"] for r in rs], "{:.4f}")}
        for t in TARGETS:
            hits = [r[f"updates_to_{t}"] for r in rs if r[f"updates_to_{t}"] is not None]
            cells[f"updates_to_{t}"] = (mean_std([h / 1000 for h in hits], "{:.1f}") + "k") if len(hits) == len(rs) \
                else f"{len(hits)}/{len(rs)} seeds"
        summary.append(cells)
        print(f"{c:12s} {len(rs):2d}  {cells['final_acc']:>12s}  " + "  ".join(f"{cells[f'updates_to_{t}']:>16s}" for t in TARGETS))
    with open(os.path.join(args.out, "per_condition.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    # recovery ratio from mean times over seeds that all three conditions have and that reached the target
    by = {(r["condition"], r["seed"]): r for r in rows}
    if all(any(r["condition"] == c for r in rows) for c in "ADE"):
        print("\nrecovery ratio (T_A - T_D) / (T_A - T_E), mean updates over paired seeds that reached the target:")
        for t in TARGETS:
            key = f"updates_to_{t}"
            seeds = [s for s in args.seeds if all((c, s) in by and by[(c, s)][key] is not None for c in "ADE")]
            if not seeds:
                print(f"  {t}%: no seed where A, D and E all reached it")
                continue
            T = {c: statistics.mean(by[(c, s)][key] for s in seeds) for c in "ADE"}
            ratio = (T["A"] - T["D"]) / (T["A"] - T["E"]) if T["A"] != T["E"] else float("nan")
            print(f"  {t}%: T_A={T['A'] / 1000:.1f}k T_D={T['D'] / 1000:.1f}k T_E={T['E'] / 1000:.1f}k -> {ratio:+.2f} "
                  f"(seeds {', '.join(map(str, seeds))})")


if __name__ == "__main__":
    main()

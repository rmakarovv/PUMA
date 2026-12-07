"""Updates to reach 50/75/90% exact-grid accuracy (top_k_unmasking_1, as logged in metrics.jsonl).
Rule (proposal / mid-point report): first eval whose accuracy >= target AND the next eval is also >= target;
report the first of the two. Seeds that never satisfy it are 'not reached'. Mean +- sd only when all seeds reach.
usage: python speed_to_target.py [COND=run_dir ...]   (only finished seeds, i.e. with DONE, are used)"""
import json, os, sys, statistics as st
R = "/home/timur.aisin/intro_to_ml/runs"
DEFAULT = ["B=sudoku_B_20261022", "D=sudoku_D_20261022", "B5=sudoku_B5_20261022", "D5=sudoku_D5_20261022",
           "E5=sudoku_E5_20261201", "F5=sudoku_F5_20261201", "A=sudoku_A_20261202", "C=sudoku_C_20261202"]
TARGETS = (50, 75, 90)

def curve(path):
    pts = [json.loads(l) for l in open(path) if '"val_acc"' in l]
    return [(p["step"], 100 * p["val_acc"]["top_k_unmasking_1"]) for p in pts]

def reach(c, t):
    for (s, a), (_, b) in zip(c, c[1:]):
        if a >= t and b >= t:
            return s
    return None

rows = []
for arg in sys.argv[1:] or DEFAULT:
    cond, d = arg.split("=")
    d = os.path.join(R, d)
    if not os.path.isdir(d):
        continue
    seeds = sorted((int(x[4:]) for x in os.listdir(d) if x.startswith("seed") and os.path.exists(f"{d}/{x}/DONE")))
    if not seeds:
        continue
    res = {s: curve(f"{d}/seed{s}/metrics.jsonl") for s in seeds}
    cells = []
    for t in TARGETS:
        r = [reach(res[s], t) for s in seeds]
        ok = [x for x in r if x is not None]
        if len(ok) == len(r):
            cells.append(f"{st.mean(ok)/1000:.1f}k ± {st.stdev(ok)/1000:.1f}k" if len(ok) > 1 else f"{ok[0]/1000:.1f}k")
        else:
            cells.append(f"{len(ok)}/{len(r)} (" + ",".join("-" if x is None else f"{x//1000}k" for x in r) + ")")
    fin = [res[s][-1][1] for s in seeds]
    rows.append((cond, len(seeds), f"{st.mean(fin):.1f} ± {st.stdev(fin):.1f}" if len(fin) > 1 else f"{fin[0]:.1f}", *cells))
    for s in seeds:
        print(f"  {cond} seed{s}: " + "  ".join(f"{t}%:{reach(res[s], t)}" for t in TARGETS) + f"  final {res[s][-1][1]:.1f}", file=sys.stderr)

print(f"{'cond':5} {'n':>3}  {'final %':>12}  " + "  ".join(f"{str(t)+'%':>28}" for t in TARGETS))
for r in rows:
    print(f"{r[0]:5} {r[1]:>3}  {r[2]:>12}  " + "  ".join(f"{c:>28}" for c in r[3:]))

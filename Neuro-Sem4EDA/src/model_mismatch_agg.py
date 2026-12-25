import json, glob, numpy as np
from scipy.stats import ttest_rel
def load(tag):
    f = sorted(glob.glob(f"out/mm_{tag}*.json"))[-1]; return json.load(open(f))["runs"]
base = load("m000")
def summ(tag):
    R = load(tag); o = {}
    for k in ("raw", "ns"):
        o[k] = float(np.mean([r[k]["F1"] for r in R]))
    o["dF1"] = o["ns"] - o["raw"]; o["p_dF1"] = float(ttest_rel([r["ns"]["F1"] for r in R], [r["raw"]["F1"] for r in R]).pvalue)
    o["fp_red"] = float(np.mean([r["fp_red_sameTau"] for r in R]))
    tot = {c: np.sum([r["per_class"][c] for r in R], 0) for c in R[0]["per_class"]}
    det = sum(v[1] for v in tot.values()); ok = sum(v[2] for v in tot.values()); n = sum(v[0] for v in tot.values())
    o["rc"] = ok / det; o["e2e"] = ok / n; o["rc_seeds"] = [r["rc_acc"] for r in R]
    o["per_class"] = {c: (int(v[2]), int(v[1])) for c, v in tot.items()}
    b = {r["seed"]: r["rc_acc"] for r in base}   # pair with the unperturbed run on the same seeds
    o["p_rc_vs_base"] = float(ttest_rel(o["rc_seeds"], [b[r["seed"]] for r in R]).pvalue) if tag != "m000" else None
    return o
import sys
for t in sys.argv[1:]:
    try:
        o = summ(t); print(t, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items() if k != "rc_seeds"})
    except Exception as e: print(t, "n/a", e)

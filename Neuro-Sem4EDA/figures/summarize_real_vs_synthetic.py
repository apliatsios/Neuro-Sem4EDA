"""Summary of the hybrid (real Vivado report) evaluation, seeds 1-5, side by side with the synthetic study."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG_DIR = lambda c: os.path.join(ROOT, "configs", c)
FIG_OUT = os.path.join(ROOT, "figures", "out"); os.makedirs(FIG_OUT, exist_ok=True)
import json, sys, collections
import numpy as np
from scipy.stats import ttest_rel
SEEDS = [1, 2, 3, 4, 5]
CL = ["THERMAL_DSP", "DROOP_TIMING", "OVERLOAD_LUT", "NON_DESIGN"]


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load(d): return [json.load(open(f"{d}/out/seed{s}.json")) for s in SEEDS]


out = {}
for name, d in (("synthetic", CFG_DIR("e1_synthetic")), ("hybrid", CFG_DIR("e2_real_reports"))):
    R = load(d); o = {}
    for k in ("lstm_raw", "lstm_ns", "lstm_ns_sameTau"):
        for m in ("P", "R", "F1", "EDLT_mean", "FP", "TP"):
            v = [r[k][m] for r in R]; o[f"{k}.{m}"] = (float(np.mean(v)), float(np.std(v)))
    o["p_F1"] = float(ttest_rel([r["lstm_ns"]["F1"] for r in R], [r["lstm_raw"]["F1"] for r in R]).pvalue)
    o["p_EDLT"] = float(ttest_rel([r["lstm_ns"]["EDLT_mean"] for r in R], [r["lstm_raw"]["EDLT_mean"] for r in R]).pvalue)
    fp_raw = sum(r["lstm_raw"]["FP"] for r in R); fp_st = sum(r["lstm_ns_sameTau"]["FP"] for r in R)
    o["fp_red_sameTau"] = 1 - fp_st / fp_raw
    for m in ("gru", "tcn", "iforest"):
        o[f"{m}.F1"] = (float(np.mean([r[f"{m}_raw"]["F1"] for r in R])), float(np.mean([r[f"{m}_ns"]["F1"] for r in R])))
        o[f"{m}.fpred"] = 1 - sum(r[f"{m}_ns_sameTau"]["FP"] for r in R) / max(sum(r[f"{m}_raw"]["FP"] for r in R), 1)
    for meth in ("neuro_sem4eda", "lstm_attribution", "soft_rules"):
        pr = [tuple(p) for r in R for p in r["rc"][meth]]; k = sum(a == b for a, b in pr)
        o[f"rc.{meth}"] = (k / len(pr), *wilson(k, len(pr)), len(pr))
    pr = [tuple(p) for r in R for p in r["rc"]["neuro_sem4eda"]]
    o["rc_per_class"] = {c: (sum(a == b for a, b in pr if a == c), sum(a == c for a, _ in pr)) for c in CL}
    o["policyB_unexpl_fp"] = float(np.mean([r["policyB_fp_flagged_unexplained"] for r in R]))
    o["kg_drop50_F1"] = float(np.mean([r["kg_ablation"]["drop_0.5"]["F1"] for r in R]))
    o["kg_noise20_F1"] = float(np.mean([r["kg_ablation"]["noise_0.2"]["F1"] for r in R]))
    o["prauc_lstm"] = float(np.mean([r["prauc"]["lstm"] for r in R]))
    out[name] = o
json.dump(out, open(f"{FIG_OUT}/real_vs_synthetic.json", "w"), indent=1)
for k in out["hybrid"]:
    print(f"{k:28s} synth={out['synthetic'][k]}  hybrid={out['hybrid'][k]}")

"""Aggregate final seeds (1-5) into tables (Markdown + LaTeX) and paper figures (PNG + PDF)."""
import json, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel

SEEDS = [1, 2, 3, 4, 5]
R = [json.load(open(f"out/seed{s}.json")) for s in SEEDS]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True})
CL = ["THERMAL_DSP", "DROOP_TIMING", "OVERLOAD_LUT", "NON_DESIGN"]


def ms(key, f):
    v = np.array([r[key][f] for r in R]); return v.mean(), v.std(ddof=1), v


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


lines = []; tex = []
# ---------- Table A: detection (E1) ----------
rows = [("Sem4EDA (hard thresholds) [1]", None), ("Sem4EDA (soft thresholds)", "soft_rules"),
        ("Isolation Forest", "iforest_raw"), ("Neuro-Sem4EDA (iForest backbone)", "iforest_ns"),
        ("TCN", "tcn_raw"), ("Neuro-Sem4EDA (TCN backbone)", "tcn_ns"),
        ("GRU", "gru_raw"), ("Neuro-Sem4EDA (GRU backbone)", "gru_ns"),
        ("LSTM", "lstm_raw"), ("Neuro-Sem4EDA (LSTM, same tau as LSTM)", "lstm_ns_sameTau"),
        ("Neuro-Sem4EDA (LSTM, own tau)", "lstm_ns")]
lines += ["## Table A - Episode-level detection, test sets, mean ± std over 5 seeds (500 episodes each)", "",
          "| Method | Precision | Recall | F1 | EDLT mean (min) | FP / seed | τ |", "|---|---|---|---|---|---|---|"]
tex += [r"\begin{tabular}{lcccccc}\toprule", r"Method & Precision & Recall & F1 & EDLT (min) & FP & $\tau$\\\midrule"]
for name, k in rows:
    if k is None:
        lines.append(f"| {name} | 1.000 | 0 (early) | — | 0 | 0 | — |")
        tex.append(f"{name} & 1.000 & 0 (early) & -- & 0 & 0 & --\\\\"); continue
    P, R_, F, E, FP = (ms(k, f) for f in ("P", "R", "F1", "EDLT_mean", "FP"))
    taus = [r[k].get("tau") for r in R]; tau = "—" if taus[0] is None else f"{np.mean(taus):.2f}"
    lines.append(f"| {name} | {P[0]:.3f} ± {P[1]:.3f} | {R_[0]:.3f} ± {R_[1]:.3f} | {F[0]:.3f} ± {F[1]:.3f} | "
                 f"{E[0]:.1f} ± {E[1]:.1f} | {FP[0]:.0f} | {tau} |")
    tex.append(f"{name} & {P[0]:.3f}$\\pm${P[1]:.3f} & {R_[0]:.3f}$\\pm${R_[1]:.3f} & {F[0]:.3f}$\\pm${F[1]:.3f} & "
               f"{E[0]:.1f}$\\pm${E[1]:.1f} & {FP[0]:.0f} & {tau}\\\\")
tex += [r"\bottomrule\end{tabular}", ""]
pr = {k: np.mean([r["prauc"][k] for r in R]) for k in R[0]["prauc"]}
lines += ["", "Window-level PR-AUC (mean): " + ", ".join(f"{k} {v:.3f}" for k, v in pr.items()), ""]

# paired tests across seeds (n=5, indicative only)
lines += ["Paired t-tests across seeds (n=5, indicative):"]
for a, b in [("lstm_raw", "lstm_ns_sameTau"), ("lstm_raw", "lstm_ns"), ("iforest_raw", "iforest_ns"), ("gru_raw", "gru_ns"), ("tcn_raw", "tcn_ns")]:
    for f in ("F1", "EDLT_mean", "P"):
        t, p = ttest_rel(ms(a, f)[2], ms(b, f)[2])
        lines.append(f"- {a} vs {b} [{f}]: Δ = {ms(b, f)[0]-ms(a, f)[0]:+.3f}, p = {p:.3f}")
# FP mitigation at equal tau
fpm = [1 - r["lstm_ns_sameTau"]["FP"] / r["lstm_raw"]["FP"] for r in R]
tpk = [r["lstm_ns_sameTau"]["TP"] / r["lstm_raw"]["TP"] for r in R]
fpm_if = [1 - r["iforest_ns"]["FP"] / r["iforest_raw"]["FP"] for r in R]
lines += ["", f"FP mitigation at equal τ (LSTM): {np.mean(fpm):.1%} ± {np.std(fpm, ddof=1):.1%}; "
              f"TP retention: {np.mean(tpk):.1%} ± {np.std(tpk, ddof=1):.1%}",
          f"FP reduction iForest raw→NS (each own τ): {np.mean(fpm_if):.1%} ± {np.std(fpm_if, ddof=1):.1%}",
          f"Policy B: share of LSTM false alarms that the KG labels 'unexplained': "
          f"{np.mean([r['policyB_fp_flagged_unexplained'] for r in R]):.1%}", ""]

# ---------- Table B: root cause (E3) ----------
lines += ["## Table B - Root-cause accuracy on correctly detected faults (pooled over 5 seeds, 95% Wilson CI)", "",
          "| Explanation method | n (TP) | Accuracy | 95% CI |", "|---|---|---|---|"]
tex += [r"\begin{tabular}{lccc}\toprule", r"Explanation method & $n$ & Accuracy & 95\% CI\\\midrule"]
names = {"soft_rules": "Sem4EDA soft thresholds", "lstm_attribution": "LSTM + gradient×input attribution",
         "policyB": "Neuro-Sem4EDA, policy B (all LSTM alerts)", "neuro_sem4eda": "Neuro-Sem4EDA (strict)"}
rcacc = {}
for k in ["soft_rules", "lstm_attribution", "policyB", "neuro_sem4eda"]:
    pairs = sum((r["rc"][k] for r in R), [])
    n = len(pairs); c = sum(a == b for a, b in pairs); p, lo, hi = wilson(c, n); rcacc[k] = (p, lo, hi)
    lines.append(f"| {names[k]} | {n} | {p:.3f} | [{lo:.3f}, {hi:.3f}] |")
    tex.append(f"{names[k]} & {n} & {p:.3f} & [{lo:.3f}, {hi:.3f}]\\\\")
tex += [r"\bottomrule\end{tabular}", ""]
# per-class accuracy for NS and attribution
lines += ["", "Per-class accuracy:", "", "| Class | Neuro-Sem4EDA | LSTM+attribution | Soft rules |", "|---|---|---|---|"]
for c in CL:
    vals = []
    for k in ["neuro_sem4eda", "lstm_attribution", "soft_rules"]:
        pairs = [p for r in R for p in r["rc"][k] if p[0] == c]
        vals.append(f"{np.mean([a == b for a, b in pairs]):.2f} (n={len(pairs)})" if pairs else "—")
    lines.append(f"| {c} | " + " | ".join(vals) + " |")

# ---------- Table C: KG robustness (E4a/b) ----------
lines += ["", "## Table C - Robustness to KG incompleteness / stale EDA facts (LSTM backbone, mean over seeds)", "",
          "| Condition | Precision | Recall | F1 | EDLT |", "|---|---|---|---|---|"]
for k in R[0]["kg_ablation"]:
    v = {f: np.mean([r["kg_ablation"][k][f] for r in R]) for f in ("P", "R", "F1", "EDLT_mean")}
    lab = (f"{float(k.split('_')[1]):.0%} blocks missing a mandatory fact" if k.startswith("drop")
           else f"relative error σ={k.split('_')[1]} on EDA facts")
    lines.append(f"| {lab} | {v['P']:.3f} | {v['R']:.3f} | {v['F1']:.3f} | {v['EDLT_mean']:.1f} |")

# ---------- E5 ----------
E5 = json.load(open("out/e5.json"))
eq = E5["equivalence"]
lines += ["", "## E5 - Bridge correctness and cost", "",
          f"- SPARQL bridge vs vectorised rules on 500 streamed test episodes: identical alert time {eq['same_alert_time']:.0%}, "
          f"identical cause {eq['same_cause']:.0%} ({eq['bridge_calls']} bridge calls, {eq['triples_after']} triples).",
          f"- Bridge latency (assert + SPARQL, RDFLib in-memory, 1 core): median {eq['lat_ms_median']:.1f} ms, p95 {eq['lat_ms_p95']:.1f} ms.",
          f"- LSTM: {E5['lstm']['params']} parameters, {E5['lstm']['single_window_ms']:.3f} ms per window (single), "
          f"{E5['lstm']['batched_per_window_us']:.1f} µs per window (batch 1000).", "",
          "| KG blocks | Triples | Median latency (ms) | p95 (ms) |", "|---|---|---|---|"]
for s in E5["scalability"]:
    lines.append(f"| {s['blocks']} | {s['triples']} | {s['lat_ms_median']:.1f} | {s['lat_ms_p95']:.1f} |")
lines += ["", f"Example directive: “{eq['example']['text']}” (P={eq['example']['p']:.2f}, issued {eq['example']['tf']-eq['example']['t']} min before failure)."]

# ---------- E4 retrain ----------
try:
    E4 = json.load(open("out/e4_retrain.json"))
    lines += ["", "## Table D - Sensor noise and prediction horizon (LSTM retrained, mean over seeds 1-3)", "",
              "| Setting | LSTM F1 | NS F1 | LSTM EDLT | NS EDLT | NS root-cause acc. | PR-AUC |", "|---|---|---|---|---|---|---|"]
    base = {"raw": [ms("lstm_raw", f)[2][:3] for f in ("F1", "EDLT_mean")], "ns": [ms("lstm_ns", f)[2][:3] for f in ("F1", "EDLT_mean")]}
    rc_base = np.mean([np.mean([a == b for a, b in r["rc"]["neuro_sem4eda"]]) for r in R[:3]])
    lines.append(f"| noise ×1, H=60 (reference) | {base['raw'][0].mean():.3f} | {base['ns'][0].mean():.3f} | {base['raw'][1].mean():.1f} | "
                 f"{base['ns'][1].mean():.1f} | {rc_base:.3f} | {np.mean([r['prauc']['lstm'] for r in R[:3]]):.3f} |")
    for cfg in ["noise_2.0_60", "noise_3.0_60", "horizon_1.0_30", "horizon_1.0_90"]:
        rs = [E4[f"{cfg}_seed{s}"] for s in (1, 2, 3) if f"{cfg}_seed{s}" in E4]
        if not rs: continue
        kind, nz, H = cfg.split("_")
        lab = f"noise ×{float(nz):.0f}, H=60" if kind == "noise" else f"noise ×1, H={H}"
        f = lambda m, x: np.mean([r[m][x] for r in rs])
        lines.append(f"| {lab} | {f('raw','F1'):.3f} | {f('ns','F1'):.3f} | {f('raw','EDLT_mean'):.1f} | {f('ns','EDLT_mean'):.1f} | "
                     f"{f('ns','rc_acc'):.3f} | {np.mean([r['prauc'] for r in rs]):.3f} |")
except FileNotFoundError:
    pass

open("out/RESULTS.md", "w").write("\n".join(lines) + "\n")
open("out/tables.tex", "w").write("\n".join(tex) + "\n")

# ================= FIGURES =================
def save(fig, name):
    if len(fig.axes) >= 2:
        fig.subplots_adjust(wspace=0.45)
    fig.savefig(f"out/{name}.png", dpi=200, bbox_inches="tight"); fig.savefig(f"out/{name}.pdf", bbox_inches="tight"); plt.close(fig)

# Fig 1: F1 and EDLT, raw vs NS per backbone (two panels, one axis each)
bk = [("iforest", "iForest"), ("tcn", "TCN"), ("gru", "GRU"), ("lstm", "LSTM")]
fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.8))
x = np.arange(len(bk)); w = 0.36
for ax, f, lab in [(axs[0], "F1", "Episode-level F1"), (axs[1], "EDLT_mean", "Mean lead time (min)")]:
    for j, (suf, col, name) in enumerate([("raw", BLUE, "Predictor alone"), ("ns", ORANGE, "Neuro-Sem4EDA")]):
        m = [ms(f"{b}_{suf}", f)[0] for b, _ in bk]; s = [ms(f"{b}_{suf}", f)[1] for b, _ in bk]
        ax.bar(x + (j - .5) * w, m, w - .04, yerr=s, color=col, label=name, error_kw=dict(ecolor=INK2, lw=.8, capsize=2))
    ax.set_xticks(x, [n for _, n in bk]); ax.set_ylabel(lab); ax.grid(axis="x", visible=False)
axs[0].set_ylim(0, 1); axs[0].legend(frameon=False, loc="upper left", ncol=2, fontsize=8)
save(fig, "fig_detection")

# Fig 2: tau sweep (LSTM) precision-recall and lead time
fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.8))
for mode, col, name in [("raw", BLUE, "LSTM alone"), ("ns", ORANGE, "Neuro-Sem4EDA")]:
    P = np.mean([[d["P"] for d in r["sweep"][mode]] for r in R], 0); Rc = np.mean([[d["R"] for d in r["sweep"][mode]] for r in R], 0)
    E = np.mean([[d["EDLT_mean"] for d in r["sweep"][mode]] for r in R], 0); T = [d["tau"] for d in R[0]["sweep"][mode]]
    axs[0].plot(Rc, P, color=col, lw=2, marker="o", ms=3, label=name)
    axs[1].plot(T, E, color=col, lw=2, marker="o", ms=3, label=name)
axs[0].set_xlabel("Recall"); axs[0].set_ylabel("Precision"); axs[0].legend(frameon=False, fontsize=8)
axs[1].set_xlabel("Alert threshold τ"); axs[1].set_ylabel("Mean lead time (min)")
save(fig, "fig_tau_sweep")

# Fig 3: root-cause accuracy with CI + confusion matrix of NS
fig, axs = plt.subplots(1, 2, figsize=(7.8, 3.0), gridspec_kw=dict(width_ratios=[1.1, 1]))
ks = ["soft_rules", "lstm_attribution", "policyB", "neuro_sem4eda"]
lab = ["Soft\nthresholds", "LSTM +\nattribution", "Neuro-\nSem4EDA\n(policy B)", "Neuro-\nSem4EDA\n(strict)"]
p = [rcacc[k][0] for k in ks]; err = [[rcacc[k][0] - rcacc[k][1] for k in ks], [rcacc[k][2] - rcacc[k][0] for k in ks]]
axs[0].bar(range(4), p, .6, yerr=err, color=[BLUE, BLUE, ORANGE, ORANGE], error_kw=dict(ecolor=INK2, lw=.8, capsize=2))
for i, v in enumerate(p): axs[0].text(i, v + .07, f"{v:.2f}", ha="center", color=INK, fontsize=8)
axs[0].set_xticks(range(4), lab, fontsize=7.5); axs[0].set_ylim(0, 1.05); axs[0].set_ylabel("Root-cause accuracy"); axs[0].grid(axis="x", visible=False)
cm = np.zeros((4, 4))
for r in R:
    for a, b in r["rc"]["neuro_sem4eda"]: cm[CL.index(a), CL.index(b)] += 1
cmn = cm / cm.sum(1, keepdims=True)
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("b", ["#f5f9fe", "#b6d5f8", "#519ced", "#1b64be", "#0e3d7e"])
axs[1].imshow(cmn, cmap=cmap, vmin=0, vmax=1); axs[1].grid(False)
short = ["Thermal\n(DSP)", "Droop\n(timing)", "Overload\n(LUT)", "Non-\ndesign"]
axs[1].set_xticks(range(4), short, fontsize=7); axs[1].set_yticks(range(4), short, fontsize=7)
axs[1].set_xlabel("Diagnosed cause"); axs[1].set_ylabel("True cause")
for i in range(4):
    for j in range(4):
        axs[1].text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center", fontsize=7, color="white" if cmn[i, j] > .55 else INK)
save(fig, "fig_root_cause")

# Fig 4: KG robustness
fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.6), sharey=True)
drop = [0.0, .1, .2, .3, .5]; nz = [0.0, .05, .1, .2]
for ax, keys, xs, xl in [(axs[0], [f"drop_{d}" for d in drop], [d * 100 for d in drop], "Blocks missing a mandatory EDA fact (%)"),
                         (axs[1], [f"noise_{s}" for s in nz], [s * 100 for s in nz], "Relative error on EDA facts (%)")]:
    for f, col, name in [("R", BLUE, "Recall"), ("P", ORANGE, "Precision"), ("F1", AQUA, "F1")]:
        ax.plot(xs, [np.mean([r["kg_ablation"][k][f] for r in R]) for k in keys], color=col, lw=2, marker="o", ms=3, label=name)
    ax.set_xlabel(xl); ax.set_ylim(0, 1)
axs[0].legend(frameon=False, fontsize=8, ncol=3, loc="lower left")
save(fig, "fig_kg_robustness")
print("\n".join(lines))

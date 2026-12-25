"""Figure: synthetic vs real-design (hybrid) evaluation. Left: per-class root-cause accuracy of
Neuro-Sem4EDA. Right: label-efficiency of the random forest vs Neuro-Sem4EDA, both evaluations."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG_DIR = lambda c: os.path.join(ROOT, "configs", c)
FIG_OUT = os.path.join(ROOT, "figures", "out"); os.makedirs(FIG_OUT, exist_ok=True)
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})
SEEDS = [1, 2, 3, 4, 5]
CL = ["THERMAL_DSP", "DROOP_TIMING", "OVERLOAD_LUT", "NON_DESIGN"]
LAB = ["Thermal\n(DSP)", "Droop\n(timing)", "Overload\n(LUT)", "Non-\ndesign", "All"]
DIRS = {"Synthetic design facts": CFG_DIR("e1_synthetic"), "Real reports, Eq. (8)": CFG_DIR("e2_real_reports"),
        "Real reports, calibrated timing": CFG_DIR("e3_real_calibrated")}
COL = {"Synthetic design facts": BLUE, "Real reports, Eq. (8)": ORANGE, "Real reports, calibrated timing": "#00b894"}

fig, axs = plt.subplots(1, 2, figsize=(7.8, 2.9), gridspec_kw=dict(width_ratios=[1.25, 1]))
ax = axs[0]; x = np.arange(5); w = 0.27
for j, (name, d) in enumerate(DIRS.items()):
    pr = [tuple(p) for s in SEEDS for p in json.load(open(f"{d}/out/seed{s}.json"))["rc"]["neuro_sem4eda"]]
    acc, ns = [], []
    for c in CL:
        sub = [(a, b) for a, b in pr if a == c]; ns.append(len(sub)); acc.append(np.mean([a == b for a, b in sub]) if sub else np.nan)
    acc.append(np.mean([a == b for a, b in pr])); ns.append(len(pr))
    xs = x + (j - 1) * w
    ax.bar(xs, np.nan_to_num(acc), w - .04, color=COL[name], label=name)
    for xi, a, n in zip(xs, acc, ns):
        ax.text(xi, (0 if np.isnan(a) else a) + .02, "n/a" if np.isnan(a) else f"{a:.2f}", ha="center", fontsize=5.5, color=INK, rotation=90, va="bottom")
ax.set_xticks(x, LAB, fontsize=7.5); ax.set_ylim(0, 1.22)
ax.set_ylabel("Root-cause accuracy"); ax.grid(axis="x", visible=False)
ax.legend(frameon=False, fontsize=7.5, loc="upper center", ncol=3, bbox_to_anchor=(0.85, 1.16), columnspacing=1.0, handlelength=1.2)

ax = axs[1]
for name, d in DIRS.items():
    R = json.load(open(f"{d}/out/e6.json")); ks = sorted(R[0]["curve"], key=int); xs = [int(k) for k in ks]
    m = [np.mean([r["curve"][k] for r in R]) for k in ks]; sd = [np.std([r["curve"][k] for r in R], ddof=1) for k in ks]
    nsm = np.mean([np.mean([a == b for a, b in r["rc_setA"]["ns"]]) for r in R])
    ax.errorbar(xs, m, yerr=sd, color=COL[name], lw=2, marker="o", ms=3, capsize=2)
    ax.axhline(nsm, color=COL[name], lw=1.4, ls="--")
ax.plot([], [], color=INK2, lw=2, marker="o", ms=3, label="Random forest (cause labels)")
ax.plot([], [], color=INK2, lw=1.4, ls="--", label="Neuro-Sem4EDA (no labels)")
ax.set_xscale("log"); ax.set_xticks(xs, [str(v) for v in xs]); ax.minorticks_off(); ax.set_ylim(0, 1.05)
ax.set_xlabel("Labelled failing episodes per cause"); ax.set_ylabel("Root-cause accuracy")
ax.legend(frameon=False, fontsize=7, loc="lower right")
fig.subplots_adjust(wspace=0.35)
fig.savefig(f"{FIG_OUT}/fig_real_data.pdf", bbox_inches="tight"); fig.savefig(f"{FIG_OUT}/fig_real_data.png", dpi=160, bbox_inches="tight")

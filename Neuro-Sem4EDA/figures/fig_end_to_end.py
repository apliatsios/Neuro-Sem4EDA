"""End-to-end outcome per fault class: correct diagnosis / detected with wrong cause / missed."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG_DIR = lambda c: os.path.join(ROOT, "configs", c)
FIG_OUT = os.path.join(ROOT, "figures", "out"); os.makedirs(FIG_OUT, exist_ok=True)
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})
CFG = [("E1: synthetic facts", CFG_DIR("e1_synthetic")), ("E2: real reports", CFG_DIR("e2_real_reports")),
       ("E3: real reports, calibrated", CFG_DIR("e3_real_calibrated"))]
ROWS = [("Thermal (DSP)", "THERMAL_DSP", "ns"), ("Droop", "DROOP_TIMING", "ns"), ("Droop, +NS2 alerts", "DROOP_TIMING", "si_ns2"),
        ("Overload (LUT)", "OVERLOAD_LUT", "ns"), ("Non-design", "NON_DESIGN", "ns")]
C_OK, C_WRONG, C_MISS = "#00b894", "#f47230", "#d9d9d9"
fig, axs = plt.subplots(1, 3, figsize=(7.8, 2.4), sharey=True)
for ax, (title, d) in zip(axs, CFG):
    R = json.load(open(f"{d}/out/si.json"))
    for j, (lab, c, pol) in enumerate(ROWS):
        n, det, ok = np.sum([r[pol]["per_class"][c] for r in R], 0)
        y = len(ROWS) - 1 - j
        f_ok, f_wr, f_mi = ok / n, (det - ok) / n, (n - det) / n
        ax.barh(y, f_ok, color=C_OK, height=0.62, edgecolor="white", linewidth=1)
        ax.barh(y, f_wr, left=f_ok, color=C_WRONG, height=0.62, edgecolor="white", linewidth=1)
        ax.barh(y, f_mi, left=f_ok + f_wr, color=C_MISS, height=0.62, edgecolor="white", linewidth=1)
        ax.text(1.02, y, f"{ok}/{n}", va="center", fontsize=7, color=INK2)
    ax.set_title(title, fontsize=8.5, color=INK); ax.set_xlim(0, 1); ax.set_xticks([0, .5, 1], ["0", "0.5", "1"])
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
axs[0].set_yticks(range(len(ROWS)), [r[0] for r in ROWS][::-1])
axs[1].set_xlabel("Share of failures in the class")
h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (C_OK, C_WRONG, C_MISS)]
fig.legend(h, ["detected, correct cause", "detected, wrong cause", "missed"], loc="upper center", ncol=3,
           frameon=False, bbox_to_anchor=(0.55, 1.08), fontsize=7.5)
fig.subplots_adjust(wspace=0.45)
fig.savefig(f"{FIG_OUT}/fig_end_to_end.pdf", bbox_inches="tight"); fig.savefig(f"{FIG_OUT}/fig_end_to_end.png", dpi=150, bbox_inches="tight")

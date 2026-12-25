
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG_DIR = lambda c: os.path.join(ROOT, "configs", c)
FIG_OUT = os.path.join(ROOT, "figures", "out"); os.makedirs(FIG_OUT, exist_ok=True)
import json, glob, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"; INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})
def load(tag): return json.load(open(sorted(glob.glob(os.path.join(CFG_DIR("model_mismatch"), "out", f"mm_{tag}*.json")))[-1]))["runs"]
def rc(r): return r["rc_acc"]
def e2e(r): v = np.array(list(r["per_class"].values())); return v[:, 2].sum() / v[:, 0].sum()
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.6), gridspec_kw=dict(width_ratios=[1, 1.15]))
ax = axs[0]; lv = [0, .25, .5, 1]; tags = ["m000", "m025", "m050", "m100"]
for f, col, lab in ((rc, GREEN, "Root-cause accuracy (detected)"), (e2e, BLUE, "End-to-end accuracy")):
    m = [np.mean([f(r) for r in load(t)]) for t in tags]; sd = [np.std([f(r) for r in load(t)], ddof=1) for t in tags]
    ax.errorbar(lv, m, yerr=sd, color=col, lw=2, marker="o", ms=3.5, capsize=2, label=lab)
ax.set_xticks(lv, ["none", "0.25", "0.5", "1"]); ax.set_xlabel("Mismatch strength (all parameters)")
ax.set_ylim(0.5, 1.0); ax.set_ylabel("Accuracy"); ax.legend(frameon=False, fontsize=7, loc="lower left")
ax = axs[1]
cats = [("None", "m000"), ("Power\nsplit", "p_power"), ("Leakage", "p_leak"), ("Thermal\n$\\tau$", "p_tau"), ("Slack vs.\nvoltage", "p_gv")]
for i, (lab, t) in enumerate(cats):
    R = load(t); R = [r for r in R if r["seed"] in (1, 2, 3)]
    v = [rc(r) for r in R]
    ax.bar(i, np.mean(v), 0.6, color=GREEN if t != "m000" else INK2)
    ax.scatter([i] * len(v), v, s=10, color=INK, zorder=3)
    ax.text(i, max(v) + 0.02, f"{np.mean(v):.2f}", ha="center", fontsize=7, color=INK)
ax.set_xticks(range(len(cats)), [c[0] for c in cats], fontsize=7.5); ax.set_ylim(0.5, 1.05)
ax.set_ylabel("Root-cause accuracy"); ax.set_title("One parameter perturbed at full strength", fontsize=8, color=INK)
ax.grid(axis="x", visible=False)
fig.subplots_adjust(wspace=0.32)
fig.savefig(f"{FIG_OUT}/fig_model_mismatch.pdf", bbox_inches="tight"); fig.savefig(f"{FIG_OUT}/fig_model_mismatch.png", dpi=150, bbox_inches="tight")

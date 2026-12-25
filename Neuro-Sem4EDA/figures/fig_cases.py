"""Illustrative cases (E3, seed 1): junction temperature and LSTM probability with onset, alert and failure."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG_DIR = lambda c: os.path.join(ROOT, "configs", c)
FIG_OUT = os.path.join(ROOT, "figures", "out"); os.makedirs(FIG_OUT, exist_ok=True)
import sys; sys.path[:0] = [CFG_DIR("e3_real_calibrated"), os.path.join(ROOT, "src")]  # run.py uses the E3 simulator
import pickle, json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import run
BLUE, ORANGE, GREEN, RED = "#257de0", "#f47230", "#00b894", "#d64545"; INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5})
C = pickle.load(open(os.path.join(CFG_DIR("e3_real_calibrated"), "out", "cache_seed1.pkl"), "rb")); R = json.load(open(os.path.join(CFG_DIR("e3_real_calibrated"), "out", "seed1.json")))
test, St = C["test"], C["St"]; tau_ns = R["lstm_ns"]["tau"]; tau_raw = R["lstm_raw"]["tau"]
cases = [(48, "A: DSP thermal stress", "ns"), (40, "B: LUT over-activity", "ns"), (8, "C: ambient decoy", "raw")]
fig, axs = plt.subplots(2, 3, figsize=(7.6, 3.4), sharex="col", gridspec_kw=dict(height_ratios=[1, 1]))
for j, (i, title, mode) in enumerate(cases):
    e, s = test[i], St[i]; n = s["n"]; t = np.arange(n)
    p = np.array(s["probs"]["lstm"][:n], float); p[:29] = np.nan; T = e["X"][:n, 1]
    t_ns, c_ns = run.alert(s, "lstm", tau_ns, "ns"); t_raw, _ = run.alert(s, "lstm", tau_raw, "raw")
    a0, a1 = axs[0, j], axs[1, j]
    a0.plot(t, T, color=ORANGE, lw=1.6)
    a1.plot(t, p, color=BLUE, lw=1.6); a1.axhline(tau_ns, color=INK2, lw=0.8, ls=":")
    for ax in (a0, a1):
        ax.axvline(e["t0"], color=INK2, lw=1, ls="--")
        if e["tf"] is not None: ax.axvline(e["tf"], color=RED, lw=1.2)
        if t_ns is not None: ax.axvline(t_ns, color=GREEN, lw=1.6)
        elif t_raw is not None: ax.axvline(t_raw, color=GREEN, lw=1.2, ls="-.")
    a1.set_ylim(0, 1.02); a1.set_xlabel("Minute")
    if t_ns is not None:
        NM = {"THERMAL_DSP": "DSP thermal", "OVERLOAD_LUT": "LUT overload", "DROOP_TIMING": "droop", "NON_DESIGN": "non-design"}
        sub = f"diagnosed: {NM[c_ns]} ({'correct' if c_ns == e['cause'] else 'wrong'})"
    else:
        sub = "LSTM alert withheld (no rule)"
    a0.set_title(f"Case {title}\n{sub}", fontsize=7.5, color=INK, loc="left")
axs[0, 0].set_ylabel("$T_{op}$ (°C)"); axs[1, 0].set_ylabel("$P_{anomaly}$")
h = [plt.Line2D([], [], color=INK2, ls="--"), plt.Line2D([], [], color=GREEN, lw=1.6), plt.Line2D([], [], color=GREEN, ls="-."),
     plt.Line2D([], [], color=RED, lw=1.2), plt.Line2D([], [], color=INK2, ls=":")]
fig.legend(h, ["fault onset", "Neuro-Sem4EDA alert", "LSTM-only alert", "failure", r"threshold $\tau$"], loc="upper center", ncol=5,
           frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(f"{FIG_OUT}/fig_cases.pdf", bbox_inches="tight"); fig.savefig(f"{FIG_OUT}/fig_cases.png", dpi=150, bbox_inches="tight")
for i, _, _ in cases:
    print(i, run.alert(St[i], "lstm", tau_ns, "ns"), run.alert(St[i], "lstm", tau_raw, "raw"), test[i]["t0"], test[i]["tf"])

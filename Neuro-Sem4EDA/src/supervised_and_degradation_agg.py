import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel

R = json.load(open("out/e6.json"))
CL = ["THERMAL_DSP", "DROOP_TIMING", "OVERLOAD_LUT", "NON_DESIGN"]
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK2, GRID = "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True})


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


L = ["# E6 results (re-run, seeds 1-5)", "",
     f"Re-run NS F1 (LSTM): {np.mean([r['ns_F1'] for r in R]):.3f} ± {np.std([r['ns_F1'] for r in R], ddof=1):.3f}; "
     f"LSTM alone {np.mean([r['raw_F1'] for r in R]):.3f}", ""]
for setname, keys in [("rc_setA", ["ns", "rf_tel", "rf_tel_eda"]), ("rc_setB", ["ns_policyB", "rf_tel", "rf_tel_eda"])]:
    L += [f"## {setname}", "", "| Method | n | Acc | 95% CI | per-seed mean |", "|---|---|---|---|---|"]
    per = {}
    for k in keys:
        pairs = sum((r[setname][k] for r in R), [])
        n = len(pairs); c = sum(a == b for a, b in pairs); p, lo, hi = wilson(c, n)
        per[k] = [np.mean([a == b for a, b in r[setname][k]]) for r in R]
        L.append(f"| {k} | {n} | {p:.3f} | [{lo:.3f}, {hi:.3f}] | {np.mean(per[k]):.3f} ± {np.std(per[k], ddof=1):.3f} |")
    a, b = keys[0], keys[2]
    t, pv = ttest_rel(per[a], per[b]); L.append(f"paired t ({a} vs {b}): p = {pv:.3f}")
    L += ["", "| Class | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for c in CL:
        row = []
        for k in keys:
            pairs = [p for r in R for p in r[setname][k] if p[0] == c]
            row.append(f"{np.mean([a_ == b_ for a_, b_ in pairs]):.2f} (n={len(pairs)})")
        L.append(f"| {c} | " + " | ".join(row) + " |")
    L.append("")
ks = sorted(R[0]["curve"], key=int)
L += ["## Label-efficiency (RF tel+EDA, failing training episodes per class)", ""]
for k in ks:
    v = [r["curve"][k] for r in R]; L.append(f"- {k}: {np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}")
L.append(f"- all (~{int(np.mean([np.mean(list(r['n_train_per_class'].values())) for r in R]))} per class): "
         f"{np.mean([np.mean([a == b for a, b in r['rc_setA']['rf_tel_eda']]) for r in R]):.3f}")
L += ["", "## Strict vs degradation-tolerant rules", "", "| Missing | Mode | P | R | F1 | EDLT | RC acc | generic |", "|---|---|---|---|---|---|---|---|"]
ps = ["0.0", "0.1", "0.2", "0.3", "0.5"]
for p in ps:
    for m in ("strict", "fallback"):
        v = {f: np.mean([r["fallback"][f"{m}_{p}"][f] for r in R]) for f in ("P", "R", "F1", "EDLT", "rc", "generic")}
        L.append(f"| {float(p):.0%} | {m} | {v['P']:.3f} | {v['R']:.3f} | {v['F1']:.3f} | {v['EDLT']:.1f} | {v['rc']:.3f} | {v['generic']:.3f} |")
open("out/E6_RESULTS.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))

# figure
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
ax = axs[0]
xs = [int(k) for k in ks]; m = [np.mean([r["curve"][k] for r in R]) for k in ks]; s = [np.std([r["curve"][k] for r in R], ddof=1) for k in ks]
ax.errorbar(xs, m, yerr=s, color=BLUE, lw=2, marker="o", ms=3, capsize=2, label="Random forest (telemetry + EDA)")
nsm = np.mean([np.mean([a == b for a, b in r["rc_setA"]["ns"]]) for r in R])
ax.axhline(nsm, color=ORANGE, lw=2, label="Neuro-Sem4EDA (no cause labels)")
ax.set_xscale("log"); ax.set_xticks(xs, [str(x) for x in xs]); ax.set_ylim(0, 1)
ax.set_xlabel("Labelled failing episodes per cause"); ax.set_ylabel("Root-cause accuracy"); ax.legend(frameon=False, fontsize=7.5, loc="lower right")
ax = axs[1]
xp = [float(p) * 100 for p in ps]
for mode, col, name in [("strict", BLUE, "Strict rules"), ("fallback", ORANGE, "Degradation-tolerant rules")]:
    ax.plot(xp, [np.mean([r["fallback"][f"{mode}_{p}"]["R"] for r in R]) for p in ps], color=col, lw=2, marker="o", ms=3, label=name)
ax.set_ylim(0, 1); ax.set_xlabel("Blocks missing a mandatory EDA fact (%)"); ax.set_ylabel("Recall"); ax.legend(frameon=False, fontsize=7.5, loc="lower left")
fig.savefig("out/fig_e6.png", dpi=200, bbox_inches="tight"); fig.savefig("out/fig_e6.pdf", bbox_inches="tight")

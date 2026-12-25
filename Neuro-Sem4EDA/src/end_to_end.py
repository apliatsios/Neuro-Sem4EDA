"""End-to-end per-class analysis and symbolic-initiated alerts (rules may raise alerts on their own).
Policies (LSTM backbone, tau re-selected on validation for every policy):
  ns      : predictor-gated (the paper's strict policy)
  si_ns2  : ns  OR  rule NS2 (falling voltage on a low-slack block) held for K steps
  si_all  : ns  OR  any diagnostic rule held for K steps
Writes out/si.json."""
import os, sys, json, pickle, collections
import numpy as np
import run, sim, kg
K = int(sys.argv[2]) if len(sys.argv) > 2 else 5
CL = ["THERMAL_DSP", "DROOP_TIMING", "OVERLOAD_LUT", "NON_DESIGN"]


def held(causes, n, pred, k):
    r = 0
    for t in range(n):
        r = r + 1 if pred(causes[t]) else 0
        if r >= k: return t
    return None


def policy(s, tau, kind):
    t_ns, c_ns = run.alert(s, "lstm", tau, "ns")
    if kind == "ns": return t_ns, c_ns
    pred = (lambda c: c == "DROOP_TIMING") if kind == "si_ns2" else (lambda c: c != "")
    t_si = held(s["causes"], s["n"], pred, K)
    if t_si is not None and (t_ns is None or t_si < t_ns): return t_si, s["causes"][t_si]
    return t_ns, c_ns


def evaluate(eps, S, tau, kind):
    res = [policy(s, tau, kind) for s in S]
    sc = run.score(eps, [r[0] for r in res]); sc["res"] = res
    return sc


def main(seeds):
    out = []
    for s in seeds:
        val = sim.make_dataset(300, 1000 * s + 2)
        if os.path.exists(f"out/cache_seed{s}.pkl"):   # models cached by run.py
            C = pickle.load(open(f"out/cache_seed{s}.pkl", "rb"))
            Sv, _ = run.build({"lstm": C["nets"]["lstm"]}, C["mu"], C["sd"], val)
            test, St = C["test"], C["St"]
        else:   # no cache: retrain the LSTM (same seed and protocol as run.py)
            nets, mu, sd, _, _ = run.train_all(s, which=("lstm",))
            test = sim.make_dataset(500, 1000 * s + 3)
            Sv, _ = run.build(nets, mu, sd, val); St, _ = run.build(nets, mu, sd, test)
        rec = {"seed": s}
        for kind in ("ns", "si_ns2", "si_all"):
            tau = max(run.TAUS, key=lambda t: (evaluate(val, Sv, t, kind)["F1"], -t))
            sc = evaluate(test, St, tau, kind)
            per = {}
            for c in CL:
                idx = [i for i, e in enumerate(test) if e["cause"] == c]
                det = [i for i in idx if i in sc["tp_idx"]]
                ok = [i for i in det if sc["res"][i][1] == c]
                per[c] = [len(idx), len(det), len(ok)]
            rec[kind] = dict(tau=float(tau), P=sc["P"], R=sc["R"], F1=sc["F1"], FP=sc["FP"], TP=sc["TP"],
                             EDLT=sc["EDLT_mean"], per_class=per)
        out.append(rec); print(s, {k: (round(rec[k]["F1"], 3), rec[k]["FP"]) for k in ("ns", "si_ns2", "si_all")}, flush=True)
    json.dump(out, open("out/si.json", "w"), indent=1)


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1, 2, 3, 4, 5])

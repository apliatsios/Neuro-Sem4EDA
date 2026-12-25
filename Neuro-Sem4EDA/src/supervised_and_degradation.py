"""Supervised baselines and degradation-tolerant rules: (a) supervised root-cause baselines (random forest on telemetry, and on telemetry + EDA facts),
including a label-efficiency curve; (b) degradation-tolerant (OPTIONAL) rule base under missing EDA facts.
Re-runs the LSTM pipeline per seed (see paper: CPU LSTM training is not bit-reproducible), so Neuro-Sem4EDA
is re-evaluated in the same run and all comparisons here are paired."""
import json, sys, time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import kg, run, sim

CL = sim.CLASSES


def feats(ep, t, static=True):
    X = ep["X"]; w = X[max(0, t - kg.TREND_W + 1): t + 1]
    sl = kg.slopes_all(X[: t + 1])[t] if t >= kg.TREND_W - 1 else np.zeros(4)
    f = [*X[t], *sl, *w.std(0)]
    if static:
        b = ep["block"]; f += [b["dsp"], b["lut"], kg.dsp_share(b), b["wns0"], b["imax"]]
    return np.array(f, float)


def train_rf(eps, static, seed, max_eps_per_class=None):
    rng = np.random.default_rng(seed)
    by = {c: [e for e in eps if e["cause"] == c] for c in CL}
    if max_eps_per_class:
        by = {c: [by[c][i] for i in rng.permutation(len(by[c]))[:max_eps_per_class]] for c in CL}
    Xs, ys = [], []
    for c, lst in by.items():
        for e in lst:
            for t in range(max(e["t0"], kg.TREND_W), e["tf"], 3):
                Xs.append(feats(e, t, static)); ys.append(c)
    return RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=2).fit(np.array(Xs), ys)


def rc_eval(test, alerts, idx, rf, static):
    return [(test[i]["cause"], rf.predict(feats(test[i], alerts[i][0], static)[None])[0]) for i in idx]


def run_seed(seed):
    t0 = time.time()
    nets, mu, sd, _, _ = run.train_all(seed, which=("lstm",))
    tr = sim.make_dataset(1200, 1000 * seed + 1)
    val = sim.make_dataset(300, 1000 * seed + 2); test = sim.make_dataset(500, 1000 * seed + 3)
    Sv, _ = run.build(nets, mu, sd, val); St, _ = run.build(nets, mu, sd, test)
    tau_ns = run.pick_tau(val, Sv, "lstm", "ns"); tau_raw = run.pick_tau(val, Sv, "lstm", "raw")
    ns = run.eval_method(test, St, "lstm", tau_ns, "ns"); raw = run.eval_method(test, St, "lstm", tau_raw, "raw")
    R = dict(seed=seed, tau_ns=tau_ns, ns_F1=ns["F1"], raw_F1=raw["F1"])
    rf_t = train_rf(tr, False, seed); rf_te = train_rf(tr, True, seed)
    gt = [e["cause"] for e in test]
    R["rc_setA"] = dict(  # alert times of Neuro-Sem4EDA (strict)
        ns=[(gt[i], ns["alerts"][i][1]) for i in ns["tp_idx"]],
        rf_tel=rc_eval(test, ns["alerts"], ns["tp_idx"], rf_t, False),
        rf_tel_eda=rc_eval(test, ns["alerts"], ns["tp_idx"], rf_te, True))
    R["rc_setB"] = dict(  # alert times of the LSTM alone (policy B)
        ns_policyB=[(gt[i], St[i]["causes"][raw["alerts"][i][0]] or "UNEXPLAINED") for i in raw["tp_idx"]],
        rf_tel=rc_eval(test, raw["alerts"], raw["tp_idx"], rf_t, False),
        rf_tel_eda=rc_eval(test, raw["alerts"], raw["tp_idx"], rf_te, True))
    # label-efficiency curve (failing training episodes per class)
    R["curve"] = {}
    for k in (2, 5, 10, 25, 50):
        rf_k = train_rf(tr, True, seed, k)
        p = rc_eval(test, ns["alerts"], ns["tp_idx"], rf_k, True)
        R["curve"][k] = float(np.mean([a == b for a, b in p]))
    R["n_train_per_class"] = {c: sum(e["cause"] == c for e in tr) for c in CL}
    # degradation-tolerant rules under missing EDA facts (same tau as strict)
    rng = np.random.default_rng(seed); fb = {}
    for p_ in (0.0, 0.1, 0.2, 0.3, 0.5):
        drops = [tuple(rng.choice(["share", "wns"], 1)) if rng.random() < p_ else () for _ in test]
        for mode in ("strict", "fallback"):
            S2 = [dict(s, causes=kg.rules_numpy(s["flags"], ep["block"], d, fallback=(mode == "fallback")))
                  for s, ep, d in zip(St, test, drops)]
            e = run.eval_method(test, S2, "lstm", tau_ns, "ns")
            pairs = [(gt[i], e["alerts"][i][1]) for i in e["tp_idx"]]
            fb[f"{mode}_{p_}"] = dict(P=e["P"], R=e["R"], F1=e["F1"], EDLT=e["EDLT_mean"],
                                      rc=float(np.mean([a == b for a, b in pairs])) if pairs else 0.0,
                                      generic=float(np.mean([b == "WORKLOAD" for _, b in pairs])) if pairs else 0.0)
    R["fallback"] = fb
    print(f"seed {seed} {time.time()-t0:.0f}s  NS F1 {ns['F1']:.3f}  RC ns "
          f"{np.mean([a==b for a,b in R['rc_setA']['ns']]):.3f} rf_tel_eda "
          f"{np.mean([a==b for a,b in R['rc_setA']['rf_tel_eda']]):.3f}", flush=True)
    return R


if __name__ == "__main__":
    out = [run_seed(s) for s in (1, 2, 3, 4, 5)]
    json.dump(out, open("out/e6.json", "w"), default=str)

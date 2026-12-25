"""Main experiment runner: E1 (detection), E2 (filtering trade-off), E3 (root cause), E4 (ablations)."""
import json, pickle, sys, time
import numpy as np
from sklearn.metrics import average_precision_score
import sim, kg, models as M

TAUS = np.round(np.r_[np.arange(0.05, 0.96, 0.05), 0.97, 0.98, 0.99], 2)
DEB = 2  # debounce: P > tau for DEB consecutive samples


def first_true(mask, start=0):
    """index of first DEB-consecutive run of True at or after `start` (returns end of run)."""
    run = 0
    for t in range(start, len(mask)):
        run = run + 1 if mask[t] else 0
        if run >= DEB: return t
    return None


def episode_series(ep, probs_by_model, mu, sd, kg_drop=(), kg_noise=None):
    """Per-episode cached series: probabilities (aligned to t), trend flags, rule causes."""
    n = ep["tf"] if ep["tf"] is not None else sim.EP_LEN
    sl = kg.slopes_all(ep["X"])[:n]
    fl = kg.trend_flags(sl)
    fl = {k: v.copy() for k, v in fl.items()}
    for k in fl: fl[k][:kg.TREND_W - 1] = False
    b = ep["block"] if kg_noise is None else kg_noise(ep["block"])
    return dict(n=n, flags=fl, causes=kg.rules_numpy(fl, b, kg_drop), probs=probs_by_model)


def alert(series, model, tau, mode):
    """mode: 'raw' | 'ns' (strict filter) -> (t_alert, cause_at_alert)"""
    p = series["probs"][model]
    m = p > tau
    if mode == "ns": m = m & (series["causes"] != "")
    # debounce on the raw exceedance, confirmation on the symbolic match at that step
    if mode == "ns":
        raw = p > tau; run = 0
        for t in range(series["n"]):
            run = run + 1 if raw[t] else 0
            if run >= DEB and series["causes"][t] != "": return t, series["causes"][t]
        return None, None
    t = first_true(m)
    return t, None


def score(eps, alerts):
    """Episode-level metrics. alerts: list of (t_alert or None)."""
    tp = fp = fn = 0; lead = []; tp_idx = []
    for i, (ep, ta) in enumerate(zip(eps, alerts)):
        if ep["tf"] is None:
            fp += ta is not None
        else:
            if ta is not None and ta < ep["t0"]:
                fp += 1; fn += 1          # alarm before the fault existed: false alarm + miss
            elif ta is not None:
                tp += 1; lead.append(ep["tf"] - ta); tp_idx.append(i)
            else:
                fn += 1
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
    return dict(P=P, R=R, F1=2 * P * R / max(P + R, 1e-9), TP=tp, FP=fp, FN=fn,
                EDLT_mean=float(np.mean(lead)) if lead else 0.0,
                EDLT_med=float(np.median(lead)) if lead else 0.0, lead=lead, tp_idx=tp_idx)


def eval_method(eps, S, model, tau, mode):
    res = [alert(s, model, tau, mode) for s in S]
    sc = score(eps, [r[0] for r in res])
    sc["alerts"] = res
    return sc


def pick_tau(eps, S, model, mode):
    best = max(TAUS, key=lambda t: (eval_method(eps, S, model, t, mode)["F1"], -t))
    return float(best)


def soft_rules(eps):
    """Strong symbolic baseline: Sem4EDA with early (soft) thresholds instead of hard limits."""
    out = []
    for ep in eps:
        X = ep["X"]; n = ep["tf"] if ep["tf"] is not None else len(X)
        trig = np.stack([X[:n, 1] > 75, X[:n, 2] < 0.97, X[:n, 3] > 0.85 * ep["block"]["imax"]], 1)
        t = first_true(trig.any(1))
        cause = None if t is None else ["THERMAL_DSP", "DROOP_TIMING", "OVERLOAD_LUT"][int(np.argmax(trig[t]))]
        out.append((t, cause))
    return out


def predict_all(net_or_if, eps, mu, sd, kind):
    out = []
    for ep in eps:
        Xw, _, t = M.windows(ep, 60, mu, sd)
        p = np.zeros(ep["tf"] if ep["tf"] is not None else sim.EP_LEN)
        if len(Xw):
            p[t] = M.predict_net(net_or_if, Xw) if kind == "net" else net_or_if.predict(Xw)
        out.append(p)
    return out


def train_all(seed, H=60, noise=1.0, n_train=1200, which=("lstm", "gru", "tcn", "iforest")):
    tr = sim.make_dataset(n_train, 1000 * seed + 1, noise)
    allX = np.concatenate([e["X"] for e in tr]); mu, sd = allX.mean(0), allX.std(0)
    W = [M.windows(e, H, mu, sd) for e in tr]
    Xw = np.concatenate([w[0][::3] for w in W]); y = np.concatenate([w[1][::3] for w in W])
    nets = {}
    t0 = time.time()
    if "lstm" in which: nets["lstm"] = M.train_net(M.RNN("lstm"), Xw, y, seed)
    if "gru" in which: nets["gru"] = M.train_net(M.RNN("gru"), Xw, y, seed)
    if "tcn" in which: nets["tcn"] = M.train_net(M.TCN(), Xw, y, seed)
    if "iforest" in which:
        ben = np.concatenate([w[0][::3] for w, e in zip(W, tr) if e["tf"] is None])
        nets["iforest"] = M.IForest().fit(ben, seed)
    return nets, mu, sd, len(Xw), time.time() - t0


def build(nets, mu, sd, eps, **kw):
    probs = {k: predict_all(m, eps, mu, sd, "if" if k == "iforest" else "net") for k, m in nets.items()}
    return [episode_series(ep, {k: probs[k][i] for k in probs}, mu, sd, **kw) for i, ep in enumerate(eps)], probs


def window_prauc(nets, eps, mu, sd, probs, H=60):
    out = {}
    for k in nets:
        ys, ps = [], []
        for i, ep in enumerate(eps):
            _, y, t = M.windows(ep, H, mu, sd)
            ys.append(y); ps.append(probs[k][i][t])
        out[k] = float(average_precision_score(np.concatenate(ys), np.concatenate(ps)))
    return out


def run_seed(seed, n_val=300, n_test=500):
    nets, mu, sd, nwin, ttrain = train_all(seed)
    val = sim.make_dataset(n_val, 1000 * seed + 2); test = sim.make_dataset(n_test, 1000 * seed + 3)
    Sv, _ = build(nets, mu, sd, val); St, probs = build(nets, mu, sd, test)
    R = dict(seed=seed, n_train_windows=nwin, train_time_s=ttrain,
             prauc=window_prauc(nets, test, mu, sd, probs))
    # E1: every predictor raw, and Neuro-Sem4EDA on every backbone
    for m in nets:
        tr = pick_tau(val, Sv, m, "raw"); R[f"{m}_raw"] = eval_method(test, St, m, tr, "raw"); R[f"{m}_raw"]["tau"] = tr
        R[f"{m}_ns_sameTau"] = eval_method(test, St, m, tr, "ns"); R[f"{m}_ns_sameTau"]["tau"] = tr
        tn = pick_tau(val, Sv, m, "ns"); R[f"{m}_ns"] = eval_method(test, St, m, tn, "ns"); R[f"{m}_ns"]["tau"] = tn
    sr = soft_rules(test); R["soft_rules"] = score(test, [a[0] for a in sr]); R["soft_rules"]["alerts"] = sr
    # hard-threshold Sem4EDA: fires at the failure itself -> no early warning by construction
    R["hard_rules"] = dict(P=1.0, R=0.0, F1=0.0, EDLT_mean=0.0, note="detects at failure time only")
    # E2: tau sweep (test) for LSTM raw vs NS
    R["sweep"] = {mode: [{k: v for k, v in eval_method(test, St, "lstm", t, mode).items()
                          if k in ("P", "R", "F1", "EDLT_mean", "EDLT_med", "FP", "TP")} | {"tau": float(t)}
                         for t in TAUS] for mode in ("raw", "ns")}
    # E3: root-cause accuracy for TPs
    rc = {}
    gt = [ep["cause"] for ep in test]
    ns = R["lstm_ns"]; rc["neuro_sem4eda"] = [(gt[i], ns["alerts"][i][1]) for i in ns["tp_idx"]]
    raw = R["lstm_raw"]
    att = []
    for i in raw["tp_idx"]:
        ta = raw["alerts"][i][0]
        Xw = ((test[i]["X"][ta - M.WIN + 1: ta + 1] - mu) / sd).astype(np.float32)
        att.append((gt[i], M.attribution_cause(nets["lstm"], Xw)[0]))
    rc["lstm_attribution"] = att
    sr_tp = R["soft_rules"]["tp_idx"]; rc["soft_rules"] = [(gt[i], sr[i][1]) for i in sr_tp]
    # Policy B: forward everything the LSTM raises, label as explained/unexplained
    pb = []
    for i in raw["tp_idx"]:
        ta = raw["alerts"][i][0]; c = St[i]["causes"][ta]; pb.append((gt[i], c if c else "UNEXPLAINED"))
    rc["policyB"] = pb
    fp_b = [i for i, (ep, a) in enumerate(zip(test, raw["alerts"])) if a[0] is not None and (ep["tf"] is None or a[0] < ep["t0"])]
    R["policyB_fp_flagged_unexplained"] = float(np.mean([St[i]["causes"][raw["alerts"][i][0]] == "" for i in fp_b])) if fp_b else 0.0
    R["rc"] = rc
    # E4a/b: KG incompleteness and stale/noisy EDA facts (no retraining needed)
    rng = np.random.default_rng(seed)
    tn = R["lstm_ns"]["tau"]; abl = {}
    for p in (0.0, 0.1, 0.2, 0.3, 0.5):
        drops = [tuple(rng.choice(["share", "wns"], 1)) if rng.random() < p else () for _ in test]
        S2 = [dict(s, causes=kg.rules_numpy(s["flags"], ep["block"], d)) for s, ep, d in zip(St, test, drops)]
        e = eval_method(test, S2, "lstm", tn, "ns")
        abl[f"drop_{p}"] = {k: e[k] for k in ("P", "R", "F1", "EDLT_mean")}
    for s_ in (0.0, 0.05, 0.1, 0.2):
        def noisy(b, s_=s_):  # stale / inaccurate EDA reports: relative error on utilisation, abs on WNS
            return dict(b, dsp=b["dsp"] * (1 + rng.normal(0, s_)), lut=b["lut"] * (1 + rng.normal(0, s_)),
                        wns0=b["wns0"] + rng.normal(0, 2 * s_))
        S2 = [dict(s, causes=kg.rules_numpy(s["flags"], noisy(ep["block"]))) for s, ep in zip(St, test)]
        e = eval_method(test, S2, "lstm", tn, "ns")
        abl[f"noise_{s_}"] = {k: e[k] for k in ("P", "R", "F1", "EDLT_mean")}
    R["kg_ablation"] = abl
    # strip heavy fields
    for k, v in R.items():
        if isinstance(v, dict) and "alerts" in v: v.pop("alerts"); v.pop("tp_idx", None)
    pickle.dump(dict(test=test, St=St, mu=mu, sd=sd, nets=nets), open(f"out/cache_seed{seed}.pkl", "wb"))
    return R


if __name__ == "__main__":
    import os; os.makedirs("out", exist_ok=True)
    seeds = [int(s) for s in sys.argv[1:]] or [0]
    for s in seeds:
        t = time.time(); R = run_seed(s)
        json.dump(R, open(f"out/seed{s}.json", "w"), default=float)
        print(f"seed {s} done in {time.time()-t:.0f}s | LSTM F1 {R['lstm_raw']['F1']:.3f} "
              f"NS F1 {R['lstm_ns']['F1']:.3f} EDLT {R['lstm_raw']['EDLT_mean']:.1f}/{R['lstm_ns']['EDLT_mean']:.1f}", flush=True)

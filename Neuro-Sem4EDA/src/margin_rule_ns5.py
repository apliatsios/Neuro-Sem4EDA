"""Margin-aware confirmation rule NS5 (R5 in kg.py). An alert explained by NS1-NS4 is confirmed only if a thermal or
current limit is projected to be reached within MARGIN_H minutes (droop alerts are exempt, since NS5 has
no voltage/timing margin model). Paired comparison with the strict rule base in the same re-run."""
import json, time
import numpy as np
import kg, run, sim


def alert_r5(s, tau, ttl):
    p = s["probs"]["lstm"]; r = 0
    for t in range(s["n"]):
        r = r + 1 if p[t] > tau else 0
        c = s["causes"][t]
        if r >= run.DEB and c != "" and (c == "DROOP_TIMING" or ttl[t] <= kg.MARGIN_H):
            return t, c
    return None, None


def eval_r5(eps, S, T, tau):
    res = [alert_r5(s, tau, t) for s, t in zip(S, T)]
    sc = run.score(eps, [r[0] for r in res]); sc["alerts"] = res
    return sc


def run_seed(seed):
    t0 = time.time()
    nets, mu, sd, _, _ = run.train_all(seed, which=("lstm",))
    val = sim.make_dataset(300, 1000 * seed + 2); test = sim.make_dataset(500, 1000 * seed + 3)
    Sv, _ = run.build(nets, mu, sd, val); St, _ = run.build(nets, mu, sd, test)
    Tv = [kg.margin_ttl_all(e["X"], e["block"])[0] for e in val]
    Tt = [kg.margin_ttl_all(e["X"], e["block"])[0] for e in test]
    out = dict(seed=seed)
    tau_s = run.pick_tau(val, Sv, "lstm", "ns")
    tau_m = float(max(run.TAUS, key=lambda t: (eval_r5(val, Sv, Tv, t)["F1"], -t)))
    for name, ev in (("strict", run.eval_method(test, St, "lstm", tau_s, "ns")), ("r5", eval_r5(test, St, Tt, tau_m)),
                     ("r5_sameTau", eval_r5(test, St, Tt, tau_s))):
        tp = ev["tp_idx"]
        fps = [i for i, (ep, a) in enumerate(zip(test, ev["alerts"])) if a[0] is not None and ep["tf"] is None]
        near = sum(test[i]["scen"] in ("thermal", "droop", "overload", "cooling") for i in fps)
        ttl_err = [abs(Tt[i][ev["alerts"][i][0]] - (test[i]["tf"] - ev["alerts"][i][0])) for i in tp
                   if test[i]["fail_mode"] in ("T", "I") and Tt[i][ev["alerts"][i][0]] < 1e8]
        out[name] = dict(P=ev["P"], R=ev["R"], F1=ev["F1"], EDLT=ev["EDLT_mean"], FP=ev["FP"], near_miss_FP=near,
                         rc=float(np.mean([test[i]["cause"] == ev["alerts"][i][1] for i in tp])) if tp else 0,
                         ttl_mae=float(np.median(ttl_err)) if ttl_err else None,
                         tau=tau_s if name != "r5" else tau_m)
    print(f"seed {seed} {time.time()-t0:.0f}s", {k: round(out[k]['F1'], 3) for k in ("strict", "r5", "r5_sameTau")},
          {k: out[k]['FP'] for k in ("strict", "r5", "r5_sameTau")}, flush=True)
    return out


if __name__ == "__main__":
    json.dump([run_seed(s) for s in (1, 2, 3, 4, 5)], open("out/e7.json", "w"), default=float)

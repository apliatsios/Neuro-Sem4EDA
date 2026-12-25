"""Robustness to sensor noise and to the prediction horizon H (LSTM backbone, retrained)."""
import json, sys
import numpy as np
import run, sim

configs = [("noise", 2.0, 60), ("noise", 3.0, 60), ("horizon", 1.0, 30), ("horizon", 1.0, 90)]
out = {}
for seed in (1, 2, 3):
    for kind, noise, H in configs:
        nets, mu, sd, _, _ = run.train_all(seed, H=H, noise=noise, which=("lstm",))
        val = sim.make_dataset(300, 1000 * seed + 2, noise); test = sim.make_dataset(500, 1000 * seed + 3, noise)
        Sv, _ = run.build(nets, mu, sd, val); St, probs = run.build(nets, mu, sd, test)
        r = {}
        for mode in ("raw", "ns"):
            tau = run.pick_tau(val, Sv, "lstm", mode)
            e = run.eval_method(test, St, "lstm", tau, mode)
            r[mode] = {k: e[k] for k in ("P", "R", "F1", "EDLT_mean")} | {"tau": tau}
            if mode == "ns":
                r[mode]["rc_acc"] = float(np.mean([test[i]["cause"] == e["alerts"][i][1] for i in e["tp_idx"]]))
        r["prauc"] = run.window_prauc(nets, test, mu, sd, probs, H)["lstm"]
        out[f"{kind}_{noise}_{H}_seed{seed}"] = r
        print(kind, noise, H, seed, {m: round(r[m]["F1"], 3) for m in ("raw", "ns")}, flush=True)
json.dump(out, open("out/e4_retrain.json", "w"), default=float)

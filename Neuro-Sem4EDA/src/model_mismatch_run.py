"""Model-mismatch experiment (configuration E3): retrain the LSTM on telemetry from the perturbed simulator and
evaluate the unchanged rules. Usage: MM=0.5 MM_PARTS=power,leak,tau,gv python ns.py model_mismatch model_mismatch_run <tag>"""
import sys, os, json
import numpy as np
import torch
torch.set_num_threads(1)
import run, sim
CL = ["THERMAL_DSP", "DROOP_TIMING", "OVERLOAD_LUT", "NON_DESIGN"]
tag = sys.argv[1]; out = []
for s in [int(x) for x in os.environ.get("SEEDS", "1,2,3,4,5").split(",")]:
    nets, mu, sd, _, _ = run.train_all(s, which=("lstm",))
    val = sim.make_dataset(300, 1000 * s + 2); test = sim.make_dataset(500, 1000 * s + 3)
    Sv, _ = run.build(nets, mu, sd, val); St, _ = run.build(nets, mu, sd, test)
    rec = {"seed": s}
    for mode in ("raw", "ns"):
        tau = run.pick_tau(val, Sv, "lstm", mode); sc = run.eval_method(test, St, "lstm", tau, mode)
        rec[mode] = dict(tau=tau, F1=sc["F1"], P=sc["P"], R=sc["R"], FP=sc["FP"], EDLT=sc["EDLT_mean"])
        if mode == "ns":
            pairs = [(test[i]["cause"], sc["alerts"][i][1]) for i in sc["tp_idx"]]
            rec["rc_acc"] = float(np.mean([a == b for a, b in pairs])) if pairs else 0.0
            rec["per_class"] = {c: [sum(e["cause"] == c for e in test), sum(test[i]["cause"] == c for i in sc["tp_idx"]),
                                    sum(a == b == c for a, b in pairs)] for c in CL}
    same = run.eval_method(test, St, "lstm", rec["raw"]["tau"], "ns")
    rec["fp_red_sameTau"] = 1 - same["FP"] / max(rec["raw"]["FP"], 1)
    rec["n_fail"] = sum(e["tf"] is not None for e in test)
    out.append(rec)
    print(tag, s, round(rec["raw"]["F1"], 3), round(rec["ns"]["F1"], 3), round(rec["rc_acc"], 3), flush=True)
json.dump(dict(MM=sim.MM, parts=sorted(sim.MM_PARTS), runs=out), open(f"out/mm_{tag}_{os.environ.get('SEEDS', 'all').replace(',', '')}.json", "w"), indent=1)

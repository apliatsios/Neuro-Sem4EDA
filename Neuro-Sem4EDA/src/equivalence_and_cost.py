"""Bridge correctness and cost (Section VI, Computational Cost): (a) equivalence of the real RDFLib/SPARQL bridge with the vectorised mirror on full test streams,
(b) bridge latency vs. KG size, (c) LSTM inference cost."""
import json, pickle, time
import numpy as np
import torch
import kg, run, sim, models as M

torch.set_num_threads(1)
res = {}

# (a) streaming equivalence on seed-1 test set, LSTM backbone, tau chosen for NS
R = json.load(open("out/seed1.json")); tau = R["lstm_ns"]["tau"]
C = pickle.load(open("out/cache_seed1.pkl", "rb")); test, St = C["test"], C["St"]
K = kg.KnowledgeGraph()
for i, ep in enumerate(test): K.add_block(f"S{i}", f"Block{i}", ep["block"])
agree_t = agree_c = n_q = 0; lat = []; example = None
for i, (ep, s) in enumerate(zip(test, St)):
    p = s["probs"]["lstm"]; run_ = 0; t_sp = c_sp = None
    for t in range(s["n"]):
        run_ = run_ + 1 if p[t] > tau else 0
        if run_ >= run.DEB:
            fl = {k: bool(v[t]) for k, v in s["flags"].items()}
            t1 = time.perf_counter(); cause, text = K.bridge(f"S{i}", p[t], fl); lat.append(time.perf_counter() - t1); n_q += 1
            if cause is not None:
                t_sp, c_sp = t, cause
                if example is None and ep["cause"] == cause == "THERMAL_DSP": example = dict(t=t, tf=ep["tf"], text=text, p=float(p[t]))
                break
    t_np, c_np = run.alert(s, "lstm", tau, "ns")
    agree_t += t_sp == t_np; agree_c += c_sp == c_np
res["equivalence"] = dict(episodes=len(test), same_alert_time=agree_t / len(test), same_cause=agree_c / len(test),
                          bridge_calls=n_q, triples_after=len(K.g), lat_ms_median=1e3 * float(np.median(lat)),
                          lat_ms_p95=1e3 * float(np.percentile(lat, 95)), example=example)
print(res["equivalence"], flush=True)

# (b) bridge latency vs KG size (each block also carries 5 historical alerts)
rng = np.random.default_rng(0); scal = []
fl = dict(RisingTemperature=True, FallingVoltage=False, RisingCurrent=True, AmbientDriven=False, PowerDriven=True)
for N in (10, 100, 1000, 10000):
    K = kg.KnowledgeGraph()
    for i in range(N): K.add_block(f"S{i}", f"Block{i}", sim.sample_block(rng))
    if True:  # bulk-insert alert history
        for i in range(N):
            for j in range(5):
                a = kg.SEM[f"hist_{i}_{j}"]; K.g.add((a, kg.RDF.type, kg.SEM.PredictiveAlert))
                K.g.add((kg.SEM[f"sensor_S{i}"], kg.SEM.hasPredictedFault, a)); K.g.add((a, kg.SEM.observedTrend, kg.SEM.RisingTemperature))
    L = []
    for _ in range(200):
        i = int(rng.integers(N)); t1 = time.perf_counter(); K.bridge(f"S{i}", 0.9, fl); L.append(time.perf_counter() - t1)
    scal.append(dict(blocks=N, triples=len(K.g), lat_ms_median=1e3 * float(np.median(L)), lat_ms_p95=1e3 * float(np.percentile(L, 95))))
    print(scal[-1], flush=True)
res["scalability"] = scal

# (c) LSTM cost
net = C["nets"]["lstm"]
x1 = torch.zeros(1, M.WIN, 4); xb = torch.zeros(1000, M.WIN, 4)
with torch.no_grad():
    for _ in range(20): net(x1)
    t1 = time.perf_counter(); [net(x1) for _ in range(500)]; single = (time.perf_counter() - t1) / 500
    t1 = time.perf_counter(); net(xb); batch = (time.perf_counter() - t1) / 1000
res["lstm"] = dict(params=sum(p.numel() for p in net.parameters()), single_window_ms=1e3 * single,
                   batched_per_window_us=1e6 * batch)
print(res["lstm"])
json.dump(res, open("out/e5.json", "w"), default=float, indent=1)

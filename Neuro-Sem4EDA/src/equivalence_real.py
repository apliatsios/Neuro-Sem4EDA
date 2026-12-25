"""Streaming check on hybrid seed-1 test episodes: SPARQL bridge vs vectorized rules (real design facts)."""
import pickle, numpy as np, kg
C = pickle.load(open("out/cache_seed1.pkl", "rb")); test, St = C["test"], C["St"]
rng = np.random.default_rng(0); n = agree = 0
for i, (ep, s) in enumerate(zip(test, St)):
    K = kg.KnowledgeGraph(); sid = f"s{i}"; K.add_block(sid, f"blk{i}", ep["block"])
    ts = [t for t in range(kg.TREND_W, s["n"]) if any(s["flags"][k][t] for k in s["flags"])]
    for t in rng.permutation(ts)[:4]:
        c, _ = K.bridge(sid, 0.9, {k: bool(v[t]) for k, v in s["flags"].items()})
        n += 1; agree += (c or "") == s["causes"][t]
print(f"{agree}/{n} bridge calls agree ({100*agree/n:.1f}%)")

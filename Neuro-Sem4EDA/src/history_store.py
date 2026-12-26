"""Persistent diagnosis history: run the test episodes of one seed through the SPARQL bridge and append
every decision (alert, trends, diagnosis, block facts, timestamps) and every confirmed failure to an
Oxigraph store on disk. Reports the cost of persisting and answers example history queries.

Usage:  python ns.py <config> history_store [seed]      (default seed 1)
Writes out/history_seed<k>/ (the store) and out/history_seed<k>.json (measurements and query results).
Uses the models cached by run.py if present, otherwise retrains the LSTM.
"""
import os, sys, json, time, shutil, pickle
import numpy as np
import run, sim, kg
from history import DiagnosisHistory, SEM

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1


def dir_size(path):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)


def main():
    val = sim.make_dataset(300, 1000 * SEED + 2)
    if os.path.exists(f"out/cache_seed{SEED}.pkl"):
        C = pickle.load(open(f"out/cache_seed{SEED}.pkl", "rb"))
        Sv, _ = run.build({"lstm": C["nets"]["lstm"]}, C["mu"], C["sd"], val)
        test, St = C["test"], C["St"]
    else:
        nets, mu, sd, _, _ = run.train_all(SEED, which=("lstm",))
        test = sim.make_dataset(500, 1000 * SEED + 3)
        Sv, _ = run.build(nets, mu, sd, val); St, _ = run.build(nets, mu, sd, test)
    tau = run.pick_tau(val, Sv, "lstm", "ns")

    path = f"out/history_seed{SEED}"
    shutil.rmtree(path, ignore_errors=True)
    H = DiagnosisHistory(path)
    t_reason, t_persist, n_dec, mismatch = [], [], 0, 0
    diag_of = {}                                  # episode -> diagnosis IRI (for later confirmation)
    for i, (ep, s) in enumerate(zip(test, St)):
        blk, sid = f"block_s{SEED}_ep{i:03d}", f"S{SEED}_{i:03d}"
        t_ns, c_ns = run.alert(s, "lstm", tau, "ns")
        t_raw, _ = run.alert(s, "lstm", tau, "raw")
        decisions = []
        if t_raw is not None and (t_ns is None or t_raw < t_ns):
            decisions.append((t_raw, "Withheld"))       # first alarm the rules could not explain
        if t_ns is not None:
            decisions.append((t_ns, "Diagnosed"))
        for t, status in decisions:
            K = kg.KnowledgeGraph()
            K.add_block(sid, blk, ep["block"])
            flags = {k: bool(v[t]) for k, v in s["flags"].items()}
            t1 = time.perf_counter()
            cause, _ = K.bridge(sid, float(s["probs"]["lstm"][t]), flags)
            t_reason.append(time.perf_counter() - t1)
            if status == "Diagnosed" and cause != c_ns: mismatch += 1
            if status == "Withheld" and cause is not None: mismatch += 1
            alert = next(K.g.subjects(kg.RDF.type, kg.SEM.PredictiveAlert))
            t1 = time.perf_counter()
            H.record_reasoning(K.g, alert, blk, H.time(i, t), status)
            H.flush()
            t_persist.append(time.perf_counter() - t1)
            n_dec += 1
            if status == "Diagnosed":
                diag_of[i] = next(K.g.objects(alert, kg.SEM.hasDiagnosis))
        if ep["tf"] is not None:                         # failure confirmed afterwards
            true_cls = kg.FAULT_CLASS[ep["cause"]]
            d = diag_of.get(i) if (t_ns is not None and t_ns >= ep["t0"]) else None
            correct = None
            if d is not None:
                correct = (c_ns == ep["cause"])
            H.record_failure(f"failure_s{SEED}_ep{i:03d}", blk, H.time(i, ep["tf"]), ep["fail_mode"],
                             true_cls, d, correct)
    H.flush()

    # ---- example history queries -------------------------------------------------------------------
    q_acc = H.query("""
      SELECT ?cause (COUNT(?d) AS ?n) (SUM(IF(?ok, 1, 0)) AS ?correct) WHERE {
        ?d a sem:Diagnosis ; sem:confirmedBy ?f ; sem:isCorrect ?ok .
        ?f sem:hasConfirmedCause ?cause .
      } GROUP BY ?cause ORDER BY ?cause""")
    q_lead = H.query("""
      SELECT ?ta ?tf WHERE {
        ?a sem:hasDiagnosis ?d ; sosa:resultTime ?ta .
        ?d sem:confirmedBy ?f . ?f sosa:resultTime ?tf .
      }""")
    q_missed = H.query("""
      SELECT ?mode (COUNT(?f) AS ?n) WHERE {
        ?f a sem:FailureEvent ; sem:hasFailureMode ?mode .
        FILTER NOT EXISTS { ?d sem:confirmedBy ?f }
      } GROUP BY ?mode ORDER BY ?mode""")
    q_withheld = H.query("""
      SELECT (COUNT(?a) AS ?n) WHERE {
        ?a sem:hasStatus sem:Withheld ; sem:aboutComponent ?b .
        FILTER NOT EXISTS { ?f a sem:FailureEvent ; sem:aboutComponent ?b }
      }""")
    val_ = lambda x: x.value
    acc = {val_(r["cause"]).split("#")[-1]: [int(val_(r["n"])), int(val_(r["correct"]))] for r in q_acc}
    import datetime as dt
    fmt = "%Y-%m-%dT%H:%M:%S"
    leads = [(dt.datetime.strptime(val_(r["tf"]), fmt) - dt.datetime.strptime(val_(r["ta"]), fmt)).total_seconds() / 60
             for r in q_lead]
    missed = {val_(r["mode"]): int(val_(r["n"])) for r in q_missed}
    withheld_no_failure = int(val_(q_withheld[0]["n"]))

    # cross-check against the in-memory evaluation of run.py
    sc = run.eval_method(test, St, "lstm", tau, "ns")
    rc_mem = [sc["alerts"][i][1] == test[i]["cause"] for i in sc["tp_idx"]]
    n_d = sum(v[0] for v in acc.values()); n_ok = sum(v[1] for v in acc.values())
    t_q = time.perf_counter(); H.query("SELECT (COUNT(*) AS ?n) WHERE { ?d a sem:Diagnosis }"); t_q = time.perf_counter() - t_q

    out = dict(seed=SEED, tau=tau, decisions=n_dec, sparql_vs_vectorized_mismatches=mismatch,
               triples=len(H), store_bytes=dir_size(path),
               reason_ms_median=1e3 * float(np.median(t_reason)), persist_ms_median=1e3 * float(np.median(t_persist)),
               persist_ms_p95=1e3 * float(np.percentile(t_persist, 95)),
               rc_accuracy_from_store=n_ok / max(n_d, 1), rc_accuracy_in_memory=float(np.mean(rc_mem)),
               detected_from_store=n_d, detected_in_memory=len(rc_mem),
               lead_min_mean_from_store=float(np.mean(leads)), edlt_in_memory=sc["EDLT_mean"],
               accuracy_by_confirmed_cause=acc, missed_failures_by_mode=missed,
               withheld_alerts_without_failure=withheld_no_failure, count_query_ms=1e3 * t_q)
    json.dump(out, open(f"out/history_seed{SEED}.json", "w"), indent=1)
    for k, v in out.items(): print(f"{k}: {v}")


if __name__ == "__main__":
    main()

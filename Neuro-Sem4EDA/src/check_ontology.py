"""Check the ontology (ontology/neuro-sem4eda.ttl) against the data the code produces.

1. Parses the ontology and counts classes, properties and individuals.
2. Builds the knowledge graph and diagnosis history for test episodes of the current configuration
   (using the same calls as history_store.py) and checks that every class and property they use is
   declared in the ontology.
3. Checks OWL 2 DL consistency of ontology + data with the HermiT reasoner (owlready2; needs Java),
   if available.

Usage:  python ns.py <config> check_ontology [n_episodes]     (default 40)
"""
import os, sys, tempfile
import numpy as np
import rdflib
from rdflib import RDF, RDFS, OWL
import run, sim, kg
from history import DiagnosisHistory

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ONTO = os.path.join(ROOT, "ontology", "neuro-sem4eda.ttl")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
EXTERNAL = ("http://www.w3.org/1999/02/22-rdf-syntax-ns#", "http://www.w3.org/2000/01/rdf-schema#",
            "http://www.w3.org/2002/07/owl#")


def main():
    O = rdflib.Graph().parse(ONTO)
    cls = {s for s in O.subjects(RDF.type, OWL.Class) if isinstance(s, rdflib.URIRef)}
    op = set(O.subjects(RDF.type, OWL.ObjectProperty)); dp = set(O.subjects(RDF.type, OWL.DatatypeProperty))
    ind = set(O.subjects(RDF.type, OWL.NamedIndividual))
    own = lambda xs: {x for x in xs if str(x).startswith(kg.SEM)}
    print(f"ontology: {len(O)} triples, {len(own(cls))} classes, {len(own(op))} object properties, "
          f"{len(own(dp))} data properties, {len(own(ind))} named individuals")

    # data produced by the code: bridge reasoning + history records for N episodes
    eps = sim.make_dataset(N, 4242)
    D = rdflib.Graph()
    tmp = tempfile.mkdtemp()
    H = DiagnosisHistory(os.path.join(tmp, "store"))
    for i, ep in enumerate(eps):
        n = ep["tf"] if ep["tf"] is not None else sim.EP_LEN
        fl = kg.trend_flags(kg.slopes_all(ep["X"])[:n])
        K = kg.KnowledgeGraph(); sid, blk = f"S{i}", f"blk{i}"
        K.add_block(sid, blk, ep["block"])
        t = n - 1
        cause, _ = K.bridge(sid, 0.9, {k: bool(v[t]) for k, v in fl.items()})
        alert = next(K.g.subjects(RDF.type, kg.SEM.PredictiveAlert))
        H.record_reasoning(K.g, alert, blk, H.time(i, t), "Diagnosed" if cause else "Withheld")
        if ep["tf"] is not None:
            d = next(K.g.objects(alert, kg.SEM.hasDiagnosis), None)
            H.record_failure(f"failure{i}", blk, H.time(i, ep["tf"]), ep["fail_mode"],
                             kg.FAULT_CLASS[ep["cause"]], d, None if d is None else cause == ep["cause"])
    nt = H.store.dump(format=__import__("pyoxigraph").RdfFormat.N_TRIPLES, from_graph=__import__("pyoxigraph").DefaultGraph())
    D.parse(data=nt.decode() if isinstance(nt, bytes) else nt, format="nt")
    print(f"data: {len(D)} triples from {N} episodes")

    used_p = {p for _, p, _ in D} | {p for _, p, _ in kg.KnowledgeGraph().g}
    used_c = {o for _, o in D.subject_objects(RDF.type)}
    missing_p = sorted(str(p) for p in used_p if p not in op | dp and not str(p).startswith(EXTERNAL))
    missing_c = sorted(str(c) for c in used_c if c not in cls | ind and not str(c).startswith(EXTERNAL))
    print("undeclared properties:", missing_p or "none")
    print("undeclared classes:", missing_c or "none")

    try:
        import owlready2
    except ImportError:
        print("owlready2 not installed: consistency check skipped"); return
    M = O + D
    path = os.path.join(tmp, "all.owl"); M.serialize(path, format="xml")
    world = owlready2.World(); onto = world.get_ontology("file://" + path).load()
    try:
        with onto:
            owlready2.sync_reasoner_hermit(world, infer_property_values=False, debug=0)
        print("HermiT: ontology + data consistent")
    except owlready2.OwlReadyInconsistentOntologyError:
        print("HermiT: INCONSISTENT"); sys.exit(1)
    except Exception as e:   # e.g., Java not available
        print("HermiT not run:", type(e).__name__, str(e)[:200])


if __name__ == "__main__":
    main()

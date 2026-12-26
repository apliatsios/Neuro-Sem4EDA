"""Persistent diagnosis history in an RDF graph database (Oxigraph).

The bridge reasons over a working graph (kg.KnowledgeGraph). After each decision, the alert, its trends,
the diagnosis (if any) and the block's design facts are appended to a persistent store, with timestamps.
When a failure is later confirmed (by an engineer or, in simulation, by the ground truth), a FailureEvent
is recorded and linked to the diagnosis with the confirmed cause and whether the diagnosis was correct.
The store is queried with SPARQL 1.1; the same data and queries also work on Apache Jena Fuseki.
"""
import datetime as dt
import pyoxigraph as ox
from rdflib import URIRef, Literal as RLiteral, BNode

SEM = "http://example.org/sem4eda#"
SOSA = "http://www.w3.org/ns/sosa/"
PROV = "http://www.w3.org/ns/prov#"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
XSD = "http://www.w3.org/2001/XMLSchema#"
PREFIXES = (f"PREFIX sem: <{SEM}>\nPREFIX sosa: <{SOSA}>\nPREFIX prov: <{PROV}>\n"
            f"PREFIX xsd: <{XSD}>\nPREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>\n")


def _n(iri):
    return ox.NamedNode(iri)


def _lit(v):
    if isinstance(v, bool):
        return ox.Literal("true" if v else "false", datatype=_n(XSD + "boolean"))
    if isinstance(v, int):
        return ox.Literal(str(v), datatype=_n(XSD + "integer"))
    if isinstance(v, float):
        return ox.Literal(repr(v), datatype=_n(XSD + "double"))
    if isinstance(v, dt.datetime):
        return ox.Literal(v.strftime("%Y-%m-%dT%H:%M:%S"), datatype=_n(XSD + "dateTime"))
    return ox.Literal(str(v))


def _term(t):
    """rdflib term -> pyoxigraph term"""
    if isinstance(t, URIRef):
        return _n(str(t))
    if isinstance(t, RLiteral):
        return ox.Literal(str(t), datatype=_n(str(t.datatype))) if t.datatype else ox.Literal(str(t))
    if isinstance(t, BNode):
        return ox.BlankNode(str(t))
    raise TypeError(type(t))


class DiagnosisHistory:
    """Append-only history of alerts, diagnoses and confirmed failures in an Oxigraph store on disk."""

    def __init__(self, path, t0=dt.datetime(2026, 1, 1)):
        self.store = ox.Store(path)
        self.t0 = t0

    def time(self, day, minute):
        """Timestamp of minute `minute` of operating day `day` (simulated clock)."""
        return self.t0 + dt.timedelta(days=day, minutes=minute)

    def add(self, triples):
        self.store.extend([ox.Quad(s, p, o) for s, p, o in triples])

    def record_reasoning(self, kg_graph, alert, block, when, status):
        """Copy the working graph's assertions about this decision (alert, trends, diagnosis, block facts)
        and add the timestamp, the affected block and the decision status (Diagnosed or Withheld)."""
        q = []
        for s, p, o in kg_graph:
            if str(p) == "http://www.w3.org/2000/01/rdf-schema#subClassOf":
                continue                                   # ontology axioms are stored once
            q.append((_term(s), _term(p), _term(o)))
        a = _n(str(alert))
        q += [(a, _n(SOSA + "resultTime"), _lit(when)),
              (a, _n(SEM + "aboutComponent"), _n(SEM + block)),
              (a, _n(SEM + "hasStatus"), _n(SEM + status))]
        for d in kg_graph.objects(alert, URIRef(SEM + "hasDiagnosis")):
            q += [(_n(str(d)), _n(PROV + "wasDerivedFrom"), a),
                  (_n(str(d)), _n(PROV + "generatedAtTime"), _lit(when)),
                  (_n(str(d)), _n(SEM + "aboutComponent"), _n(SEM + block))]
        self.add(q)

    def record_failure(self, fid, block, when, mode, confirmed_class, diagnosis=None, correct=None):
        """A confirmed failure, its cause (post-mortem or engineer feedback) and the diagnosis it confirms."""
        f = _n(SEM + fid)
        q = [(f, _n(RDF_TYPE), _n(SEM + "FailureEvent")),
             (f, _n(SEM + "aboutComponent"), _n(SEM + block)),
             (f, _n(SOSA + "resultTime"), _lit(when)),
             (f, _n(SEM + "hasFailureMode"), _lit(mode)),
             (f, _n(SEM + "hasConfirmedCause"), _n(SEM + confirmed_class))]
        if diagnosis is not None:
            d = _n(str(diagnosis))
            q += [(d, _n(SEM + "confirmedBy"), f), (d, _n(SEM + "isCorrect"), _lit(bool(correct)))]
        self.add(q)

    def query(self, sparql):
        return list(self.store.query(PREFIXES + sparql))

    def flush(self):
        self.store.flush()

    def __len__(self):
        return len(self.store)

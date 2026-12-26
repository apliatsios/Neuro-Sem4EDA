"""
Sem4EDA-style Knowledge Graph (RDFLib) + Neuro-Symbolic Bridge (Algorithm 1, extended).

Extension over the conference version:
  * the bridge asserts not only the alert + confidence, but also a *symbolic abstraction*
    of the recent telemetry window (qualitative trends: RisingTemperature, FallingVoltage,
    RisingCurrent, AmbientDriven) so that SPARQL rules can reason over dynamics + static EDA facts;
  * a rule base with four diagnostic rules (three design-level causes + one non-design thermal rule);
  * ranked root-cause output with an explanation template.
Rules are written a priori from device physics (see paper), not fitted to data.
"""
import uuid
import numpy as np
from rdflib import Graph, Namespace, Literal, RDF, URIRef
from rdflib.namespace import XSD

SEM = Namespace("http://example.org/sem4eda#")

# --- trend abstraction (window of the last TREND_W samples) ---
TREND_W = 20
TH_T, TH_V, TH_I = 0.08, -0.0004, 0.008   # C/min, V/min, A/min
AMB_RATIO = 0.5
MED_K = 5      # median filter (samples) applied before slope estimation
AMB_ACTIVE = 0.1  # C/min: ambient is actively changing (environmental transient)
T_LIMIT = 85.0   # C, maximum operating temperature (device datasheet)
MARGIN_H = 60.0  # min, R5 confirms only if a limit is projected within the prediction horizon
KAPPA = 0.08   # A/C: upper bound of leakage-only dI/dT from the device power model


def slopes(X, t):
    """Least-squares slope of each feature over X[t-TREND_W+1 : t+1]."""
    w = X[max(0, t - TREND_W + 1): t + 1]
    x = np.arange(len(w)) - (len(w) - 1) / 2
    return (x[:, None] * (w - w.mean(0))).sum(0) / (x ** 2).sum()


def slopes_all(X):
    """Vectorised slopes for every t (same as slopes(X,t) for t>=TREND_W-1)."""
    n = len(X); out = np.zeros_like(X)
    x = np.arange(TREND_W) - (TREND_W - 1) / 2; den = (x ** 2).sum()
    from numpy.lib.stride_tricks import sliding_window_view
    from scipy.ndimage import median_filter
    X = median_filter(X, size=(MED_K, 1), mode="nearest")    # spike-robust trend estimation
    win = sliding_window_view(X, TREND_W, axis=0)            # (n-W+1, F, W)
    s = ((win - win.mean(-1, keepdims=True)) * x).sum(-1) / den
    out[TREND_W - 1:] = s
    return out


def trend_flags(sl):
    """sl: (..., 4) slopes [Tamb, Toper, Vin, Iload] -> dict of boolean arrays."""
    rT, rV, rI, ramb = sl[..., 1] > TH_T, sl[..., 2] < TH_V, sl[..., 3] > TH_I, sl[..., 0]
    amb = rT & ((ramb > AMB_RATIO * sl[..., 1]) | (np.abs(ramb) > AMB_ACTIVE))
    pwr = rI & (sl[..., 3] > KAPPA * np.maximum(sl[..., 1], 0))
    return dict(RisingTemperature=rT, FallingVoltage=rV, RisingCurrent=rI, AmbientDriven=amb, PowerDriven=pwr)


# --- rule base (SPARQL). Each branch binds ?cause and a severity ?score used for ranking ---
RULES_SPARQL = """
PREFIX sem: <http://example.org/sem4eda#>
SELECT ?cause ?score ?blk ?share ?slack ?dsp ?lut WHERE {
  ?sensor sem:hasID ?sid ; sem:hasPredictedFault ?alert ; sem:connectedTo ?blk .
  FILTER (?alert = ?a)
  ?blk sem:hasDSPPowerShare ?share ; sem:hasTimingConstraint ?tc .
  ?tc sem:hasSlackValue ?slack .
  OPTIONAL { ?blk sem:hasDSPUtilization ?dsp } OPTIONAL { ?blk sem:hasLUTUtilization ?lut }
  # dynamic (trend) part of each rule; static EDA conditions are applied after the UNION,
  # because SPARQL FILTERs inside a UNION branch cannot see variables bound outside it.
  {  # R1: workload-driven heating
     ?alert sem:observedTrend sem:RisingTemperature , sem:PowerDriven .
     FILTER NOT EXISTS { ?alert sem:observedTrend sem:AmbientDriven }
     BIND ("THERMAL_DSP" AS ?cause)
  } UNION {  # R2: supply droop
     ?alert sem:observedTrend sem:FallingVoltage .
     BIND ("DROOP_TIMING" AS ?cause)
  } UNION {  # R3: workload-driven current rise
     ?alert sem:observedTrend sem:PowerDriven .
     BIND ("OVERLOAD_LUT" AS ?cause)
  } UNION {  # R4: heating explained neither by workload (beyond leakage) nor by ambient
     ?alert sem:observedTrend sem:RisingTemperature .
     FILTER NOT EXISTS { ?alert sem:observedTrend sem:PowerDriven }
     FILTER NOT EXISTS { ?alert sem:observedTrend sem:AmbientDriven }
     BIND ("NON_DESIGN" AS ?cause)
  }
  # static EDA conditions (report_power breakdown, report_timing WNS)
  FILTER ( (?cause = "THERMAL_DSP"  && ?share >= 0.5) ||
           (?cause = "DROOP_TIMING" && ?slack <= 0.65) ||
           (?cause = "OVERLOAD_LUT" && ?share <  0.5) ||
           (?cause = "NON_DESIGN") )
  BIND (IF(?cause = "THERMAL_DSP", 1.0 + ?share,
        IF(?cause = "DROOP_TIMING", 3.0 + (0.65 - ?slack),
        IF(?cause = "OVERLOAD_LUT", 2.0 - ?share, 0.5))) AS ?score)
}
ORDER BY DESC(?score)
"""


# Degradation-tolerant variant: mandatory EDA facts become OPTIONAL. When the power breakdown is missing,
# workload-driven alerts are confirmed with a generic WORKLOAD cause; when WNS is missing, droop is
# confirmed without the margin check. Static conditions are applied only when the fact is bound.
RULES_SPARQL_FB = """
PREFIX sem: <http://example.org/sem4eda#>
SELECT ?c ?score ?blk ?share ?slack ?dsp ?lut WHERE {
  ?sensor sem:hasID ?sid ; sem:hasPredictedFault ?alert ; sem:connectedTo ?blk .
  FILTER (?alert = ?a)
  OPTIONAL { ?blk sem:hasDSPPowerShare ?share }
  OPTIONAL { ?blk sem:hasTimingConstraint ?tc . ?tc sem:hasSlackValue ?slack }
  OPTIONAL { ?blk sem:hasDSPUtilization ?dsp } OPTIONAL { ?blk sem:hasLUTUtilization ?lut }
  {  ?alert sem:observedTrend sem:RisingTemperature , sem:PowerDriven .
     FILTER NOT EXISTS { ?alert sem:observedTrend sem:AmbientDriven }
     BIND ("THERMAL_DSP" AS ?cause)
  } UNION { ?alert sem:observedTrend sem:FallingVoltage . BIND ("DROOP_TIMING" AS ?cause)
  } UNION { ?alert sem:observedTrend sem:PowerDriven . BIND ("OVERLOAD_LUT" AS ?cause)
  } UNION {
     ?alert sem:observedTrend sem:RisingTemperature .
     FILTER NOT EXISTS { ?alert sem:observedTrend sem:PowerDriven }
     FILTER NOT EXISTS { ?alert sem:observedTrend sem:AmbientDriven }
     BIND ("NON_DESIGN" AS ?cause)
  }
  BIND (IF((?cause = "THERMAL_DSP" || ?cause = "OVERLOAD_LUT") && !BOUND(?share), "WORKLOAD", ?cause) AS ?c)
  FILTER ( (?c = "THERMAL_DSP"  && ?share >= 0.5) ||
           (?c = "OVERLOAD_LUT" && ?share <  0.5) ||
           (?c = "DROOP_TIMING" && (!BOUND(?slack) || ?slack <= 0.65)) ||
           (?c = "WORKLOAD") || (?c = "NON_DESIGN") )
  BIND (IF(?c = "THERMAL_DSP", 1.0 + ?share,
        IF(?c = "DROOP_TIMING", IF(BOUND(?slack), 3.0 + (0.65 - ?slack), 2.5),
        IF(?c = "OVERLOAD_LUT", 2.0 - ?share,
        IF(?c = "WORKLOAD", 0.9, 0.5)))) AS ?score)
}
ORDER BY DESC(?score)
"""


# R5 (margin-aware confirmation): projects the time to the nearest thermal or current limit from the
# asserted operating point and trend slopes, using the block's limits stored in the graph.
RULE_R5_SPARQL = """
PREFIX sem: <http://example.org/sem4eda#>
SELECT ?ttl WHERE {
  ?sensor sem:hasPredictedFault ?alert ; sem:connectedTo ?blk .
  FILTER (?alert = ?a)
  ?blk sem:hasMaxCurrent ?imax ; sem:hasMaxSafeTemperature ?tmax .
  ?alert sem:hasOperatingTemperature ?T ; sem:hasCurrentDraw ?I ;
         sem:hasTemperatureSlope ?sT ; sem:hasCurrentSlope ?sI .
  BIND (IF(?sT > 0.000001, (?tmax - ?T) / ?sT, 1.0e9) AS ?ttlT)
  BIND (IF(?sI > 0.000001, (?imax - ?I) / ?sI, 1.0e9) AS ?ttlI)
  BIND (IF(?ttlT < ?ttlI, ?ttlT, ?ttlI) AS ?ttl)
}
"""

DIRECTIVE = {
    "THERMAL_DSP": "Root cause: DSP-driven thermal stress in {blk} (DSP util {dsp:.0f}%, {share:.0%} of dynamic power). "
                   "Recommendation: clock-gate / throttle DSP slices.",
    "DROOP_TIMING": "Root cause: supply droop reducing timing margin in {blk} (WNS {slack:.2f} ns). "
                    "Recommendation: lower clock frequency, inspect regulator.",
    "OVERLOAD_LUT": "Root cause: LUT-logic over-activity in {blk} (LUT util {lut:.0f}%). "
                    "Recommendation: power-gate idle regions, rebalance load.",
    "NON_DESIGN": "Thermal anomaly in {blk} with no design-level cause. Recommendation: inspect cooling.",
    "WORKLOAD": "Workload-driven stress in {blk}; power breakdown unavailable. Recommendation: throttle workload, "
                "regenerate the power report.",
}


def dsp_share(b):
    """DSP fraction of dynamic power, as given by the Vivado report_power per-resource breakdown."""
    return b["dsp"] / (b["dsp"] + 0.6 * b["lut"])


FAULT_CLASS = {"THERMAL_DSP": "ThermalDSPFault", "DROOP_TIMING": "VoltageDroopFault",
               "OVERLOAD_LUT": "LUTOverloadFault", "NON_DESIGN": "CoolingFault", "WORKLOAD": "WorkloadFault"}
ACTION = {"THERMAL_DSP": "ClockGating", "DROOP_TIMING": "FrequencyScaling",
          "OVERLOAD_LUT": "PowerGating", "NON_DESIGN": "CoolingInspection", "WORKLOAD": "WorkloadThrottling"}


SUPER = {"ThermalDSPFault": "ThermalFault", "CoolingFault": "ThermalFault", "VoltageDroopFault": "TimingFault",
         "LUTOverloadFault": "PowerIssue", "WorkloadFault": "Fault"}


class KnowledgeGraph:
    def __init__(self):
        self.g = Graph()
        self.g.bind("sem", SEM)
        from rdflib.namespace import RDFS
        for c, sup in SUPER.items():                       # alignment with Sem4EDA fault classes
            self.g.add((SEM[c], RDFS.subClassOf, SEM[sup]))
        for sup in ("ThermalFault", "TimingFault", "PowerIssue"):
            self.g.add((SEM[sup], RDFS.subClassOf, SEM.Fault))

    def add_block(self, sid, blk_id, b, drop=()):
        """Static EDA facts (as exported from Vivado utilisation / timing reports)."""
        g, blk, sen, tc = self.g, SEM[blk_id], SEM["sensor_" + sid], SEM[blk_id + "_tc"]
        g.add((blk, RDF.type, SEM.FPGABlock))
        if "dsp" not in drop: g.add((blk, SEM.hasDSPUtilization, Literal(float(b["dsp"]), datatype=XSD.double)))
        if "lut" not in drop: g.add((blk, SEM.hasLUTUtilization, Literal(float(b["lut"]), datatype=XSD.double)))
        if "share" not in drop:
            g.add((blk, SEM.hasDSPPowerShare, Literal(float(dsp_share(b)), datatype=XSD.double)))
        g.add((blk, SEM.hasTimingConstraint, tc))
        if "wns" not in drop: g.add((tc, SEM.hasSlackValue, Literal(float(b["wns0"]), datatype=XSD.double)))
        g.add((blk, SEM.hasMaxCurrent, Literal(float(b["imax"]), datatype=XSD.double)))
        g.add((blk, SEM.hasMaxSafeTemperature, Literal(T_LIMIT, datatype=XSD.double)))
        g.add((sen, RDF.type, SEM.Sensor))
        g.add((sen, SEM.hasID, Literal(sid)))
        g.add((sen, SEM.connectedTo, blk))
        # provenance: the three Vivado reports the facts above were taken from
        g.add((SEM.Vivado, RDF.type, SEM.EDA_Tool))
        for suffix, cls in (("utilization", SEM.UtilizationReport), ("timing", SEM.TimingReport),
                            ("power", SEM.PowerReport)):
            rep = SEM[f"{blk_id}_{suffix}_report"]
            g.add((rep, RDF.type, cls))
            g.add((rep, SEM.describes, blk))
            g.add((SEM.Vivado, SEM.generatesReport, rep))

    def bridge(self, sid, p_anom, flags, fallback=False, op=None):
        """Algorithm 1 (extended): assert alert + confidence + trend abstraction, then reason."""
        g = self.g
        alert = SEM["alert_" + uuid.uuid4().hex[:12]]
        g.add((alert, RDF.type, SEM.PredictiveAlert))
        g.add((alert, SEM.hasConfidence, Literal(float(p_anom), datatype=XSD.double)))
        for name, on in flags.items():
            if on:
                g.add((alert, SEM.observedTrend, SEM[name]))
                g.add((SEM[name], RDF.type, SEM.Trend))
        g.add((SEM["sensor_" + sid], SEM.hasPredictedFault, alert))
        self.last_ttl = None
        if op is not None:   # operating point + slopes for R5
            for p_, v in (("hasOperatingTemperature", op["T"]), ("hasCurrentDraw", op["I"]),
                          ("hasTemperatureSlope", op["sT"]), ("hasCurrentSlope", op["sI"])):
                g.add((alert, SEM[p_], Literal(float(v), datatype=XSD.double)))
            q = list(g.query(RULE_R5_SPARQL, initBindings={"a": alert}))
            self.last_ttl = float(q[0].ttl) if q else None
            if self.last_ttl is not None:
                g.add((alert, SEM.timeToFailure, Literal(self.last_ttl, datatype=XSD.double)))
        res = list(g.query(RULES_SPARQL_FB if fallback else RULES_SPARQL,
                           initBindings={"a": alert, "sid": Literal(sid)}))
        if not res:
            return None, "Uncorrelated sub-symbolic anomaly"
        r = res[0]
        cause = str(r.c) if fallback else str(r.cause)
        # assert the diagnosis back into the graph (root-cause fault class + recommended action)
        d = SEM["diag_" + uuid.uuid4().hex[:12]]
        g.add((alert, SEM.hasDiagnosis, d)); g.add((d, RDF.type, SEM.Diagnosis))
        g.add((d, SEM.hasRootCause, SEM[FAULT_CLASS[cause]]))
        g.add((d, SEM.recommends, SEM[ACTION[cause]]))
        return cause, DIRECTIVE[cause].format(blk=str(r.blk).split("#")[-1],
                                               share=float(r.share) if r.share is not None else float("nan"),
                                               dsp=float(r.dsp) if r.dsp is not None else float("nan"),
                                               lut=float(r.lut) if r.lut is not None else float("nan"),
                                               slack=float(r.slack) if r.slack is not None else float("nan"))


def rules_numpy(flags, b, drop=(), fallback=False):
    """Vectorised mirror of RULES_SPARQL (fallback=False) and RULES_SPARQL_FB (fallback=True)."""
    n = len(flags["RisingTemperature"])
    has_sh, has_wns = "share" not in drop, "wns" not in drop
    if not fallback and not (has_sh and has_wns):   # a missing mandatory fact breaks the shared join
        return np.array([""] * n, dtype=object)
    sh = dsp_share(b)
    rT, rV, amb, pw = flags["RisingTemperature"], flags["FallingVoltage"], flags["AmbientDriven"], flags["PowerDriven"]
    if has_sh:
        cand = [("THERMAL_DSP", rT & pw & ~amb & (sh >= 0.5), 1 + sh), ("OVERLOAD_LUT", pw & (sh < 0.5), 2 - sh)]
    else:
        cand = [("WORKLOAD", (rT & pw & ~amb) | pw, 0.9)]
    cand.append(("DROOP_TIMING", rV & ((b["wns0"] <= 0.65) if has_wns else True), (3 + (0.65 - b["wns0"])) if has_wns else 2.5))
    cand.append(("NON_DESIGN", rT & ~pw & ~amb, 0.5))
    out = np.array([""] * n, dtype=object); best = np.full(n, -np.inf)
    for c, m, s_ in cand:
        m = np.broadcast_to(m, (n,))
        upd = m & (s_ > best)
        out[upd] = c; best[upd] = s_
    return out


def margin_ttl_all(X, b):
    """Vectorised mirror of RULE_R5_SPARQL for every t: projected minutes to the nearest limit."""
    from scipy.ndimage import median_filter
    Xf = median_filter(X, size=(MED_K, 1), mode="nearest")
    sl = slopes_all(X)
    T, I, sT, sI = Xf[:, 1], Xf[:, 3], sl[:, 1], sl[:, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        ttlT = np.where(sT > 1e-6, (T_LIMIT - T) / sT, 1e9)
        ttlI = np.where(sI > 1e-6, (b["imax"] - I) / sI, 1e9)
    ttl = np.minimum(ttlT, ttlI); ttl[:TREND_W - 1] = 1e9
    return ttl, dict(T=T, I=I, sT=sT, sI=sI)

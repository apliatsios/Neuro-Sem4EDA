"""
Physics-consistent EDA-IoT telemetry simulator with ground-truth fault injection.

Causal chain modelled per FPGA block (1 sample = 1 minute):
  workload (DSP / LUT activity) -> dynamic power  P_dyn ~ util * activity * V^2
  temperature -> leakage power   P_leak ~ exp(k (T - 25))
  thermal RC:  dT/dt = (T_amb + R_th * P - T) / tau
  timing:      WNS(T, V) = WNS_0 - a_T (T - 25) - a_V (1 - V)      (delay grows with T and with lower V)

Hard failures (what a purely symbolic, threshold-based system can see at occurrence):
  T_oper >= 85 C,  WNS(T,V) < 0 (timing failure),  I_load >= I_max

Scenario classes:
  normal                       - no disturbance
  thermal  (EDA-covered)       - DSP workload ramp            -> root cause THERMAL_DSP
  droop    (EDA-covered)       - supply regulator degradation -> root cause DROOP_TIMING
  overload (EDA-covered)       - LUT-logic activity ramp      -> root cause OVERLOAD_LUT
  cooling  (NOT in the KG)     - heat-sink / fan degradation  -> root cause NON_DESIGN
  decoy                        - transient benign anomalies (ambient bump, sensor glitch,
                                 voltage dip, workload burst) that never lead to failure
Disturbances on robust blocks may not lead to a failure; such episodes are labelled benign.
Ground truth is therefore produced by the physics, not by hand.
"""
import numpy as np

EP_LEN = 240          # minutes per episode
T_MAX = 85.0
A_T, A_V = 0.008, 3.0  # ns/C, ns/V
TAU = 8.0
# ---- model-mismatch experiment: per-block physics that departs from what the rules assume ----
# MM in [0, 1] scales the spread; MM_PARTS selects which parameters are perturbed.
#   power : true DSP/LUT energy weight differs from the 1 : 0.6 ratio behind the rules' s_D (factor 3^{+-MM})
#   leak  : leakage temperature coefficient beta = 0.025 * 2^{+-MM} (rules assume a fixed kappa)
#   tau   : thermal time constant 8 min * 2.5^{+-MM} (trend thresholds were set for 8 min)
#   gv    : slack sensitivity to voltage gamma_V * 2^{+-MM} (guardband no longer exactly 33%)
import os as _os
MM = float(_os.environ.get("MM", "0"))
MM_PARTS = set(_os.environ.get("MM_PARTS", "power,leak,tau,gv").split(","))

SCEN_P = {"normal": .28, "thermal": .17, "droop": .13, "overload": .13, "cooling": .11, "decoy": .18}
CAUSE = {"thermal": "THERMAL_DSP", "droop": "DROOP_TIMING", "overload": "OVERLOAD_LUT", "cooling": "NON_DESIGN"}
CLASSES = ["THERMAL_DSP", "DROOP_TIMING", "OVERLOAD_LUT", "NON_DESIGN"]


# ---------------------------------------------------------------------------
# HYBRID MODE: static design facts come from real Vivado post-implementation
# reports (HLSFactory, Wei et al. 2024; AMD Zynq UltraScale+ xczu9eg, 10 ns clock).
# Each block is N replicas of one real HLS kernel implementation (a common way to fill
# an FPGA with compute units). Real per-implementation values used: LUT and DSP counts,
# WNS, clock period, dynamic and static power. Not available in the reports and still
# sampled: replication fill (capped at 512 replicas), the cooling solution, which is sized
# to the design (R_th chosen so that the nominal junction rise is 22-38 degC, the range
# of the synthetic study), and the rail current rating relative to the nominal current.
# Kernels are split disjointly into train / validation / test pools per seed.
# ---------------------------------------------------------------------------
import os, pandas as pd
LUT_CAP, DSP_CAP = 274080, 2520          # xczu9eg capacities
# CALIBRATED timing model (Salami et al., DSN 2020, measured on three ZCU102 / xczu9eg boards):
# at nominal frequency, timing faults appear only ~33% below the nominal VCCINT (570 vs 850 mV),
# and this minimum safe voltage barely changes between 34 and 52 degC.
G_T, G_V = 0.0005, 1.0                    # weak temperature sensitivity, consistent with the measurements
GUARD = 0.33                              # measured voltage guardband (fraction of nominal)
MARGIN = G_V * GUARD                      # sign-off corner margin: a zero-slack path fails at a 33% droop
_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "hlsfactory_design_space_v2.csv")
if not os.path.exists(_CSV):
    raise FileNotFoundError("HLSFactory data missing: run  python data/fetch_data.py  first")
_D = pd.read_csv(_CSV)
_D = _D[_D["impl__timing__wns"] >= 0].reset_index(drop=True)   # designs failing timing are not deployable
_DES = [dict(kernel=r["name"], suite=r["dataset_name"], lutf=r["impl__utilization__Total LUTs"] / LUT_CAP,
             dspf=r["impl__utilization__DSP Blocks"] / DSP_CAP, wns0=float(r["impl__timing__wns"]),
             tclk=float(r["impl__timing__clock_period"]), pdyn=r["impl__power__dynamic_power"] / 1000.0,
             pstat=r["impl__power__static_power"] / 1000.0) for _, r in _D.iterrows()]
KERNELS = sorted({d["kernel"] for d in _DES})


def kernel_pools(base_seed):
    r = np.random.default_rng(10_000 + base_seed); k = list(KERNELS); r.shuffle(k)
    n = len(k); a, b = int(round(0.55 * n)), int(round(0.70 * n))
    return {1: k[:a], 2: k[a:b], 3: k[b:]}


_POOL = None   # set by make_dataset


def sample_block(rng):
    pool = _POOL if _POOL else KERNELS
    kern = pool[rng.integers(len(pool))]
    cands = [d for d in _DES if d["kernel"] == kern]
    d = cands[rng.integers(len(cands))]
    fill = rng.uniform(0.6, 0.95)
    n_rep = min(512, max(1, int(fill / max(d["lutf"], d["dspf"], 1e-6))))
    u_d, u_l = 100 * n_rep * d["dspf"], 100 * n_rep * d["lutf"]
    share = u_d / (u_d + 0.6 * u_l) if (u_d + u_l) > 0 else 0.0
    pdyn = n_rep * d["pdyn"]; dt_nom = rng.uniform(22, 38)
    z = rng.uniform(-1, 1, 4)      # always drawn, so MM = 0 reproduces the same episodes
    f = lambda i, base, part: base ** (MM * z[i]) if part in MM_PARTS else 1.0
    w_d = f(0, 3.0, "power"); beta = 0.025 * f(1, 2.0, "leak"); tau = TAU * f(2, 2.5, "tau"); gv = G_V * f(3, 2.0, "gv")
    if u_d + u_l > 0: share = u_d * w_d / (u_d * w_d + 0.6 * u_l)
    rth = dt_nom / (pdyn + d["pstat"] * np.exp(beta * dt_nom))
    return dict(dsp=u_d, lut=u_l, wns0=d["wns0"], tclk=d["tclk"], pdyn=pdyn, pstat=d["pstat"],
                share=share, n_rep=n_rep, kernel=kern, suite=d["suite"], beta=beta, tau=tau, gv=gv,
                rth=rth, imax_ratio=rng.uniform(1.6, 2.1))


def _power(b, a_d, a_l, v, temp):
    return b["pdyn"] * (b["share"] * a_d + (1 - b["share"]) * a_l) * v ** 2 + b["pstat"] * np.exp(b["beta"] * (temp - 25))


def simulate_episode(rng, scen=None, noise_mult=1.0):
    if scen is None:
        scen = rng.choice(list(SCEN_P), p=list(SCEN_P.values()))
    b = sample_block(rng)
    t = np.arange(EP_LEN)
    t0 = int(rng.uniform(40, 140))
    s = np.clip(t - t0, 0, None).astype(float)

    tamb = 25 + rng.uniform(-5, 8) + 1.5 * np.sin(2 * np.pi * (t / 600 + rng.uniform()))
    a_dsp = np.ones(EP_LEN); a_lut = np.ones(EP_LEN); v = np.ones(EP_LEN); rth = np.full(EP_LEN, b["rth"])
    glitch = np.zeros(EP_LEN)
    decoy_kind = None
    if scen == "thermal":
        a_dsp = np.minimum(1 + rng.uniform(0.006, 0.02) * s, rng.uniform(1.8, 2.6))
    elif scen == "droop":
        # regulator degradation deep enough to approach the measured guardband
        v = np.maximum(1.0 - rng.uniform(0.003, 0.008) * s, rng.uniform(0.55, 0.80))
    elif scen == "overload":
        a_lut = np.minimum(1 + rng.uniform(0.01, 0.035) * s, rng.uniform(2.0, 3.2))
    elif scen == "cooling":
        rth = b["rth"] * np.minimum(1 + rng.uniform(0.006, 0.02) * s, rng.uniform(1.4, 2.0))
    elif scen == "decoy":
        decoy_kind = rng.choice(["ambient", "glitch", "vdip", "burst"])
        w = rng.uniform(10, 25)
        bump = np.exp(-0.5 * ((t - t0 - 2 * w) / w) ** 2)
        if decoy_kind == "ambient":
            tamb = tamb + rng.uniform(6, 12) * bump
        elif decoy_kind == "glitch":
            for k in rng.integers(t0, min(t0 + 60, EP_LEN - 3), size=rng.integers(2, 5)):
                glitch[k:k + rng.integers(1, 4)] += rng.uniform(8, 15)
        elif decoy_kind == "vdip":
            v = 1.0 - rng.uniform(0.03, 0.05) * bump
        else:
            a_dsp = 1 + rng.uniform(0.5, 0.9) * bump

    T = np.zeros(EP_LEN); P = np.zeros(EP_LEN)
    temp = 50.0
    for _ in range(60):  # settle to steady state
        p = _power(b, 1.0, 1.0, 1.0, temp)
        temp = min(temp + (tamb[0] + b["rth"] * p - temp) / b["tau"], 150.0)
    b["imax"] = float(b["imax_ratio"] * p)   # rail rating relative to nominal current (V = 1)
    for k in range(EP_LEN):
        p = _power(b, a_dsp[k], a_lut[k], v[k], temp)
        temp = min(temp + (tamb[k] + rth[k] * p - temp) / b["tau"], 150.0)
        T[k], P[k] = temp, p
    I = P / v
    dcrit = (b["tclk"] - b["wns0"]) / (1 + MARGIN)   # nominal-condition delay of the sign-off critical path
    wns = b["tclk"] - dcrit * (1 + G_T * (T - 25) + b["gv"] * (1 - v))

    fail = (T >= T_MAX) | (wns < 0) | (I >= b["imax"])
    tf = int(np.argmax(fail)) if fail.any() else None
    if scen in ("normal", "decoy") and tf is not None:
        return simulate_episode(rng, scen, noise_mult)  # reject spontaneous failures
    if tf is not None and tf <= t0 + 5:
        return simulate_episode(rng, scen, noise_mult)  # need a non-trivial lead window
    nm = noise_mult
    X = np.stack([tamb + rng.normal(0, .2 * nm, EP_LEN),
                  T + glitch + rng.normal(0, .3 * nm, EP_LEN),
                  v + rng.normal(0, .003 * nm, EP_LEN),
                  I + rng.normal(0, .05 * nm, EP_LEN)], 1).astype(np.float32)
    return dict(X=X, scen=scen, decoy=decoy_kind, block=b, t0=t0, tf=tf,
                cause=CAUSE.get(scen) if tf is not None else None,
                fail_mode=None if tf is None else ("T" if T[tf] >= T_MAX else "WNS" if wns[tf] < 0 else "I"))


def make_dataset(n, seed, noise_mult=1.0):
    global _POOL
    role = seed % 1000
    _POOL = kernel_pools(seed // 1000)[role] if role in (1, 2, 3) else None
    rng = np.random.default_rng(seed)
    try:
        return [simulate_episode(rng, noise_mult=noise_mult) for _ in range(n)]
    finally:
        _POOL = None


if __name__ == "__main__":
    import collections
    eps = make_dataset(1500, 3)
    c = collections.Counter((e["scen"], e["tf"] is not None) for e in eps)
    for k in sorted(c): print(k, c[k])
    lead = [e["tf"] - e["t0"] for e in eps if e["tf"] is not None]
    print("onset->failure min/med/max", min(lead), np.median(lead), max(lead))
    print("fail modes", collections.Counter((e["scen"], e["fail_mode"]) for e in eps if e["tf"] is not None))

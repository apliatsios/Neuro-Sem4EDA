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

SCEN_P = {"normal": .28, "thermal": .17, "droop": .13, "overload": .13, "cooling": .11, "decoy": .18}
CAUSE = {"thermal": "THERMAL_DSP", "droop": "DROOP_TIMING", "overload": "OVERLOAD_LUT", "cooling": "NON_DESIGN"}
CLASSES = ["THERMAL_DSP", "DROOP_TIMING", "OVERLOAD_LUT", "NON_DESIGN"]


def sample_block(rng):
    return dict(dsp=rng.uniform(40, 98), lut=rng.uniform(30, 95), wns0=rng.uniform(0.3, 1.0),
                rth=rng.uniform(6, 9), imax=rng.uniform(6.5, 8.0))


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
        v = np.maximum(1.0 - rng.uniform(0.0008, 0.002) * s, 0.88)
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
        p = 2.5 * (b["dsp"] / 100 + 0.6 * b["lut"] / 100) + 0.6 * np.exp(0.025 * (temp - 25))
        temp += (tamb[0] + b["rth"] * p - temp) / TAU
    for k in range(EP_LEN):
        p = 2.5 * (b["dsp"] / 100 * a_dsp[k] + 0.6 * b["lut"] / 100 * a_lut[k]) * v[k] ** 2 \
            + 0.6 * np.exp(0.025 * (temp - 25))
        temp = min(temp + (tamb[k] + rth[k] * p - temp) / TAU, 150.0)
        T[k], P[k] = temp, p
    I = P / v
    wns = b["wns0"] - A_T * (T - 25) - A_V * (1 - v)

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
    rng = np.random.default_rng(seed)
    return [simulate_episode(rng, noise_mult=noise_mult) for _ in range(n)]


if __name__ == "__main__":
    import collections
    eps = make_dataset(1500, 0)
    c = collections.Counter((e["scen"], e["tf"] is not None) for e in eps)
    for k in sorted(c): print(k, c[k])
    lead = [e["tf"] - e["t0"] for e in eps if e["tf"] is not None]
    print("onset->failure min/med/max", min(lead), np.median(lead), max(lead))
    print("fail modes", collections.Counter((e["scen"], e["fail_mode"]) for e in eps if e["tf"] is not None))

# Generated experiment data (CSV)

Data produced by the co-simulation for the paper's three configurations (E1: synthetic design facts;
E2: real Vivado reports, slack model of Eq. (8); E3: real reports, timing calibrated with measurements).
The telemetry and the faults are simulated.

| File | Rows | Content |
|---|---|---|
| `E1_episodes_all.csv`, `E2_episodes_all.csv`, `E3_episodes_all.csv` | 2,500 each | all test episodes of seeds 1-5 (500 per seed) |
| `E1_telemetry_seed1.csv`, `E2_telemetry_seed1.csv`, `E3_telemetry_seed1.csv` | 120,000 each | 1-minute telemetry of the 500 test episodes of seed 1 |

Episode columns: `episode_id`, `config`, `seed`, `scenario`, `injected_cause` (`THERMAL_DSP`,
`DROOP_TIMING`, `OVERLOAD_LUT`, `NON_DESIGN` or `none`), `failure_mode` (T = thermal, W = timing,
I = current), `failed` (0/1), `onset_min`, `failure_min`, and the design facts of the block:
`dsp_util_pct`, `lut_util_pct`, `wns_ns`, `clock_ns`, `kernel`, `suite`, `rth_C_per_W`, `imax_A`.
In E2 and E3, `kernel` and `suite` name the HLSFactory design the block was built from.

Telemetry columns: `episode_id`, `minute`, `T_amb_C` (ambient temperature), `T_op_C` (junction
temperature), `V_in_V` (supply voltage, normalized, 1 = nominal), `I_load_A` (load current), and the
flags `after_onset` and `after_failure`.

Telemetry for seeds 2-5 and for the training and validation sets is regenerated from the seeds by the
experiment code (`python ns.py <config> run <seed>`).

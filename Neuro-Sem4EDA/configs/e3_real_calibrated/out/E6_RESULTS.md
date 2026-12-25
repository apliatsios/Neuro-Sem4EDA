# E6 results (re-run, seeds 1-5)

Re-run NS F1 (LSTM): 0.803 ± 0.043; LSTM alone 0.788

## rc_setA

| Method | n | Acc | 95% CI | per-seed mean |
|---|---|---|---|---|
| ns | 479 | 0.942 | [0.917, 0.959] | 0.940 ± 0.035 |
| rf_tel | 479 | 0.896 | [0.865, 0.920] | 0.893 ± 0.069 |
| rf_tel_eda | 479 | 0.942 | [0.917, 0.959] | 0.941 ± 0.014 |
paired t (ns vs rf_tel_eda): p = 0.933

| Class | ns | rf_tel | rf_tel_eda |
|---|---|---|---|
| THERMAL_DSP | 0.84 (n=50) | 0.22 (n=50) | 0.74 (n=50) |
| DROOP_TIMING | nan (n=0) | nan (n=0) | nan (n=0) |
| OVERLOAD_LUT | 0.89 (n=187) | 0.94 (n=187) | 0.94 (n=187) |
| NON_DESIGN | 1.00 (n=242) | 1.00 (n=242) | 0.98 (n=242) |

## rc_setB

| Method | n | Acc | 95% CI | per-seed mean |
|---|---|---|---|---|
| ns_policyB | 479 | 0.942 | [0.917, 0.959] | 0.940 ± 0.035 |
| rf_tel | 479 | 0.896 | [0.865, 0.920] | 0.893 ± 0.069 |
| rf_tel_eda | 479 | 0.942 | [0.917, 0.959] | 0.941 ± 0.014 |
paired t (ns_policyB vs rf_tel_eda): p = 0.933

| Class | ns_policyB | rf_tel | rf_tel_eda |
|---|---|---|---|
| THERMAL_DSP | 0.84 (n=50) | 0.22 (n=50) | 0.74 (n=50) |
| DROOP_TIMING | nan (n=0) | nan (n=0) | nan (n=0) |
| OVERLOAD_LUT | 0.89 (n=187) | 0.94 (n=187) | 0.94 (n=187) |
| NON_DESIGN | 1.00 (n=242) | 1.00 (n=242) | 0.98 (n=242) |

## Label-efficiency (RF tel+EDA, failing training episodes per class)

- 2: 0.456 ± 0.034
- 5: 0.511 ± 0.032
- 10: 0.654 ± 0.063
- 25: 0.883 ± 0.036
- 50: 0.937 ± 0.022
- all (~59 per class): 0.941

## Strict vs degradation-tolerant rules

| Missing | Mode | P | R | F1 | EDLT | RC acc | generic |
|---|---|---|---|---|---|---|---|
| 0% | strict | 0.789 | 0.819 | 0.803 | 23.1 | 0.940 | 0.000 |
| 0% | fallback | 0.789 | 0.819 | 0.803 | 23.1 | 0.940 | 0.000 |
| 10% | strict | 0.799 | 0.754 | 0.775 | 23.3 | 0.943 | 0.000 |
| 10% | fallback | 0.789 | 0.819 | 0.803 | 23.1 | 0.914 | 0.030 |
| 20% | strict | 0.785 | 0.638 | 0.702 | 22.6 | 0.947 | 0.000 |
| 20% | fallback | 0.789 | 0.819 | 0.803 | 23.1 | 0.901 | 0.047 |
| 30% | strict | 0.798 | 0.559 | 0.657 | 23.2 | 0.932 | 0.000 |
| 30% | fallback | 0.789 | 0.819 | 0.803 | 23.1 | 0.894 | 0.048 |
| 50% | strict | 0.785 | 0.415 | 0.540 | 23.5 | 0.943 | 0.000 |
| 50% | fallback | 0.789 | 0.819 | 0.803 | 23.1 | 0.818 | 0.133 |

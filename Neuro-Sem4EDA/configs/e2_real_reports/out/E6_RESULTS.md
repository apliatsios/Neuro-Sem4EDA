# E6 results (re-run, seeds 1-5)

Re-run NS F1 (LSTM): 0.699 ± 0.040; LSTM alone 0.688

## rc_setA

| Method | n | Acc | 95% CI | per-seed mean |
|---|---|---|---|---|
| ns | 390 | 0.931 | [0.901, 0.952] | 0.930 ± 0.079 |
| rf_tel | 390 | 0.903 | [0.869, 0.928] | 0.903 ± 0.069 |
| rf_tel_eda | 390 | 0.954 | [0.928, 0.971] | 0.954 ± 0.031 |
paired t (ns vs rf_tel_eda): p = 0.373

| Class | ns | rf_tel | rf_tel_eda |
|---|---|---|---|
| THERMAL_DSP | 0.77 (n=30) | 0.33 (n=30) | 0.73 (n=30) |
| DROOP_TIMING | nan (n=0) | nan (n=0) | nan (n=0) |
| OVERLOAD_LUT | 0.89 (n=185) | 0.91 (n=185) | 0.95 (n=185) |
| NON_DESIGN | 1.00 (n=175) | 0.99 (n=175) | 0.99 (n=175) |

## rc_setB

| Method | n | Acc | 95% CI | per-seed mean |
|---|---|---|---|---|
| ns_policyB | 390 | 0.931 | [0.901, 0.952] | 0.930 ± 0.079 |
| rf_tel | 390 | 0.903 | [0.869, 0.928] | 0.903 ± 0.069 |
| rf_tel_eda | 390 | 0.954 | [0.928, 0.971] | 0.954 ± 0.031 |
paired t (ns_policyB vs rf_tel_eda): p = 0.373

| Class | ns_policyB | rf_tel | rf_tel_eda |
|---|---|---|---|
| THERMAL_DSP | 0.77 (n=30) | 0.33 (n=30) | 0.73 (n=30) |
| DROOP_TIMING | nan (n=0) | nan (n=0) | nan (n=0) |
| OVERLOAD_LUT | 0.89 (n=185) | 0.91 (n=185) | 0.95 (n=185) |
| NON_DESIGN | 1.00 (n=175) | 0.99 (n=175) | 0.99 (n=175) |

## Label-efficiency (RF tel+EDA, failing training episodes per class)

- 2: 0.323 ± 0.126
- 5: 0.503 ± 0.065
- 10: 0.661 ± 0.184
- 25: 0.882 ± 0.118
- 50: 0.927 ± 0.066
- all (~66 per class): 0.954

## Strict vs degradation-tolerant rules

| Missing | Mode | P | R | F1 | EDLT | RC acc | generic |
|---|---|---|---|---|---|---|---|
| 0% | strict | 0.705 | 0.720 | 0.699 | 25.1 | 0.930 | 0.000 |
| 0% | fallback | 0.705 | 0.720 | 0.699 | 25.1 | 0.930 | 0.000 |
| 10% | strict | 0.700 | 0.660 | 0.668 | 25.2 | 0.927 | 0.000 |
| 10% | fallback | 0.705 | 0.720 | 0.699 | 25.1 | 0.910 | 0.019 |
| 20% | strict | 0.684 | 0.565 | 0.606 | 25.2 | 0.931 | 0.000 |
| 20% | fallback | 0.705 | 0.720 | 0.699 | 25.1 | 0.878 | 0.056 |
| 30% | strict | 0.680 | 0.484 | 0.557 | 24.6 | 0.942 | 0.000 |
| 30% | fallback | 0.704 | 0.720 | 0.698 | 25.1 | 0.868 | 0.069 |
| 50% | strict | 0.734 | 0.372 | 0.488 | 26.4 | 0.910 | 0.000 |
| 50% | fallback | 0.705 | 0.720 | 0.699 | 25.1 | 0.837 | 0.105 |

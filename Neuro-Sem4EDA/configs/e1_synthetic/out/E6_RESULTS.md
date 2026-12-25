# E6 results (re-run, seeds 1-5)

Re-run NS F1 (LSTM): 0.697 ± 0.030; LSTM alone 0.651

## rc_setA

| Method | n | Acc | 95% CI | per-seed mean |
|---|---|---|---|---|
| ns | 604 | 0.854 | [0.824, 0.880] | 0.853 ± 0.042 |
| rf_tel | 604 | 0.831 | [0.799, 0.859] | 0.828 ± 0.057 |
| rf_tel_eda | 604 | 0.829 | [0.797, 0.857] | 0.828 ± 0.040 |
paired t (ns vs rf_tel_eda): p = 0.050

| Class | ns | rf_tel | rf_tel_eda |
|---|---|---|---|
| THERMAL_DSP | 0.99 (n=215) | 0.93 (n=215) | 0.87 (n=215) |
| DROOP_TIMING | 1.00 (n=83) | 1.00 (n=83) | 1.00 (n=83) |
| OVERLOAD_LUT | 0.11 (n=95) | 0.12 (n=95) | 0.24 (n=95) |
| NON_DESIGN | 1.00 (n=211) | 0.99 (n=211) | 0.98 (n=211) |

## rc_setB

| Method | n | Acc | 95% CI | per-seed mean |
|---|---|---|---|---|
| ns_policyB | 435 | 0.848 | [0.812, 0.879] | 0.848 ± 0.055 |
| rf_tel | 435 | 0.825 | [0.787, 0.858] | 0.827 ± 0.066 |
| rf_tel_eda | 435 | 0.830 | [0.792, 0.862] | 0.831 ± 0.038 |
paired t (ns_policyB vs rf_tel_eda): p = 0.341

| Class | ns_policyB | rf_tel | rf_tel_eda |
|---|---|---|---|
| THERMAL_DSP | 0.99 (n=154) | 0.92 (n=154) | 0.86 (n=154) |
| DROOP_TIMING | 1.00 (n=8) | 1.00 (n=8) | 1.00 (n=8) |
| OVERLOAD_LUT | 0.13 (n=75) | 0.16 (n=75) | 0.31 (n=75) |
| NON_DESIGN | 1.00 (n=198) | 1.00 (n=198) | 1.00 (n=198) |

## Label-efficiency (RF tel+EDA, failing training episodes per class)

- 2: 0.440 ± 0.056
- 5: 0.558 ± 0.065
- 10: 0.608 ± 0.084
- 25: 0.776 ± 0.040
- 50: 0.798 ± 0.051
- all (~78 per class): 0.828

## Strict vs degradation-tolerant rules

| Missing | Mode | P | R | F1 | EDLT | RC acc | generic |
|---|---|---|---|---|---|---|---|
| 0% | strict | 0.583 | 0.886 | 0.697 | 35.2 | 0.853 | 0.000 |
| 0% | fallback | 0.583 | 0.886 | 0.697 | 35.2 | 0.853 | 0.000 |
| 10% | strict | 0.584 | 0.822 | 0.676 | 34.8 | 0.848 | 0.000 |
| 10% | fallback | 0.580 | 0.886 | 0.694 | 35.2 | 0.832 | 0.023 |
| 20% | strict | 0.572 | 0.686 | 0.618 | 34.9 | 0.859 | 0.000 |
| 20% | fallback | 0.575 | 0.886 | 0.691 | 35.2 | 0.817 | 0.052 |
| 30% | strict | 0.598 | 0.611 | 0.598 | 35.3 | 0.855 | 0.000 |
| 30% | fallback | 0.572 | 0.888 | 0.689 | 35.2 | 0.803 | 0.074 |
| 50% | strict | 0.558 | 0.426 | 0.479 | 34.8 | 0.866 | 0.000 |
| 50% | fallback | 0.564 | 0.887 | 0.682 | 35.2 | 0.759 | 0.136 |

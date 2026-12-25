## Table A - Episode-level detection, test sets, mean ± std over 5 seeds (500 episodes each)

| Method | Precision | Recall | F1 | EDLT mean (min) | FP / seed | τ |
|---|---|---|---|---|---|---|
| Sem4EDA (hard thresholds) [1] | 1.000 | 0 (early) | — | 0 | 0 | — |
| Sem4EDA (soft thresholds) | 0.479 ± 0.019 | 0.815 ± 0.039 | 0.603 ± 0.025 | 23.9 ± 0.7 | 121 | — |
| Isolation Forest | 0.476 ± 0.052 | 0.796 ± 0.053 | 0.593 ± 0.034 | 24.5 ± 4.3 | 122 | 0.58 |
| Neuro-Sem4EDA (iForest backbone) | 0.572 ± 0.046 | 0.810 ± 0.036 | 0.669 ± 0.026 | 25.1 ± 4.0 | 84 | 0.57 |
| TCN | 0.588 ± 0.093 | 0.748 ± 0.099 | 0.648 ± 0.030 | 30.3 ± 7.2 | 78 | 0.91 |
| Neuro-Sem4EDA (TCN backbone) | 0.594 ± 0.057 | 0.828 ± 0.129 | 0.683 ± 0.020 | 34.0 ± 8.2 | 81 | 0.85 |
| GRU | 0.648 ± 0.068 | 0.678 ± 0.045 | 0.660 ± 0.035 | 25.2 ± 2.4 | 52 | 0.94 |
| Neuro-Sem4EDA (GRU backbone) | 0.620 ± 0.087 | 0.806 ± 0.133 | 0.689 ± 0.020 | 31.4 ± 7.9 | 74 | 0.87 |
| LSTM | 0.630 ± 0.135 | 0.720 ± 0.117 | 0.654 ± 0.033 | 27.0 ± 7.0 | 69 | 0.91 |
| Neuro-Sem4EDA (LSTM, same tau as LSTM) | 0.666 ± 0.097 | 0.720 ± 0.117 | 0.680 ± 0.018 | 27.0 ± 7.0 | 55 | 0.91 |
| Neuro-Sem4EDA (LSTM, own tau) | 0.590 ± 0.051 | 0.877 ± 0.116 | 0.699 ± 0.027 | 34.4 ± 4.6 | 85 | 0.81 |

Window-level PR-AUC (mean): lstm 0.500, gru 0.535, tcn 0.527, iforest 0.252

Paired t-tests across seeds (n=5, indicative):
- lstm_raw vs lstm_ns_sameTau [F1]: Δ = +0.026, p = 0.154
- lstm_raw vs lstm_ns_sameTau [EDLT_mean]: Δ = -0.007, p = 0.252
- lstm_raw vs lstm_ns_sameTau [P]: Δ = +0.036, p = 0.138
- lstm_raw vs lstm_ns [F1]: Δ = +0.045, p = 0.038
- lstm_raw vs lstm_ns [EDLT_mean]: Δ = +7.461, p = 0.124
- lstm_raw vs lstm_ns [P]: Δ = -0.041, p = 0.496
- iforest_raw vs iforest_ns [F1]: Δ = +0.076, p = 0.000
- iforest_raw vs iforest_ns [EDLT_mean]: Δ = +0.572, p = 0.374
- iforest_raw vs iforest_ns [P]: Δ = +0.096, p = 0.000
- gru_raw vs gru_ns [F1]: Δ = +0.029, p = 0.121
- gru_raw vs gru_ns [EDLT_mean]: Δ = +6.178, p = 0.214
- gru_raw vs gru_ns [P]: Δ = -0.028, p = 0.523
- tcn_raw vs tcn_ns [F1]: Δ = +0.035, p = 0.052
- tcn_raw vs tcn_ns [EDLT_mean]: Δ = +3.712, p = 0.031
- tcn_raw vs tcn_ns [P]: Δ = +0.006, p = 0.786

FP mitigation at equal τ (LSTM): 12.8% ± 14.4%; TP retention: 100.0% ± 0.0%
FP reduction iForest raw→NS (each own τ): 30.4% ± 8.4%
Policy B: share of LSTM false alarms that the KG labels 'unexplained': 16.8%

## Table B - Root-cause accuracy on correctly detected faults (pooled over 5 seeds, 95% Wilson CI)

| Explanation method | n (TP) | Accuracy | 95% CI |
|---|---|---|---|
| Sem4EDA soft thresholds | 555 | 0.382 | [0.343, 0.423] |
| LSTM + gradient×input attribution | 492 | 0.354 | [0.313, 0.397] |
| Neuro-Sem4EDA, policy B (all LSTM alerts) | 492 | 0.843 | [0.809, 0.873] |
| Neuro-Sem4EDA (strict) | 597 | 0.853 | [0.822, 0.879] |

Per-class accuracy:

| Class | Neuro-Sem4EDA | LSTM+attribution | Soft rules |
|---|---|---|---|
| THERMAL_DSP | 0.99 (n=216) | 0.73 (n=173) | 0.34 (n=188) |
| DROOP_TIMING | 1.00 (n=76) | 0.10 (n=30) | 1.00 (n=102) |
| OVERLOAD_LUT | 0.11 (n=94) | 0.12 (n=82) | 0.57 (n=82) |
| NON_DESIGN | 1.00 (n=211) | 0.17 (n=207) | 0.00 (n=183) |

## Table C - Robustness to KG incompleteness / stale EDA facts (LSTM backbone, mean over seeds)

| Condition | Precision | Recall | F1 | EDLT |
|---|---|---|---|---|
| 0% blocks missing a mandatory fact | 0.590 | 0.877 | 0.699 | 34.4 |
| 10% blocks missing a mandatory fact | 0.593 | 0.815 | 0.679 | 34.0 |
| 20% blocks missing a mandatory fact | 0.577 | 0.677 | 0.617 | 34.3 |
| 30% blocks missing a mandatory fact | 0.602 | 0.601 | 0.596 | 34.8 |
| 50% blocks missing a mandatory fact | 0.571 | 0.425 | 0.484 | 33.9 |
| relative error σ=0.0 on EDA facts | 0.590 | 0.877 | 0.699 | 34.4 |
| relative error σ=0.05 on EDA facts | 0.589 | 0.870 | 0.697 | 34.2 |
| relative error σ=0.1 on EDA facts | 0.574 | 0.859 | 0.682 | 34.1 |
| relative error σ=0.2 on EDA facts | 0.566 | 0.855 | 0.674 | 34.4 |

## E5 - Bridge correctness and cost

- SPARQL bridge vs vectorised rules on 500 streamed test episodes: identical alert time 100%, identical cause 100% (1754 bridge calls, 13415 triples).
- Bridge latency (assert + SPARQL, RDFLib in-memory, 1 core): median 56.8 ms, p95 81.0 ms.
- LSTM: 4897 parameters, 0.133 ms per window (single), 14.8 µs per window (batch 1000).

| KG blocks | Triples | Median latency (ms) | p95 (ms) |
|---|---|---|---|
| 10 | 2253 | 66.1 | 94.6 |
| 100 | 4503 | 51.4 | 77.9 |
| 1000 | 27003 | 62.4 | 84.9 |
| 10000 | 252003 | 54.4 | 71.3 |

Example directive: “Root cause: DSP-driven thermal stress in Block1 (DSP util 75%, 66% of dynamic power). Recommendation: clock-gate / throttle DSP slices.” (P=0.76, issued 21 min before failure).

## Table D - Sensor noise and prediction horizon (LSTM retrained, mean over seeds 1-3)

| Setting | LSTM F1 | NS F1 | LSTM EDLT | NS EDLT | NS root-cause acc. | PR-AUC |
|---|---|---|---|---|---|---|
| noise ×1, H=60 (reference) | 0.659 | 0.712 | 24.6 | 37.0 | 0.857 | 0.497 |
| noise ×2, H=60 | 0.658 | 0.698 | 25.4 | 28.0 | 0.826 | 0.491 |
| noise ×3, H=60 | 0.656 | 0.701 | 24.1 | 27.8 | 0.773 | 0.479 |
| noise ×1, H=30 | 0.673 | 0.730 | 25.9 | 32.7 | 0.861 | 0.560 |
| noise ×1, H=90 | 0.644 | 0.686 | 27.7 | 34.2 | 0.851 | 0.441 |

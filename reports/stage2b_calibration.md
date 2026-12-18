# Stage 2b: calibration across years (2026-12-18)

Plan: see the top of `src/calibrate.py` (written before the 2023 results were seen).

| Filing year | Role | Rows | Bankruptcies | Rate |
|---|---|---|---|---|
| 2021 | train | 167,466 | 2,674 | 1.60% |
| 2022 | learn the calibration | 237,163 | 4,686 | 1.98% |
| 2023 | test (used once) | 300,480 | 8,615 | 2.87% |

ROC-AUC of the stage 1 model on 2023: 0.845 (95% interval 0.842 to 0.849).

| Calibration | Settings | ROC-AUC | Brier | Brier skill | Mean predicted | Observed |
|---|---|---|---|---|---|---|
| None (stage 1 model as it is) |  | 0.845 | 0.0261 | 0.065 | 1.54% | 2.87% |
| Shift | {'shift': 0.276} | 0.845 | 0.0258 | 0.077 | 1.98% | 2.87% |
| Platt | {'slope': 1.113, 'intercept': 0.659} | 0.845 | 0.0257 | 0.080 | 1.99% | 2.87% |
| Isotonic |  | 0.845 | 0.0257 | 0.079 | 1.98% | 2.87% |
| Diagnostic: shift using the 2023 rate (not a method) | {'shift': 0.684} | 0.845 | 0.0255 | 0.086 | 2.87% | 2.87% |
| Secondary: retrained on 2021 and 2022, no mapping |  | 0.847 | 0.0259 | 0.074 | 1.81% | 2.87% |

## Predicted against observed, by fifth of risk (2023)

| Calibration | Fifth | Predicted | Observed |
|---|---|---|---|
| None (stage 1 model as it is) | 1 | 0.23% | 0.12% |
| None (stage 1 model as it is) | 2 | 0.37% | 0.41% |
| None (stage 1 model as it is) | 3 | 0.61% | 1.10% |
| None (stage 1 model as it is) | 4 | 1.18% | 2.72% |
| None (stage 1 model as it is) | 5 | 5.30% | 9.99% |
| Shift | 1 | 0.30% | 0.12% |
| Shift | 2 | 0.48% | 0.41% |
| Shift | 3 | 0.80% | 1.10% |
| Shift | 4 | 1.55% | 2.72% |
| Shift | 5 | 6.78% | 9.99% |
| Platt | 1 | 0.23% | 0.12% |
| Platt | 2 | 0.38% | 0.41% |
| Platt | 3 | 0.66% | 1.10% |
| Platt | 4 | 1.38% | 2.72% |
| Platt | 5 | 7.30% | 9.99% |
| Isotonic | 1 | 0.06% | 0.12% |
| Isotonic | 2 | 0.26% | 0.42% |
| Isotonic | 3 | 0.65% | 1.11% |
| Isotonic | 4 | 1.66% | 2.67% |
| Isotonic | 5 | 7.30% | 10.01% |
| Diagnostic: shift using the 2023 rate (not a method) | 1 | 0.46% | 0.12% |
| Diagnostic: shift using the 2023 rate (not a method) | 2 | 0.73% | 0.41% |
| Diagnostic: shift using the 2023 rate (not a method) | 3 | 1.20% | 1.10% |
| Diagnostic: shift using the 2023 rate (not a method) | 4 | 2.31% | 2.72% |
| Diagnostic: shift using the 2023 rate (not a method) | 5 | 9.65% | 9.99% |
| Secondary: retrained on 2021 and 2022, no mapping | 1 | 0.30% | 0.10% |
| Secondary: retrained on 2021 and 2022, no mapping | 2 | 0.48% | 0.40% |
| Secondary: retrained on 2021 and 2022, no mapping | 3 | 0.79% | 1.07% |
| Secondary: retrained on 2021 and 2022, no mapping | 4 | 1.46% | 2.80% |
| Secondary: retrained on 2021 and 2022, no mapping | 5 | 6.02% | 9.97% |

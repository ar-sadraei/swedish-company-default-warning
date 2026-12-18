# Stage 1 results (2026-12-16)

- Observations: 404,629; bankrupt within 36 months: 7360 (1.82%)
- Evaluation: later-cohort test: trained on reports filed before 2022, tested on reports filed in 2022

| Model | ROC-AUC (95% interval) | Average precision | Brier skill | Mean predicted | Observed |
|---|---|---|---|---|---|
| Equity ratio only (logistic) | 0.712 (0.704 to 0.720) | 0.056 | 0.004 | 1.58% | 1.98% |
| All features, logistic | 0.820 (0.814 to 0.827) | 0.125 | 0.050 | 1.54% | 1.98% |
| All features, LightGBM | 0.858 (0.853 to 0.863) | 0.153 | 0.070 | 1.53% | 1.98% |

LightGBM minus logistic ROC-AUC on the same companies: +0.038 (95% interval +0.034 to +0.042).

## Same companies in training and test

60% of test companies also appear in training. Scores when each test company is scored by a model that never saw it:

| Model | ROC-AUC, all | ROC-AUC, company unseen |
|---|---|---|
| Equity ratio only (logistic) | 0.712 | 0.714 |
| All features, logistic | 0.820 | 0.821 |
| All features, LightGBM | 0.858 | 0.857 |

## Calibration by fifth of predicted risk

| Model | Fifth | Mean predicted | Observed | Bankruptcies |
|---|---|---|---|---|
| Equity ratio only (logistic) | 1 | 1.17% | 1.09% | 519 |
| Equity ratio only (logistic) | 2 | 1.25% | 0.63% | 298 |
| Equity ratio only (logistic) | 3 | 1.36% | 0.95% | 450 |
| Equity ratio only (logistic) | 4 | 1.50% | 1.95% | 923 |
| Equity ratio only (logistic) | 5 | 2.62% | 5.26% | 2496 |
| All features, logistic | 1 | 0.16% | 0.24% | 115 |
| All features, logistic | 2 | 0.40% | 0.39% | 186 |
| All features, logistic | 3 | 0.73% | 0.90% | 425 |
| All features, logistic | 4 | 1.34% | 1.68% | 798 |
| All features, logistic | 5 | 5.08% | 6.67% | 3162 |
| All features, LightGBM | 1 | 0.23% | 0.06% | 30 |
| All features, LightGBM | 2 | 0.37% | 0.27% | 126 |
| All features, LightGBM | 3 | 0.61% | 0.65% | 307 |
| All features, LightGBM | 4 | 1.17% | 1.64% | 779 |
| All features, LightGBM | 5 | 5.28% | 7.26% | 3444 |

## How much the unclear rows matter

A bankruptcy that ended within 12 months after the window may have started inside it.

| Unclear rows treated as | Rows | Bankruptcies | LightGBM ROC-AUC |
|---|---|---|---|
| left out (main result) | 404,629 | 7360 | 0.858 |
| not bankrupt | 409,794 | 7360 | 0.854 |
| bankrupt | 409,794 | 12525 | 0.843 |

## Is late certification a real signal or a leak?

A bankruptcy with no start date may already have been running when the report was certified.

| LightGBM variant | Rows | Bankruptcies | ROC-AUC |
|---|---|---|---|
| main result | 404,629 | 7360 | 0.858 |
| leaving out bankruptcies that ended within 365 days, start unknown | 404,267 | 6998 | 0.856 |
| without days_to_certificate | 404,629 | 7360 | 0.839 |
| both | 404,267 | 6998 | 0.836 |

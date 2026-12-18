# Stage 2c: competing risks (2026-12-18)

Plan: see the top of `src/competing.py` (written before the results were seen).
One multiclass LightGBM trained on reports filed in 2021, stage 1 settings, nothing tuned.

## Reports filed in 2022

237,163 companies. Outcome within 36 months: survived 91.11%, bankruptcy 1.98%, merger 5.03%, liquidation or other exit 1.88%.

| Outcome | ROC-AUC | Average predicted | Observed | Riskiest fifth, predicted | Riskiest fifth, observed |
|---|---|---|---|---|---|
| bankruptcy | 0.855 | 1.53% | 1.98% | 5.13% | 7.24% |
| merger | 0.748 | 4.61% | 5.03% | 11.37% | 13.08% |
| liquidation or other exit | 0.781 | 1.69% | 1.88% | 4.40% | 5.46% |

Bankruptcy ranking, multiclass minus stage 1 binary model: ROC-AUC 0.855 against 0.858, difference -0.003 (95% interval -0.004 to -0.002).

The fifth of companies with the lowest predicted bankruptcy risk, and what happened to them:

| Outcome | Share of that fifth |
|---|---|
| survived | 96.60% |
| bankruptcy | 0.09% |
| merger | 2.56% |
| liquidation or other exit | 0.75% |

## Reports filed in 2023

300,480 companies. Outcome within 36 months: survived 89.97%, bankruptcy 2.87%, merger 5.26%, liquidation or other exit 1.91%.

| Outcome | ROC-AUC | Average predicted | Observed | Riskiest fifth, predicted | Riskiest fifth, observed |
|---|---|---|---|---|---|
| bankruptcy | 0.841 | 1.54% | 2.87% | 5.15% | 9.89% |
| merger | 0.747 | 4.70% | 5.26% | 11.63% | 13.62% |
| liquidation or other exit | 0.780 | 1.74% | 1.91% | 4.54% | 5.59% |

Bankruptcy ranking, multiclass minus stage 1 binary model: ROC-AUC 0.841 against 0.845, difference -0.005 (95% interval -0.006 to -0.004).

The fifth of companies with the lowest predicted bankruptcy risk, and what happened to them:

| Outcome | Share of that fifth |
|---|---|
| survived | 96.31% |
| bankruptcy | 0.16% |
| merger | 2.69% |
| liquidation or other exit | 0.84% |

## What drives each outcome (reports filed in 2023, 100,000 random companies)

Share of the total mean absolute contribution (log-odds). Top five features per outcome.

| Outcome | Features |
|---|---|
| bankruptcy | days_to_certificate 19%, adjusted_equity_ratio 18%, cash_to_assets 17%, turnover_to_assets 14%, asset_growth 9% |
| merger | days_to_certificate 18%, asset_growth 15%, turnover_to_assets 15%, equity_ratio 14%, cash_to_assets 13% |
| liquidation or other exit | turnover_to_assets 21%, cash_to_assets 14%, equity_ratio 13%, log_total_assets 12%, company_age_years 10% |

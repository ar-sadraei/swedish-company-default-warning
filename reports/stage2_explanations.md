# Stage 2a: explanations (2026-12-18)

- Model: LightGBM, settings as in stage 1. Evaluation set: trained on reports filed before 2022, tested on reports filed in 2022.
- Rows explained: 237,163. Contributions are in log-odds; positive raises the risk.

## How much each feature matters

Mean absolute contribution. Direction is the Spearman correlation between the feature value and its contribution (rows with a missing value left out): positive means higher values raise the risk.

| Feature | Share of total | Direction |
|---|---|---|
| days_to_certificate | 17.7% | +0.85 |
| adjusted_equity_ratio | 14.5% | -0.65 |
| cash_to_assets | 13.9% | -0.87 |
| turnover_to_assets | 11.6% | +0.91 |
| return_on_assets | 10.1% | -0.70 |
| log_total_assets | 8.8% | -0.92 |
| asset_growth | 8.0% | +0.35 |
| company_age_years | 6.0% | -0.87 |
| current_liabilities_to_assets | 4.0% | +0.70 |
| equity_below_half_share_capital | 3.0% | +0.43 |
| employees | 1.4% | +0.70 |
| equity_change_to_assets | 0.5% | -0.43 |
| has_negative_equity | 0.3% | +0.36 |
| is_loss | 0.2% | +0.81 |
| equity_ratio | 0.0% | -0.36 |
| two_years_of_losses | 0.0% | not used |
| fiscal_year_months | 0.0% | not used |

## Equity ratio against observed bankruptcies

| Equity ratio | Companies | Bankrupt (observed) | Mean contribution |
|---|---|---|---|
| -5 to -1 | 4,847 | 9.53% | +0.58 |
| -1 to -0.25 | 2,622 | 12.70% | +0.63 |
| -0.25 to 0 | 2,548 | 9.93% | +0.63 |
| 0 to 0.1 | 17,225 | 4.12% | +0.62 |
| 0.1 to 0.3 | 27,915 | 3.38% | +0.51 |
| 0.3 to 0.6 | 53,766 | 1.58% | -0.06 |
| 0.6 to 0.9 | 77,391 | 0.71% | -0.20 |
| 0.9 to 1 | 49,919 | 1.06% | -0.18 |
| missing | 930 | 6.13% | +0.49 |

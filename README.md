# Swedish company default early warning

Which Swedish limited companies that file their annual report digitally go bankrupt within
36 months, and how reliable is the predicted probability?

**Status: stage 1.** Trained on reports filed in 2021 (167,466 companies, 2,674 bankruptcies) and
tested on reports filed in 2022 (237,163 companies, 4,686 bankruptcies).

| Model | ROC-AUC on the 2022 test (95% interval) |
|---|---|
| Equity ratio only (logistic) | 0.712 (0.704 to 0.720) |
| All features, logistic | 0.820 (0.814 to 0.827) |
| All features, LightGBM | 0.858 (0.853 to 0.863) |

LightGBM beats logistic regression by 0.038 (0.034 to 0.042). It is not yet well calibrated: its
probabilities are too timid. It predicts 0.23% for the safest fifth where 0.06% went bankrupt,
5.28% for the riskiest where 7.26% did, and 1.53% on average where 1.98% did. Full tables:
`reports/stage1_results.md`.

Built with Claude Code, an AI coding assistant. No company-level predictions are published here.

**Stage 2a: what drives the predictions** (`reports/stage2_explanations.md`). The largest
contributions come from how late the accounts were certified (18%), the equity ratio (15%) and cash
relative to assets (14%). Observed bankruptcy rates by equity ratio peak at 12.7% for ratios from
-1 to -0.25 and fall to 0.71% at 0.6 to 0.9, then rise slightly to 1.06% at 0.9 to 1, so even very
high equity is not the safest group. Shares are for this model only; related features split the credit between them.

**Stage 2b: do the probabilities hold in a later year?** (`reports/stage2b_calibration.md`). The plan
was fixed first, then run once: train on 2021, learn the calibration on 2022, test on 2023.

| On reports filed in 2023 (300,480 companies, 8,615 bankruptcies) | Result |
|---|---|
| Ranking, ROC-AUC of the stage 1 model | 0.845 (0.842 to 0.849), against 0.858 on 2022 |
| Average predicted risk, no calibration | 1.54%, against 2.87% observed |
| Average predicted risk, calibrated on 2022 | 1.98% to 1.99%, still against 2.87% observed |

Calibration learned on 2022 gives a small gain in Brier skill (0.065 to 0.077 to 0.080 across shift, Platt
and isotonic), but cannot predict that the bankruptcy rate keeps rising. Shifting by the 2023 rate, which
is a diagnostic and not a method, brings the riskiest fifth to 9.65% against 9.99% observed. So most of the
remaining error is the changed base rate, not the shape of the model. In practice the average level has to be
re-anchored to current conditions every year.

**Stage 2c: competing risks** (`reports/stage2c_competing_risks.md`). A company that did not go bankrupt
may still have merged or been liquidated. One multiclass model (trained on 2021, nothing tuned) predicts
survived, bankruptcy, merger and liquidation within 36 months, tested on 2022 and 2023.

- **Bankruptcy ranking barely changes:** 0.855 against 0.858 on 2022 and 0.841 against 0.845 on 2023,
  slightly worse each time (paired difference -0.003 and -0.005, intervals exclude zero).
- **Other exits can be ranked, modestly:** ROC-AUC 0.75 for mergers and 0.78 for liquidations, and their
  average predicted rates are close to the observed ones (2023: 4.70% against 5.26%, 1.74% against 1.91%).
- **"Safest" does not mean "still exists":** in the fifth with the lowest predicted bankruptcy risk,
  0.16% went bankrupt in 2023 but 3.5% merged or were liquidated.
- **The plan expected the outcomes to depend on different features. That was only partly true:** days to
  certificate, turnover and cash rank high for all three, and the equity ratio appears in two versions
  that share the credit. Differences in the shares are small and should not be over-read.

## Run it

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt   # LightGBM also needs: brew install libomp
./run.sh                                    # tests, ingest, dbt build and tests, training
```

Weekly files already turned into Parquet are skipped. After changing the parser, delete the
Parquet files you want rebuilt. **Careful:** streamed downloads are not kept, so
rebuilding them means downloading about 25 GB again. Copy the Parquet files elsewhere first.

`run.sh` expects these in `data/raw/` (free, from Bolagsverket's high-value datasets):

- `bolagsverket_bulkfil.zip`, the company file
- `annual-2022/*.zip`, weekly annual report files

Training and test data are streamed separately, each file deleted after parsing:

```bash
.venv/bin/python src/ingest_reports.py --fetch-year 2021   # about 11 GB
.venv/bin/python src/ingest_reports.py --fetch-year 2022   # about 14.5 GB
.venv/bin/python src/ingest_reports.py --fetch-year 2023   # 207 weekly files, for stage 2b
```

Notebooks (MLflow and JupyterLab are in `requirements.txt`; close notebooks before `run.sh`):

```bash
MLFLOW_DISABLE_TELEMETRY=true .venv/bin/jupyter lab
MLFLOW_DISABLE_TELEMETRY=true .venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The 2022 test year is not used to choose settings; the stage 1 settings are fixed, and the runs record them.

## How it works

| Step | File | What it does |
|---|---|---|
| Company file | `src/ingest_company.py` | Keeps limited companies only: IDs, dates, status codes |
| Reports | `src/ixbrl.py`, `src/ingest_reports.py` | iXBRL to Parquet, one weekly file at a time |
| Labels and features | `dbt/models/marts/fct_observation.sql` | One row per company and observation year |
| Data checks | `dbt/models/schema.yml`, `dbt/tests/` | Keys, label rules, leakage, parsing reconciliation |
| Models | `src/train.py` | Equity ratio only, logistic regression, LightGBM |
| Results | `reports/stage1_results.md` | Ranking and calibration |
| Explanations | `src/explain.py` | Feature contributions (LightGBM's built-in TreeSHAP) |
| Calibration | `src/calibrate.py` | Calibration learned on 2022, tested on 2023 |
| Competing risks | `src/competing.py` | Bankruptcy, merger and liquidation in one model |
| Tracking | `src/track.py`, `src/log_stage1.py` | Each model run recorded in MLflow, stored locally |

## Decisions worth understanding

1. **Observation date is the certificate date**, not the fiscal year end: the figures were not
   public before it. It is a lower bound for the filing date, which the files used here do not give.
2. **Periods are matched by date, not by context name.** Programs write `balans0` or `BALANS0`.
3. **The most precise value wins.** The multi-year overview repeats figures rounded to thousands.
4. **The parser checks itself.** The printed equity ratio must match one computed from the parsed
   figures, counting 79.4% of untaxed reserves as equity. The build fails above 5% mismatch
   (1.3 to 1.6% mismatch so far).
5. **A concluded bankruptcy has only an end date.** Companies whose bankruptcy ended within 12
   months after the window are marked unclear and left out of the main result;
   `train.py` also reports both other choices.
6. **Privacy.** Only limited companies are processed. Signatory names are never extracted.
7. **A cohort is a filing year** (all reports filed in it, late ones included), taken from the
   Parquet file name.

## Known limitations

- **Selection bias:** only digital filers. Of limited companies alive on 2022-01-01, 35% filed
  digitally that year. They went bankrupt 2022 to 2024 at 1.16%, the others at 4.05%, and only 13%
  of bankruptcies have a report (`checks/coverage_full.py`).
- **The later-cohort test is not strictly point-in-time:** training outcomes run to 2024 and later,
  which was not known in 2022. 60% of test companies are also in training; scoring each one with a
  model that never saw it changes LightGBM from 0.858 to 0.857.
- **Calibration drifts:** the bankruptcy rate in the data rose from 1.60% (2021) to 1.98% (2022) and
  2.87% (2023), and the share of companies filing digitally rose from 26% to 35% between 2021 and 2022.
  Part of the rise may come from the label rule below; for 2023 this is not quantified.
- **Late-ending bankruptcies are labelled 0.** One that ended more than 12 months after the
  window counts as survived, though a slow one may have started inside it. 1.79% of 2021 rows and
  0.49% of 2022 rows are in this situation; most are probably correct. This explains at most about
  half of the rise in bankruptcy rate between the cohorts: bankruptcies that ended inside the window
  rose from 1.49% to 1.68% of rows (fully observed in both), those still open on 2026-12-14 from
  0.10% to 0.30%, and only the second kind can be understated for the older cohort.
- **Status is as of one date** (the company file of 2026-12-14). A concluded bankruptcy may
  already have been running when the report was certified, and this cannot be seen.
- **Late certification is the strongest feature.** Checked for timing leakage: leaving out
  bankruptcies with no start date that ended within a year of the report, or leaving out the
  feature, gives 0.856 and 0.839.
- **Untuned models:** fixed settings, never adjusted to any result.
- **`equity_below_half_share_capital` is a simplification** of the legal control balance sheet test.

## Next

1. Conformal prediction, and re-anchoring the average level to current conditions.
2. The text experiment: do management report texts add anything over the figures?

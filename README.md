# Swedish company default early warning

[![tests](https://github.com/ar-sadraei/swedish-company-default-warning/actions/workflows/tests.yml/badge.svg)](https://github.com/ar-sadraei/swedish-company-default-warning/actions/workflows/tests.yml)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

Which Swedish limited companies go bankrupt within 36 months of their annual report, and can the
predicted probability be trusted? The project reads Bolagsverket's free annual report files
(iXBRL) and company register, builds leakage-safe training data with dbt and DuckDB, and compares
three models on later years that the models never saw.

## At a glance

| Question | Answer |
|---|---|
| Can it rank companies by risk? | Yes. ROC-AUC 0.858 on reports filed in 2022 and 0.845 on 2023, trained on 2021 only. |
| Is it better than a simple rule? | Yes. The equity ratio alone gives 0.712, logistic regression on all features 0.820. |
| Can the probabilities be trusted? | Not yet. On 2023 it predicts 1.54% bankruptcies on average where 2.87% happened, because the bankruptcy rate keeps rising. |
| What drives the predictions? | How late the accounts were certified, the equity ratio and cash relative to assets. |
| What about other ways to leave? | Mergers and liquidations can be ranked modestly (0.75 and 0.78). Of the companies with the lowest bankruptcy risk, 3.5% still merged or were liquidated. |
| What does a guaranteed flag cost? | To flag 90% of the bankrupt companies of a later year, about 40% of all companies must be flagged, and 6.4% of those go bankrupt. The coverage held to within 1.5 points a year later. |
| Does the report text help? | A little. Adding it to the figures lifted ROC-AUC by 0.006 (2022) and 0.011 (2023) on a third of the reports. Text alone reaches 0.78; its strongest words name industries. |
| Who does it cover? | Companies that file digitally: 35% of companies in 2022, with 13% of the bankruptcies. |

![What drives the predictions, and equity ratio against outcome](reports/stage2_explanations.png)

## What it does

1. **Reads the data** (`src/ixbrl.py`, `src/ingest_reports.py`, `src/ingest_company.py`): weekly zip files of annual reports and the company register become Parquet files, one file at a time, with the download deleted after parsing.
2. **Builds the training table** (`dbt/models/marts/fct_observation.sql`): one row per company and filing year. Features are known on the day the report was certified, and the label says whether the company went bankrupt in the following 36 months.
3. **Checks itself** (`dbt/models/schema.yml`, `dbt/tests/`, `tests/`): key and label tests, a leakage guard, a parsing check against the equity ratio printed in each report, and 28 tests on made-up reports.
4. **Models** (`src/train.py`): equity ratio only, logistic regression, LightGBM. Trained on 2021, tested on 2022, with bootstrap intervals and paired comparisons.
5. **Goes further, one stage at a time**, each with a short report in `reports/`:

| Stage | Question | Script | Report |
|---|---|---|---|
| 1 | How well does it rank, and are the probabilities right? | `src/train.py` | `stage1_results.md` |
| 2a | What drives the predictions? | `src/explain.py` | `stage2_explanations.md` |
| 2b | Does a calibration learned on 2022 hold on 2023? | `src/calibrate.py` | `stage2b_calibration.md` |
| 2c | What about mergers and liquidations? | `src/competing.py` | `stage2c_competing_risks.md` |
| 2d | Can a flag rule come with a coverage guarantee? | `src/conformal.py` | `stage2d_conformal.md` |
| 3 | Does the management report text add to the figures? | `src/text_extract.py`, `src/text_experiment.py` | `stage3_text.md` |

Each model run is also recorded locally in MLflow (`src/track.py`, `src/log_stage1.py`).

## Results

**Stage 1: trained on reports filed in 2021 (167,466 companies, 2,674 bankruptcies), tested on 2022
(237,163 companies, 4,686 bankruptcies).**

| Model | ROC-AUC on 2022 (95% interval) |
|---|---|
| Equity ratio only (logistic) | 0.712 (0.704 to 0.720) |
| All features, logistic | 0.820 (0.814 to 0.827) |
| All features, LightGBM | 0.858 (0.853 to 0.863) |

LightGBM beats logistic regression by 0.038 (0.034 to 0.042). Its probabilities are too timid: it predicts
0.23% for the safest fifth where 0.06% went bankrupt, 5.28% for the riskiest fifth where 7.26% did, and
1.53% on average where 1.98% did.

**Stage 2a: what drives the predictions.** The largest contributions come from how late the accounts were
certified (18%), the equity ratio (15%) and cash relative to assets (14%). Observed bankruptcy rates by
equity ratio peak at 12.7% for ratios from -1 to -0.25 and fall to 0.71% at 0.6 to 0.9, then rise slightly
to 1.06% at 0.9 to 1, so even very high equity is not the safest group. Shares are for this model only;
related features split the credit between them.

**Stage 2b: do the probabilities hold in a later year?** The plan was fixed first and run once: train on
2021, learn the calibration on 2022, test on 2023 (300,480 companies, 8,615 bankruptcies).

| On reports filed in 2023 | Result |
|---|---|
| Ranking, ROC-AUC of the stage 1 model | 0.845 (0.842 to 0.849), against 0.858 on 2022 |
| Average predicted risk, no calibration | 1.54%, against 2.87% observed |
| Average predicted risk, calibrated on 2022 | 1.98% to 1.99%, still against 2.87% observed |

Calibrating on 2022 gives a small gain in Brier skill (0.065 without it, 0.077 to 0.080 with a shift, Platt
scaling or isotonic regression), but cannot predict that the bankruptcy rate keeps rising. Shifting by the
2023 rate, which is a diagnostic and not a method, brings the riskiest fifth to 9.65% against 9.99%
observed. So most of the remaining error is the changed base rate, not the shape of the model. In practice
the average level has to be re-anchored to current conditions every year.

**Stage 2c: competing risks.** A company that did not go bankrupt may still have merged or been liquidated.
One multiclass model (trained on 2021, nothing tuned) predicts survived, bankruptcy, merger and liquidation
within 36 months, tested on 2022 and 2023.

- **Bankruptcy ranking barely changes:** 0.855 against 0.858 on 2022 and 0.841 against 0.845 on 2023,
  slightly worse each time (paired difference -0.003 and -0.005, intervals exclude zero).
- **Other exits can be ranked, modestly:** ROC-AUC 0.75 for mergers and 0.78 for liquidations, and their
  average predicted rates are close to the observed ones (2023: 4.70% against 5.26%, 1.74% against 1.91%).
- **"Safest" does not mean "still exists":** in the fifth with the lowest predicted bankruptcy risk,
  0.16% went bankrupt in 2023 but 3.5% merged or were liquidated.
- **The plan expected the outcomes to depend on different features. That was only partly true:** days to
  certificate, turnover and cash rank high for all three, and the equity ratio appears in two versions
  that share the credit. Differences in the shares are small and should not be over-read.

**Stage 2d: conformal prediction.** A company is flagged when its score is at least a threshold learned from
the scores of bankrupt companies in an earlier year (split conformal prediction, calibrated within the bankrupt
class). If those scores behave the same in the later year, the stated share of bankrupt companies is flagged,
whatever the bankruptcy rate. The plan, with what was expected, was committed first.

| Target share of bankrupt companies flagged | Flagged in 2023, calibrated on 2022 | Companies flagged | Of those, went bankrupt |
|---|---|---|---|
| 50% | 45.5% | 8.1% | 16.0% |
| 80% | 76.6% | 25.6% | 8.6% |
| 90% | 88.5% | 39.9% | 6.4% |
| 95% | 94.2% | 52.4% | 5.2% |

- **Valid inside a year:** calibrating on half of the 2022 bankrupt companies and testing on the other half
  gave 50.0%, 81.1%, 91.5% and 95.8%, within sampling error.
- **Nearly valid a year later:** 0.8 to 4.5 points below target, with the 95% intervals just below the targets.
  This is the contrast with stage 2b: the recall held up while the average probability did not.
- **Not equal for everyone:** at a 90% target, 92.6% of bankrupt companies under 3 years old were flagged but
  81.4% of those over 10 years, and 89.9% in the smallest third by size against 84.8% in the largest. The
  guarantee is on average, not in every group.
- **It does not make the model more precise.** It states the price of a recall target: catching 90% means
  flagging about 40% of all companies.

**Stage 3: does the management report text add anything?** The narrative between the headings
"Förvaltningsberättelse" and "Resultaträkning" is read from the reports (`src/text_extract.py`), turned into
word and word-pair weights (TF-IDF) and scored by a logistic regression. The figures-plus-text model adds that
score as one extra feature, with out-of-fold scores for the training rows. A third of the weekly files was used
(about 51,000 companies and 831 bankruptcies for training), all models see the same rows, and the plan was
committed before the results.

| Reports filed in | Figures only | Text only | Figures and text | Paired difference (95% interval) |
|---|---|---|---|---|
| 2022 (77,310 companies, 1,572 bankruptcies) | 0.853 | 0.781 | 0.859 | +0.006 (0.000 to +0.011) |
| 2023 (102,047 companies, 2,941 bankruptcies) | 0.845 | 0.782 | 0.856 | +0.011 (+0.007 to +0.014) |

- **A real but small lift:** clear in 2023 and borderline in 2022. Brier skill rose from 0.073 to 0.083 on 2023.
- **Text alone ranks better than I expected** (the plan said 0.60 to 0.75). The strongest words for higher risk are
  restaurant, construction, renovation, transport and "kontrollbalansräkning" (control balance sheet); for lower
  risk dividend, consulting, IT, securities and education. So it mostly tells the industry, which the figures lack.
- **Words can stand in for something else:** a place name also ranks among the high-risk words, and company
  names ending in "Sverige AB" appear. These are not causes. Whether a plain industry code would give the same
  lift is not tested here.
- **The plan's other expectation held only partly:** the 2023 gain is just above the 0.01 the plan guessed.

## Known limitations

- **Selection bias:** only digital filers. Of limited companies alive on 2022-01-01, 35% filed digitally
  that year. They went bankrupt 2022 to 2024 at 1.16%, the others at 4.05%, and only 13% of bankruptcies
  have a report (`checks/coverage_full.py`).
- **Not strictly point-in-time:** training outcomes run to 2024 and later, which was not known in 2022.
  60% of 2022 test companies are also in training; scoring each one with a model that never saw it changes
  LightGBM from 0.858 to 0.857.
- **The bankruptcy rate drifts:** 1.60% (2021), 1.98% (2022) and 2.87% (2023) in the data, and the share of
  companies filing digitally rose from 26% to 35% between 2021 and 2022. Part of the rise may come from the
  label rule below; for 2023 this is not quantified.
- **Late-ending bankruptcies are labelled 0.** The company file keeps a bankruptcy's start date only while
  it is open. One that ended more than 12 months after the window counts as survived, though a slow one may
  have started inside it. 1.79% of 2021 rows and 0.49% of 2022 rows are in this situation; most are
  probably correct. This explains at most about half of the rise from 2021 to 2022: bankruptcies that ended
  inside the window rose from 1.49% to 1.68% of rows (fully observed in both), those still open on
  2026-12-14 from 0.10% to 0.30%, and only the second kind can be understated for the older cohort.
- **Status is as of one date** (the company file of 2026-12-14). A concluded bankruptcy may already have been
  running when the report was certified, and this cannot be seen.
- **Late certification is the strongest feature.** Checked for timing leakage: leaving out bankruptcies with
  no start date that ended within a year of the report gives 0.856, and leaving out the feature gives 0.839.
- **The text experiment uses a third of the reports** and 831 training bankruptcies, so the intervals are
  wide and the figures-only model is a little weaker than in stage 1. Only the paired comparison counts.
- **Time to event is not modelled.** Outcomes are measured at a fixed 36-month horizon.
- **Untuned models:** fixed settings, never adjusted to any result. The test years were not used to choose
  settings.
- **`equity_below_half_share_capital` is a simplification** of the legal control balance sheet test.

## Quick start

Without any data, to run the 28 tests on made-up reports:

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt   # on macOS LightGBM also needs: brew install libomp
.venv/bin/python -m pytest -q
```

To rebuild everything, get the free data from Bolagsverket's open data pages
([annual reports](https://vardefulla-datamangder.bolagsverket.se/arsredovisningar/),
[company register file](https://bolagsverket.se/apierochoppnadata/hamtaforetagsinformation/nedladdningsbarafiler.2517.html))
and put the company file at `data/raw/bolagsverket_bulkfil.zip`. The annual report files are streamed, parsed
and deleted one at a time, so only the small Parquet results are kept:

```bash
.venv/bin/python src/ingest_reports.py --fetch-year 2021   # about 11 GB downloaded
.venv/bin/python src/ingest_reports.py --fetch-year 2022   # about 14.5 GB
.venv/bin/python src/ingest_reports.py --fetch-year 2023   # 207 weekly files
# for stage 3, the same weekly files again as management report text (a third of each year was used):
.venv/bin/python src/ingest_reports.py --fetch-year 2021 --max-files 44 --text
.venv/bin/python src/ingest_reports.py --fetch-year 2022 --max-files 54 --text
.venv/bin/python src/ingest_reports.py --fetch-year 2023 --max-files 69 --text
./run.sh                                                   # tests, company file, dbt build and tests, all stages
```

**Careful:** streamed downloads are not kept, so rebuilding the Parquet files means downloading them again.
Copy them elsewhere first. Weekly files already turned into Parquet are skipped. Close any notebook that has
the database open before `run.sh`.

To look at the recorded runs:

```bash
MLFLOW_DISABLE_TELEMETRY=true .venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Data and privacy

- Source: Bolagsverket's free high-value datasets (annual reports in iXBRL, and the company register file).
- The text stays on the computer that ran the experiment (`data/processed/text`, not in this repository). Digits are dropped and rare words ignored, and signatory names are not part of the cut text.
- Only limited companies are processed. The raw company file also holds sole traders, whose ID is their
  personal number, so only limited companies are kept and only IDs, dates and status codes: no names,
  addresses or descriptions. Signatory names in the reports are never extracted.
- The raw files and the Parquet files are not in this repository, and it holds no company-level
  predictions or scores. It is a method demonstration, not credit advice or a rating of any company.

## Decisions worth understanding

1. **Observation date is the certificate date**, not the fiscal year end: the figures were not public before
   it. It is a lower bound for the filing date, which the files used here do not give.
2. **Periods are matched by date, not by context name.** Programs write `balans0` or `BALANS0`.
3. **The most precise value wins.** The multi-year overview repeats figures rounded to thousands.
4. **The parser checks itself.** The printed equity ratio must match one computed from the parsed figures,
   counting 79.4% of untaxed reserves as equity. The build fails above 5% mismatch (1.3 to 1.6% so far).
5. **A concluded bankruptcy has only an end date.** Companies whose bankruptcy ended within 12 months after
   the window are marked unclear and left out of the main result; `train.py` also reports both other choices.
6. **A cohort is a filing year** (all reports filed in it, late ones included), taken from the Parquet file name.
7. **Each later stage was planned before it was run.** The plan, with what was expected, is in the script's
   header and was committed first; test years are not used to choose settings.

## How this was built

Built with Claude Code, an AI coding assistant. The design decisions above, the data checks and the written
plans are what make the results checkable; the commit history shows each plan before its results.

## Next

1. Re-anchoring the average level to current conditions.
2. How much of the text lift is just industry (a plain industry code as the comparison), and whether a language model reading the text into fixed fields adds more than word weights.

## Licence

MIT, see [LICENSE](LICENSE).

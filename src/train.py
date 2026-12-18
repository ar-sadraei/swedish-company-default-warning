"""Train and compare three bankruptcy models on the dbt table fct_observation.

With two or more filing years that each hold enough bankruptcies, the last year is
the test set. A cohort is every report filed in a year, late filers included. With one year (the sample) it falls back to cross-validation, which shows
that the pipeline works but says nothing about performance on a later period.

Note for later: even the year split is not strictly point-in-time, because a training
company's 3-year outcome window overlaps the test year.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
REPORT = ROOT / "reports" / "stage1_results.md"
MIN_EVENTS_PER_YEAR = 30
SEED = 7

# feature -> bounds. Fixed bounds (not learned from data) tame extreme ratios without leakage.
FEATURES = {
    "company_age_years": (0, 150),
    "days_to_certificate": (0, 1500),
    "fiscal_year_months": (1, 18),
    "log_total_assets": (0, 30),
    "equity_ratio": (-5, 1),
    "adjusted_equity_ratio": (-5, 1),
    "return_on_assets": (-5, 5),
    "cash_to_assets": (0, 1),
    "current_liabilities_to_assets": (0, 5),
    "turnover_to_assets": (0, 20),
    "asset_growth": (-1, 10),
    "equity_change_to_assets": (-5, 5),
    "is_loss": (0, 1),
    "two_years_of_losses": (0, 1),
    "has_negative_equity": (0, 1),
    "equity_below_half_share_capital": (0, 1),
    "employees": (0, 10_000),
}


def load(ambiguous: str = "drop", min_days_to_end: int = 0, with_exit_type: bool = False):
    """ambiguous: rows whose bankruptcy ended just after the window. 'drop', 'negative' or 'positive'.
    min_days_to_end: leave out bankruptcies with no start date that ended this soon after the report.
    with_exit_type: also return how the company left the register (or 'none') as a fifth array."""
    columns = ["orgnr", "filing_year", "label", "is_ambiguous", "days_to_end_without_start", *FEATURES]
    if with_exit_type:
        columns.append("exit_type")
    with duckdb.connect(str(WAREHOUSE), read_only=True) as db:
        data = db.sql(
            f"select {', '.join(columns)} from fct_observation order by observation_id"
        ).fetchnumpy()
    matrix = np.column_stack([
        np.clip(np.ma.filled(np.ma.asarray(data[name], dtype=float), np.nan), *bounds)
        for name, bounds in FEATURES.items()
    ])
    unsure = np.asarray(data["is_ambiguous"], dtype=bool)
    label = np.where(unsure & (ambiguous == "positive"), 1, np.asarray(data["label"], dtype=int))
    keep = ~unsure if ambiguous == "drop" else np.ones(len(label), dtype=bool)
    gap = np.ma.filled(np.ma.asarray(data["days_to_end_without_start"], dtype=float), np.inf)
    keep &= gap > min_days_to_end
    result = (matrix[keep], label[keep], np.asarray(data["filing_year"])[keep], np.asarray(data["orgnr"])[keep])
    return result + (np.asarray(data["exit_type"])[keep],) if with_exit_type else result


def cross_predict(build, columns, x, y, folds):
    predicted = np.full(len(y), np.nan)
    for train, test in folds:
        model = build().fit(x[np.ix_(train, columns)], y[train])
        predicted[test] = model.predict_proba(x[np.ix_(test, columns)])[:, 1]
    return predicted


def logistic():
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(max_iter=5000),
    )


def boosted():
    # Deliberately small and untuned: few bankruptcies make tuning easy to overfit.
    return LGBMClassifier(n_estimators=200, learning_rate=0.02, num_leaves=7, min_child_samples=100,
                          reg_lambda=5.0, random_state=SEED, verbose=-1)


MODELS = {
    "Equity ratio only (logistic)": (logistic, [list(FEATURES).index("adjusted_equity_ratio")]),
    "All features, logistic": (logistic, list(range(len(FEATURES)))),
    "All features, LightGBM": (boosted, list(range(len(FEATURES)))),
}


def split(y, years, groups):
    """Return (description, list of (train_index, test_index))."""
    good = [year for year in sorted(set(years)) if y[years == year].sum() >= MIN_EVENTS_PER_YEAR]
    if len(good) >= 2:
        last = good[-1]
        return (f"later-cohort test: trained on reports filed before {last}, tested on reports filed in {last}",
                [(np.flatnonzero(years < last), np.flatnonzero(years == last))])
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(y, y, groups)
    return "5-fold cross-validation within one filing year (not a test on a later period)", list(folds)


def auc_interval(y, p, resamples=500):
    rng = np.random.default_rng(SEED)
    scores = []
    for _ in range(resamples):
        pick = rng.integers(0, len(y), len(y))
        if 0 < y[pick].sum() < len(y):
            scores.append(roc_auc_score(y[pick], p[pick]))
    return np.percentile(scores, [2.5, 97.5])


def auc_difference(y, first, second, resamples=500):
    """Paired bootstrap: both models are scored on the same resampled companies."""
    rng = np.random.default_rng(SEED)
    scores = []
    for _ in range(resamples):
        pick = rng.integers(0, len(y), len(y))
        if 0 < y[pick].sum() < len(y):
            scores.append(roc_auc_score(y[pick], first[pick]) - roc_auc_score(y[pick], second[pick]))
    return roc_auc_score(y, first) - roc_auc_score(y, second), np.percentile(scores, [2.5, 97.5])


def main() -> None:
    x, y, years, groups = load()
    description, folds = split(y, years, groups)
    tested = np.concatenate([test for _, test in folds])

    lines = [
        f"# Stage 1 results ({date.today()})", "",
        f"- Observations: {len(y):,}; bankrupt within 36 months: {y.sum()} ({100 * y.mean():.2f}%)",
        f"- Evaluation: {description}", "",
        "| Model | ROC-AUC (95% interval) | Average precision | Brier skill | Mean predicted | Observed |",
        "|---|---|---|---|---|---|",
    ]
    calibration = {}
    for name, (build, columns) in MODELS.items():
        predicted = cross_predict(build, columns, x, y, folds)
        yt, pt = y[tested], predicted[tested]
        low, high = auc_interval(yt, pt)
        # Brier skill: 0 is no better than giving everyone the average rate, 1 is perfect.
        skill = 1 - brier_score_loss(yt, pt) / brier_score_loss(yt, np.full(len(yt), yt.mean()))
        lines.append(f"| {name} | {roc_auc_score(yt, pt):.3f} ({low:.3f} to {high:.3f}) | "
                     f"{average_precision_score(yt, pt):.3f} | {skill:.3f} | {100 * pt.mean():.2f}% | "
                     f"{100 * yt.mean():.2f}% |")
        calibration[name] = (yt, pt)

    yt, boosted_p = calibration["All features, LightGBM"]
    difference, (low, high) = auc_difference(yt, boosted_p, calibration["All features, logistic"][1])
    lines += ["", f"LightGBM minus logistic ROC-AUC on the same companies: {difference:+.3f} "
                  f"(95% interval {low:+.3f} to {high:+.3f})."]

    # A company often files in both years, with similar figures and the same fate.
    # Hold companies out a fifth at a time: each test company is scored by a model that
    # never saw it, and the training companies stay a representative mix.
    part = np.unique(groups, return_inverse=True)[1]
    part = np.random.default_rng(SEED).permutation(part.max() + 1)[part] % 5
    unseen = [(train[part[train] != k], test[part[test] == k]) for train, test in folds for k in range(5)]
    shared = np.isin(groups[tested], np.concatenate([groups[train] for train, _ in folds])).mean()
    lines += ["", "## Same companies in training and test", "",
              f"{100 * shared:.0f}% of test companies also appear in training. Scores when each test company "
              "is scored by a model that never saw it:",
              "", "| Model | ROC-AUC, all | ROC-AUC, company unseen |", "|---|---|---|"]
    for name, (build, columns) in MODELS.items():
        p_unseen = cross_predict(build, columns, x, y, unseen)
        lines.append(f"| {name} | {roc_auc_score(*calibration[name]):.3f} | "
                     f"{roc_auc_score(y[tested], p_unseen[tested]):.3f} |")

    lines += ["", "## Calibration by fifth of predicted risk", "",
              "| Model | Fifth | Mean predicted | Observed | Bankruptcies |", "|---|---|---|---|---|"]
    for name, (yt, pt) in calibration.items():
        for number, part in enumerate(np.array_split(np.argsort(pt, kind="stable"), 5), 1):
            lines.append(f"| {name} | {number} | {100 * pt[part].mean():.2f}% | "
                         f"{100 * yt[part].mean():.2f}% | {yt[part].sum()} |")

    lines += ["", "## How much the unclear rows matter", "",
              "A bankruptcy that ended within 12 months after the window may have started inside it.", "",
              "| Unclear rows treated as | Rows | Bankruptcies | LightGBM ROC-AUC |", "|---|---|---|---|"]
    build, columns = MODELS["All features, LightGBM"]
    for choice, label in (("drop", "left out (main result)"), ("negative", "not bankrupt"), ("positive", "bankrupt")):
        xa, ya, years_a, groups_a = load(choice)
        folds_a = split(ya, years_a, groups_a)[1]
        tested_a = np.concatenate([test for _, test in folds_a])
        pa = cross_predict(build, columns, xa, ya, folds_a)
        lines.append(f"| {label} | {len(ya):,} | {ya.sum()} | {roc_auc_score(ya[tested_a], pa[tested_a]):.3f} |")

    lines += ["", "## Is late certification a real signal or a leak?", "",
              "A bankruptcy with no start date may already have been running when the report was certified.", "",
              "| LightGBM variant | Rows | Bankruptcies | ROC-AUC |", "|---|---|---|---|"]
    every = list(range(len(FEATURES)))
    without = [i for i, name in enumerate(FEATURES) if name != "days_to_certificate"]
    for label, min_days, columns_v in (
        ("main result", 0, every),
        ("leaving out bankruptcies that ended within 365 days, start unknown", 365, every),
        ("without days_to_certificate", 0, without),
        ("both", 365, without),
    ):
        xv, yv, years_v, groups_v = load(min_days_to_end=min_days)
        folds_v = split(yv, years_v, groups_v)[1]
        tested_v = np.concatenate([test for _, test in folds_v])
        pv = cross_predict(boosted, columns_v, xv, yv, folds_v)
        lines.append(f"| {label} | {len(yv):,} | {yv.sum()} | {roc_auc_score(yv[tested_v], pv[tested_v]):.3f} |")

    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n")
    print(REPORT.read_text())


if __name__ == "__main__":
    main()

"""Stage 2b: can the probabilities be fixed, and does the fix hold on a year it has not seen?

Plan, written and committed before the 2023 results were looked at. 2023 is used once.

* Model: LightGBM with the fixed stage 1 settings, trained on reports filed in 2021 only,
  so it is the same model as stage 1.
* Calibration maps are learned on 2022 only: none, shift (one number so the average matches
  the 2022 rate), Platt (slope and intercept on the log-odds) and isotonic (a step function).
* Test: reports filed in 2023. Measures: ROC-AUC, Brier score, average predicted against
  observed, and predicted against observed by fifth of risk.
* Brier skill compares with giving every company the 2022 rate, which is what was known.
* Reported but not used to choose anything: a diagnostic shift that uses the 2023 rate (how much
  of the error is only the changed base rate), and a model retrained on 2021 and 2022 together.
* Which calibration method to prefer is decided by this plan's measures, not by trying more.
"""

from __future__ import annotations

from datetime import date

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

import train as t

REPORT = t.ROOT / "reports" / "stage2b_calibration.md"


def clipped(score):
    return np.clip(score, 1e-6, 1 - 1e-6)


def fit_shift(score, y):
    z = logit(clipped(score))
    shift = brentq(lambda b: expit(z + b).mean() - y.mean(), -10, 10)
    return (lambda s: expit(logit(clipped(s)) + shift)), {"shift": round(float(shift), 3)}


def fit_platt(score, y):
    model = LogisticRegression(C=1e6, max_iter=1000).fit(logit(clipped(score)).reshape(-1, 1), y)
    return (lambda s: model.predict_proba(logit(clipped(s)).reshape(-1, 1))[:, 1]), \
        {"slope": round(float(model.coef_[0, 0]), 3), "intercept": round(float(model.intercept_[0]), 3)}


def fit_isotonic(score, y):
    model = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(score, y)
    return model.predict, {}


def measures(y, p, reference_rate):
    brier = brier_score_loss(y, p)
    return {"auc": roc_auc_score(y, p), "brier": brier,
            "skill": 1 - brier / brier_score_loss(y, np.full(len(y), reference_rate)),
            "mean_predicted": float(p.mean()), "observed": float(y.mean())}


def fifths(y, p):
    return [(p[part].mean(), y[part].mean()) for part in np.array_split(np.argsort(p, kind="stable"), 5)]


def main() -> None:
    x, y, years, _ = t.load()
    train, calibrate, test = years == 2021, years == 2022, years == 2023
    if not (train.any() and calibrate.any() and test.any()):
        raise SystemExit("needs reports filed in 2021, 2022 and 2023")
    rate_cal = y[calibrate].mean()

    model = t.boosted().fit(x[train], y[train])
    score_cal, score_test = (model.predict_proba(x[m])[:, 1] for m in (calibrate, test))

    rows = {"None (stage 1 model as it is)": (score_test, {})}
    for name, fit in (("Shift", fit_shift), ("Platt", fit_platt), ("Isotonic", fit_isotonic)):
        mapping, settings = fit(score_cal, y[calibrate])
        rows[name] = (mapping(score_test), settings)
    shifted, oracle = fit_shift(score_test, y[test])  # diagnostic only: uses the 2023 outcomes
    rows["Diagnostic: shift using the 2023 rate (not a method)"] = (shifted(score_test), oracle)
    both = t.boosted().fit(x[train | calibrate], y[train | calibrate])
    rows["Secondary: retrained on 2021 and 2022, no mapping"] = (both.predict_proba(x[test])[:, 1], {})

    results = {name: measures(y[test], p, rate_cal) for name, (p, _) in rows.items()}
    low, high = t.auc_interval(y[test], score_test)

    lines = [f"# Stage 2b: calibration across years ({date.today()})", "",
             "Plan: see the top of `src/calibrate.py` (written before the 2023 results were seen).", "",
             "| Filing year | Role | Rows | Bankruptcies | Rate |", "|---|---|---|---|---|"]
    for label, mask in (("2021", train), ("2022", calibrate), ("2023", test)):
        role = {"2021": "train", "2022": "learn the calibration", "2023": "test (used once)"}[label]
        lines.append(f"| {label} | {role} | {mask.sum():,} | {int(y[mask].sum()):,} | {100 * y[mask].mean():.2f}% |")
    lines += ["", f"ROC-AUC of the stage 1 model on 2023: {results['None (stage 1 model as it is)']['auc']:.3f} "
                  f"(95% interval {low:.3f} to {high:.3f}).", "",
              "| Calibration | Settings | ROC-AUC | Brier | Brier skill | Mean predicted | Observed |",
              "|---|---|---|---|---|---|---|"]
    for name, (_, settings) in rows.items():
        r = results[name]
        lines.append(f"| {name} | {settings or ''} | {r['auc']:.3f} | {r['brier']:.4f} | {r['skill']:.3f} | "
                     f"{100 * r['mean_predicted']:.2f}% | {100 * r['observed']:.2f}% |")
    lines += ["", "## Predicted against observed, by fifth of risk (2023)", "",
              "| Calibration | Fifth | Predicted | Observed |", "|---|---|---|---|"]
    for name, (p, _) in rows.items():
        for number, (pred, obs) in enumerate(fifths(y[test], p), 1):
            lines.append(f"| {name} | {number} | {100 * pred:.2f}% | {100 * obs:.2f}% |")
    REPORT.write_text("\n".join(lines) + "\n")
    print(REPORT.read_text())

    import track
    for name, (_, settings) in rows.items():
        track.log_run(f"2b {name}", {"calibration": name, **settings, "train": "2021", "calibrated_on": "2022",
                                     "test": "2023"},
                      {k: float(v) for k, v in results[name].items()}, [REPORT], tags={"stage": "2b"})


if __name__ == "__main__":
    main()

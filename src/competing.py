"""Stage 2c: competing risks. A company can leave in other ways than bankruptcy.

Stage 1 gives every company that did not go bankrupt the label "survived", but some of them
merged into another company or were liquidated. This stage predicts all four outcomes within
36 months of the report: survived, bankruptcy, merger, liquidation (other exits included).

Plan, written and committed before the results were looked at:

* One LightGBM multiclass model with the stage 1 settings, trained on reports filed in 2021.
  Nothing is tuned.
* Evaluated on the same rows as stage 1, for reports filed in 2022 and in 2023. Both years have
  already been used (2022 for stage 1 and calibration, 2023 once for stage 2b), so no choice is made
  from these results: they are reported as they come.
* Questions: (1) does the bankruptcy ranking change compared with the stage 1 binary model
  (paired ROC-AUC difference); (2) can mergers and liquidations be ranked, and which features
  drive each; (3) how many of the companies the binary view calls safest still leave the register.
* Before running, I expect: the bankruptcy ranking changes little (difference within 0.01),
  mergers and liquidations depend on other features than bankruptcy does, and the safest fifth
  by bankruptcy risk still has a clear share of exits by merger or liquidation.
* Time to event is not modelled: the company file gives an end date for every exit, but the start
  date of a concluded bankruptcy is missing, so the outcomes are measured at a fixed 36-month horizon.
"""

from __future__ import annotations

from datetime import date

import numpy as np
from sklearn.metrics import roc_auc_score

import train as t

REPORT = t.ROOT / "reports" / "stage2c_competing_risks.md"
CAUSES = ["survived", "bankruptcy", "merger", "liquidation or other exit"]
TEST_YEARS = (2022, 2023)
SHAP_ROWS = 100_000


def to_cause(exit_type: np.ndarray) -> np.ndarray:
    """Exit type from the warehouse to a class number in CAUSES."""
    mapping = {"none": 0, "bankruptcy": 1, "merger": 2, "liquidation": 3, "other_exit": 3}
    return np.array([mapping[value] for value in exit_type], dtype=int)


def contribution_block(raw: np.ndarray, cause: int, features: int) -> np.ndarray:
    """LightGBM multiclass contributions come class by class, each with a trailing base value."""
    start = cause * (features + 1)
    return raw[:, start:start + features]


def main() -> None:
    x, y, years, _, exits = t.load(with_exit_type=True)
    cause = to_cause(exits)
    train = years == 2021
    names = list(t.FEATURES)

    binary = t.boosted().fit(x[train], y[train])
    multi = t.boosted().fit(x[train], cause[train])
    assert list(multi.classes_) == [0, 1, 2, 3]

    lines = [f"# Stage 2c: competing risks ({date.today()})", "",
             "Plan: see the top of `src/competing.py` (written before the results were seen).",
             "One multiclass LightGBM trained on reports filed in 2021, stage 1 settings, nothing tuned.", ""]
    for year in TEST_YEARS:
        mask = years == year
        yt, ct = y[mask], cause[mask]
        probs = multi.predict_proba(x[mask])
        p_binary = binary.predict_proba(x[mask])[:, 1]
        difference, (low, high) = t.auc_difference(yt, probs[:, 1], p_binary)

        lines += [f"## Reports filed in {year}", "",
                  f"{mask.sum():,} companies. Outcome within 36 months: " +
                  ", ".join(f"{name} {100 * (ct == k).mean():.2f}%" for k, name in enumerate(CAUSES)) + ".", "",
                  "| Outcome | ROC-AUC | Average predicted | Observed | Riskiest fifth, predicted | Riskiest fifth, observed |",
                  "|---|---|---|---|---|---|"]
        for k in (1, 2, 3):
            top = np.argsort(probs[:, k], kind="stable")[-len(ct) // 5:]
            lines.append(f"| {CAUSES[k]} | {roc_auc_score(ct == k, probs[:, k]):.3f} | {100 * probs[:, k].mean():.2f}% | "
                         f"{100 * (ct == k).mean():.2f}% | {100 * probs[top, k].mean():.2f}% | "
                         f"{100 * (ct[top] == k).mean():.2f}% |")
        lines += ["", f"Bankruptcy ranking, multiclass minus stage 1 binary model: ROC-AUC "
                      f"{roc_auc_score(yt, probs[:, 1]):.3f} against {roc_auc_score(yt, p_binary):.3f}, difference "
                      f"{difference:+.3f} (95% interval {low:+.3f} to {high:+.3f}).", ""]

        safest = np.argsort(probs[:, 1], kind="stable")[:len(ct) // 5]
        lines += ["The fifth of companies with the lowest predicted bankruptcy risk, and what happened to them:", "",
                  "| Outcome | Share of that fifth |", "|---|---|"]
        lines += [f"| {name} | {100 * (ct[safest] == k).mean():.2f}% |" for k, name in enumerate(CAUSES)]
        lines.append("")

    mask = np.flatnonzero(years == TEST_YEARS[-1])
    pick = np.random.default_rng(t.SEED).choice(mask, min(SHAP_ROWS, len(mask)), replace=False)
    raw = multi.predict(x[pick], pred_contrib=True)
    lines += [f"## What drives each outcome (reports filed in {TEST_YEARS[-1]}, {len(pick):,} random companies)", "",
              "Share of the total mean absolute contribution (log-odds). Top five features per outcome.", "",
              "| Outcome | Features |", "|---|---|"]
    top_features = {}
    for k in (1, 2, 3):
        importance = np.abs(contribution_block(raw, k, len(names))).mean(axis=0)
        order = np.argsort(importance)[::-1][:5]
        top_features[CAUSES[k]] = [names[i] for i in order]
        lines.append(f"| {CAUSES[k]} | " + ", ".join(f"{names[i]} {100 * importance[i] / importance.sum():.0f}%"
                                                      for i in order) + " |")

    REPORT.write_text("\n".join(lines) + "\n")
    print(REPORT.read_text())

    import track
    track.log_run("2c multiclass competing risks", {"classes": ",".join(CAUSES), "train": "2021", "tests": "2022,2023",
                                                      "seed": t.SEED, **multi.get_params()},
                  {}, [REPORT], tags={"stage": "2c"}, model=multi)


if __name__ == "__main__":
    main()

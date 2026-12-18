"""Stage 2d: conformal prediction. A flag rule with a stated guarantee instead of a raw score.

Method: split conformal prediction, calibrated separately for the bankrupt class (class-conditional,
also called Mondrian). Take the stage 1 LightGBM score of every company that went bankrupt in the
calibration year. Flag a new company when its score is at least the k-th smallest of those scores, with
k = floor(alpha * (n + 1)). If the scores of bankrupt companies are exchangeable between the calibration
year and the new year, at least a share 1 - alpha of the bankrupt companies are flagged. It does not
depend on the bankruptcy rate, which is why it is a candidate for a setting where that rate keeps rising.

Plan, written and committed before the results were looked at:

* Model: the stage 1 LightGBM, trained on reports filed in 2021. Nothing is tuned.
* Check 1, validity inside one year: calibrate on a random half of the 2022 bankrupt companies, test on the
  other half. Coverage should match the target within sampling error.
* Check 2, the real test: calibrate on all 2022 bankrupt companies, test on 2023. Report the share of 2023
  bankrupt companies flagged, and what flagging costs: the share of all companies flagged and the share of
  flagged companies that went bankrupt.
* Check 3, who is covered: the same coverage within size groups (cut at thirds of 2022) and age groups.
* Targets: 50%, 80%, 90% and 95% of bankrupt companies. No target is picked from the results.
* Before running, I expect: check 1 within 1.5 points of target; check 2 a few points below target (under 5)
  because the ranking was slightly worse in 2023 than in 2022; coverage differing by more than 5 points
  between at least two size or age groups, since the guarantee holds on average, not in every group.
* With this many calibration bankruptcies the threshold is almost the plain quantile. The value is the stated
  guarantee, and the test of whether it survives a year later.
"""

from __future__ import annotations

from datetime import date

import numpy as np

import train as t

REPORT = t.ROOT / "reports" / "stage2d_conformal.md"
TARGETS = (0.5, 0.8, 0.9, 0.95)
AGE_BANDS = (3, 10)  # years: under 3, 3 to 10, over 10


def threshold(scores: np.ndarray, target: float) -> float:
    """Flag a company whose score is at least this. Guarantees `target` coverage if scores are exchangeable."""
    alpha = 1 - target
    k = int(np.floor(alpha * (len(scores) + 1)))
    return -np.inf if k < 1 else float(np.sort(scores)[k - 1])


def coverage_interval(hits: int, n: int) -> tuple[float, float]:
    """Normal-approximation 95% interval for a share, in percent."""
    p = hits / n
    half = 1.96 * np.sqrt(p * (1 - p) / n)
    return 100 * max(0.0, p - half), 100 * min(1.0, p + half)


def main() -> None:
    x, y, years, _ = t.load()
    names = list(t.FEATURES)
    size, age = x[:, names.index("log_total_assets")], x[:, names.index("company_age_years")]
    train, y22, y23 = years == 2021, years == 2022, years == 2023
    model = t.boosted().fit(x[train], y[train])
    score = np.full(len(y), np.nan)
    for mask in (y22, y23):
        score[mask] = model.predict_proba(x[mask])[:, 1]

    rng = np.random.default_rng(t.SEED)
    bankrupt22 = np.flatnonzero(y22 & (y == 1))
    half = rng.permutation(bankrupt22)
    first, second = half[: len(half) // 2], half[len(half) // 2:]

    lines = [f"# Stage 2d: conformal prediction ({date.today()})", "",
             "Plan: see the top of `src/conformal.py` (written before the results were seen).", "",
             "A company is flagged when its stage 1 score is at least a threshold learned from the scores of "
             "bankrupt companies in an earlier year. The target is the share of bankrupt companies flagged.", ""]

    lines += ["## Check 1: validity inside 2022", "",
              f"Threshold from {len(first):,} randomly chosen 2022 bankrupt companies; coverage measured on the other "
              f"{len(second):,}. Workload measured on all 2022 companies that were not used.", "",
              "| Target | Bankrupt flagged (95% interval) | Companies flagged | Flagged that went bankrupt |",
              "|---|---|---|---|"]
    others = np.flatnonzero(y22 & ~np.isin(np.arange(len(y)), first))
    for target in TARGETS:
        cut = threshold(score[first], target)
        hits = int((score[second] >= cut).sum())
        low, high = coverage_interval(hits, len(second))
        flagged = score[others] >= cut
        lines.append(f"| {100 * target:.0f}% | {100 * hits / len(second):.1f}% ({low:.1f} to {high:.1f}) | "
                     f"{100 * flagged.mean():.1f}% | {100 * y[others][flagged].mean():.1f}% |")

    lines += ["", "## Check 2: calibrated on 2022, tested on 2023", "",
              f"Threshold from all {len(bankrupt22):,} bankrupt companies filed in 2022. "
              f"Tested on {int(y[y23].sum()):,} bankrupt companies filed in 2023 ({int(y23.sum()):,} companies).", "",
              "| Target | Bankrupt flagged (95% interval) | Companies flagged | Flagged that went bankrupt |",
              "|---|---|---|---|"]
    bankrupt23 = y23 & (y == 1)
    cuts = {}
    for target in TARGETS:
        cuts[target] = cut = threshold(score[bankrupt22], target)
        hits = int((score[bankrupt23] >= cut).sum())
        low, high = coverage_interval(hits, int(bankrupt23.sum()))
        flagged = score[y23] >= cut
        lines.append(f"| {100 * target:.0f}% | {100 * hits / bankrupt23.sum():.1f}% ({low:.1f} to {high:.1f}) | "
                     f"{100 * flagged.mean():.1f}% | {100 * y[y23][flagged].mean():.1f}% |")

    cut = cuts[0.9]
    size_cuts = np.nanpercentile(size[y22], [100 / 3, 200 / 3])
    groups = {
        "size: smallest third": size < size_cuts[0], "size: middle third": (size >= size_cuts[0]) & (size < size_cuts[1]),
        "size: largest third": size >= size_cuts[1], f"age: under {AGE_BANDS[0]} years": age < AGE_BANDS[0],
        f"age: {AGE_BANDS[0]} to {AGE_BANDS[1]} years": (age >= AGE_BANDS[0]) & (age < AGE_BANDS[1]),
        f"age: over {AGE_BANDS[1]} years": age >= AGE_BANDS[1],
    }
    lines += ["", "## Check 3: who is covered (target 90%, calibrated on 2022, tested on 2023)", "",
              "| Group | Companies | Bankrupt | Bankrupt flagged (95% interval) | Companies flagged |",
              "|---|---|---|---|---|"]
    for name, group in groups.items():
        inside, bust = y23 & group, bankrupt23 & group
        if bust.sum() < 30:
            lines.append(f"| {name} | {int(inside.sum()):,} | {int(bust.sum())} | too few | |")
            continue
        hits = int((score[bust] >= cut).sum())
        low, high = coverage_interval(hits, int(bust.sum()))
        lines.append(f"| {name} | {int(inside.sum()):,} | {int(bust.sum()):,} | {100 * hits / bust.sum():.1f}% "
                     f"({low:.1f} to {high:.1f}) | {100 * (score[inside] >= cut).mean():.1f}% |")

    REPORT.write_text("\n".join(lines) + "\n")
    print(REPORT.read_text())

    import track
    track.log_run("2d conformal", {"calibrated_on": "2022", "tested_on": "2023", "targets": str(TARGETS)},
                  {f"threshold_{int(100 * k)}": float(v) for k, v in cuts.items()}, [REPORT], tags={"stage": "2d"})


if __name__ == "__main__":
    main()

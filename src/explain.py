"""Stage 2a: which features drive the LightGBM predictions, and in which direction?

Uses LightGBM's built-in TreeSHAP (`pred_contrib=True`), so no extra package is needed.
Contributions are in log-odds: positive pushes the predicted bankruptcy risk up.

The model is fitted on the training filing years only and explained on the test year.
This is descriptive. Nothing here is used to choose settings.
Only aggregates are written: no company identifiers and no per-company rows.
"""

from __future__ import annotations

from datetime import date

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import train as t  # noqa: E402

REPORT = t.ROOT / "reports" / "stage2_explanations.md"
FIGURE = t.ROOT / "reports" / "stage2_explanations.png"

# Fixed bins for the equity ratio (equity plus 79.4% of untaxed reserves, over total assets).
EQUITY_BINS = [-5, -1, -0.25, 0, 0.1, 0.3, 0.6, 0.9, 1.0]


def contributions(model, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature contributions (n, features) and the base value (n,), in log-odds."""
    raw = model.predict(x, pred_contrib=True)
    return raw[:, :-1], raw[:, -1]


def main() -> None:
    x, y, years, groups = t.load()
    description, folds = t.split(y, years, groups)
    (train, test), = folds
    names = list(t.FEATURES)

    model = t.boosted().fit(x[train], y[train])
    xt, yt = x[test], y[test]
    shap, base = contributions(model, xt)

    importance = np.abs(shap).mean(axis=0)
    share = importance / importance.sum()
    order = np.argsort(importance)[::-1]

    lines = [f"# Stage 2a: explanations ({date.today()})", "",
             f"- Model: LightGBM, settings as in stage 1. Evaluation set: {description.split(': ')[-1]}.",
             f"- Rows explained: {len(yt):,}. Contributions are in log-odds; positive raises the risk.", "",
             "## How much each feature matters", "",
             "Mean absolute contribution. Direction is the Spearman correlation between the feature value and "
             "its contribution (rows with a missing value left out): positive means higher values raise the risk.",
             "", "| Feature | Share of total | Direction |", "|---|---|---|"]
    for i in order:
        ok = ~np.isnan(xt[:, i])
        direction = "not used"  # the model never splits on it, so its contribution is always zero
        if ok.sum() > 1 and np.ptp(xt[ok, i]) > 0 and np.ptp(shap[ok, i]) > 0:
            direction = f"{spearmanr(xt[ok, i], shap[ok, i]).statistic:+.2f}"
        lines.append(f"| {names[i]} | {100 * share[i]:.1f}% | {direction} |")

    # Observed bankruptcy rates by equity ratio. This is the data, not the model:
    # it checks the claim that very high equity is not the safest group.
    column = names.index("adjusted_equity_ratio")
    values = xt[:, column]
    labels = [f"{a:g} to {b:g}" for a, b in zip(EQUITY_BINS[:-1], EQUITY_BINS[1:])] + ["missing"]
    rate, count, mean_shap = [], [], []
    for number in range(len(labels)):
        if number < len(labels) - 1:
            low, high = EQUITY_BINS[number], EQUITY_BINS[number + 1]
            pick = (values > low) & (values <= high) if number else (values >= low) & (values <= high)
        else:
            pick = np.isnan(values)
        count.append(int(pick.sum()))
        rate.append(100 * yt[pick].mean() if pick.any() else np.nan)
        mean_shap.append(shap[pick, column].mean() if pick.any() else np.nan)
    lines += ["", "## Equity ratio against observed bankruptcies", "",
              "| Equity ratio | Companies | Bankrupt (observed) | Mean contribution |", "|---|---|---|---|"]
    for label, n, r, s in zip(labels, count, rate, mean_shap):
        lines.append(f"| {label} | {n:,} | {r:.2f}% | {s:+.2f} |" if n else f"| {label} | 0 | n/a | n/a |")

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))
    top = order[:10][::-1]
    left.barh([names[i] for i in top], 100 * share[top], color="#3a6ea5")
    left.set_xlabel("Share of total contribution (%)")
    left.set_title("What drives the predictions")
    right.bar(range(len(labels)), rate, color="#3a6ea5")
    right.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    right.set_ylabel("Observed bankrupt within 36 months (%)")
    right.set_title("Equity ratio against outcome")
    figure.tight_layout()
    figure.savefig(FIGURE, dpi=130)

    REPORT.write_text("\n".join(lines) + "\n")
    print(REPORT.read_text())

    try:  # log to MLflow when it is available; the report above is the source of truth
        import track
        track.log_explanations(REPORT, FIGURE, dict(zip(names, importance.round(4))))
    except ImportError:
        pass


if __name__ == "__main__":
    main()

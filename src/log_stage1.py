"""Record the stage 1 models as MLflow runs: settings, scores and the fitted LightGBM.

Same split, settings and seeds as `train.py`, so the scores match `reports/stage1_results.md`.
Nothing is chosen here: the settings are the fixed ones from `train.py`.
"""

from __future__ import annotations

import re

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import track
import train as t


def main() -> None:
    x, y, years, groups = t.load()
    description, folds = t.split(y, years, groups)
    (train, test), = folds
    as_of = re.search(r'data_as_of:\s*"([^"]+)"', (t.ROOT / "dbt" / "dbt_project.yml").read_text()).group(1)

    for name, (build, columns) in t.MODELS.items():
        model = build().fit(x[np.ix_(train, columns)], y[train])
        predicted = model.predict_proba(x[np.ix_(test, columns)])[:, 1]
        actual = y[test]
        low, high = t.auc_interval(actual, predicted)
        skill = 1 - brier_score_loss(actual, predicted) / brier_score_loss(actual, np.full(len(actual), actual.mean()))
        is_boosted = build is t.boosted
        track.log_run(
            name,
            params={
                "evaluation": description,
                "features": ",".join(list(t.FEATURES)[i] for i in columns),
                "train_rows": len(train), "test_rows": len(test), "seed": t.SEED,
                **(model.get_params() if is_boosted else {"model": "median imputation, scaling, logistic regression"}),
            },
            metrics={
                "roc_auc": roc_auc_score(actual, predicted), "roc_auc_low": low, "roc_auc_high": high,
                "average_precision": average_precision_score(actual, predicted), "brier_skill": skill,
                "mean_predicted": float(predicted.mean()), "observed_rate": float(actual.mean()),
            },
            artifacts=[t.REPORT],
            tags={"stage": "1", "data_as_of": as_of, "test_set_used_for_selection": "no, fixed settings"},
            model=model if is_boosted else None,
        )
        print(f"{name}: ROC-AUC {roc_auc_score(actual, predicted):.3f} ({low:.3f} to {high:.3f})")


if __name__ == "__main__":
    main()

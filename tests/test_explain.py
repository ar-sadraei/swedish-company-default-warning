"""Explanation check on made-up data: contributions must add up to the model's own score."""
import sys
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import explain  # noqa: E402


def test_contributions_add_up_to_the_raw_score():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 4))
    x[::7, 1] = np.nan  # missing values are handled by the model, so they must be explained too
    y = (x[:, 0] + rng.normal(size=500) > 1).astype(int)
    model = LGBMClassifier(n_estimators=20, num_leaves=4, min_child_samples=5, verbose=-1, random_state=0).fit(x, y)

    parts, base = explain.contributions(model, x)

    assert parts.shape == x.shape
    assert np.allclose(parts.sum(axis=1) + base, model.predict(x, raw_score=True), atol=1e-6)

"""Competing risks helpers on made-up data."""
import sys
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import competing  # noqa: E402


def test_exit_types_map_to_four_classes():
    exits = np.array(["none", "bankruptcy", "merger", "liquidation", "other_exit"])
    assert list(competing.to_cause(exits)) == [0, 1, 2, 3, 3]


def test_multiclass_contributions_add_up_per_class():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(600, 3))
    cause = np.digitize(x[:, 0] + rng.normal(size=600) * 0.5, [-0.5, 0.3, 1.0])  # classes 0 to 3
    model = LGBMClassifier(n_estimators=15, num_leaves=4, min_child_samples=5, verbose=-1, random_state=0).fit(x, cause)

    raw = model.predict(x, pred_contrib=True)
    scores = model.predict(x, raw_score=True)

    assert raw.shape == (600, 4 * (3 + 1))
    for k in range(4):
        parts = competing.contribution_block(raw, k, 3)
        base = raw[:, k * 4 + 3]
        assert np.allclose(parts.sum(axis=1) + base, scores[:, k], atol=1e-6)

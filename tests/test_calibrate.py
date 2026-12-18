"""Calibration helpers on made-up scores: each fix must do what it says."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import calibrate  # noqa: E402


def made_up_scores(n=20000):
    rng = np.random.default_rng(1)
    true_risk = rng.beta(1, 30, n)
    y = (rng.random(n) < true_risk).astype(int)
    overconfident = np.clip(true_risk ** 0.7, 1e-4, 0.99)  # a score that is too high and too spread
    return overconfident, y


def test_shift_makes_the_average_match():
    score, y = made_up_scores()
    mapping, _ = calibrate.fit_shift(score, y)
    assert abs(mapping(score).mean() - y.mean()) < 1e-6


def test_platt_and_isotonic_reduce_the_error():
    score, y = made_up_scores()
    before = calibrate.measures(y, score, y.mean())["brier"]
    for fit in (calibrate.fit_platt, calibrate.fit_isotonic):
        mapping, _ = fit(score, y)
        assert calibrate.measures(y, mapping(score), y.mean())["brier"] < before


def test_isotonic_keeps_the_order():
    score, y = made_up_scores()
    mapping, _ = calibrate.fit_isotonic(score, y)
    order = np.argsort(score)
    assert np.all(np.diff(mapping(score)[order]) >= -1e-12)

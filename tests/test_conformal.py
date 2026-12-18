"""Conformal threshold on made-up scores: the guarantee must hold on average."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import conformal  # noqa: E402


def test_coverage_reaches_the_target_on_average():
    rng = np.random.default_rng(3)
    for target in (0.5, 0.9):
        covered = []
        for _ in range(300):
            calibration, new = rng.beta(4, 2, 200), rng.beta(4, 2, 2000)
            covered.append((new >= conformal.threshold(calibration, target)).mean())
        assert np.mean(covered) >= target - 0.005


def test_too_few_scores_flag_everyone():
    assert conformal.threshold(np.array([0.2, 0.9]), 0.95) == -np.inf


def test_interval_contains_the_share():
    low, high = conformal.coverage_interval(90, 100)
    assert low < 90 < high

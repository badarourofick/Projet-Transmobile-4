import numpy as np
import pytest

from transmobil.metrics.probabilistic import (
    coverage,
    mean_width,
    pinball_loss,
    winkler_score,
)


def test_coverage_exact_calculation() -> None:
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    lower = np.array([0.0, 2.0, 2.0, 5.0])
    upper = np.array([2.0, 3.0, 4.0, 6.0])
    assert coverage(y_true, lower, upper) == pytest.approx(0.75)


def test_mean_width_exact_calculation() -> None:
    lower = np.array([0.0, 2.0])
    upper = np.array([2.0, 5.0])
    assert mean_width(lower, upper) == pytest.approx(2.5)


def test_winkler_score_below_above_and_inside() -> None:
    y_true = np.array([0.0, 2.5, 5.0])
    lower = np.array([1.0, 1.0, 1.0])
    upper = np.array([4.0, 4.0, 4.0])
    score = winkler_score(y_true, lower, upper, alpha=0.10)
    assert score == pytest.approx(16.333333333333332)


def test_pinball_loss_median() -> None:
    y_true = np.array([2.0, 4.0])
    prediction = np.array([1.0, 5.0])
    assert pinball_loss(y_true, prediction, quantile=0.50) == pytest.approx(0.5)

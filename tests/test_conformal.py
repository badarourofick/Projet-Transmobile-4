import numpy as np

from transmobil.conformal.calibrate import (
    conformal_quantile,
    finite_sample_quantile,
)


def test_finite_sample_quantile_uses_conservative_value() -> None:
    residuals = np.array([1.0, 2.0, 3.0])
    assert finite_sample_quantile(residuals, alpha=0.10) >= 3.0


def test_cqr_conformal_score_inside_is_zero() -> None:
    y_true = np.array([2.0])
    lower = np.array([1.0])
    upper = np.array([3.0])
    assert conformal_quantile(y_true, lower, upper, alpha=0.10) == 0.0

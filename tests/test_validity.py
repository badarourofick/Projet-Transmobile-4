import numpy as np
import pytest

from transmobil.conformal.validity import validity_experiment


def test_validity_experiment_runs_100_draws() -> None:
    y_true = np.arange(100, dtype=float)
    lower = y_true - 2
    upper = y_true + 2
    result = validity_experiment(y_true, lower, upper, draws=100, seed=2025)
    assert result["draws"] == 100
    assert len(result["coverages"]) == 100
    assert result["mean_coverage"] == pytest.approx(1.0)


def test_validity_experiment_rejects_mismatched_arrays() -> None:
    with pytest.raises(ValueError):
        validity_experiment(
            np.arange(10),
            np.arange(9),
            np.arange(10),
        )

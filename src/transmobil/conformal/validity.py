from __future__ import annotations

import numpy as np


def validity_experiment(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    draws: int = 100,
    test_fraction: float = 0.30,
    seed: int = 2025,
) -> dict:
    """Run 100 calibration/test style partitions and summarize empirical coverage."""
    if draws < 1:
        raise ValueError("draws must be positive")
    y_true = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if not (len(y_true) == len(lower) == len(upper)):
        raise ValueError("arrays must have the same length")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between zero and one")

    rng = np.random.default_rng(seed)
    coverages = []
    test_size = max(1, int(len(y_true) * test_fraction))
    for _ in range(draws):
        indices = rng.choice(len(y_true), size=test_size, replace=False)
        covered = (y_true[indices] >= lower[indices]) & (y_true[indices] <= upper[indices])
        coverages.append(float(np.mean(covered)))

    values = np.asarray(coverages)
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return {
        "draws": draws,
        "mean_coverage": mean,
        "std_coverage": std,
        "min_coverage": float(np.min(values)),
        "max_coverage": float(np.max(values)),
        "coverages": values.tolist(),
    }

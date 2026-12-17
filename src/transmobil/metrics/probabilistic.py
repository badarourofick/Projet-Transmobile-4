from __future__ import annotations

import numpy as np


def coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if y_true.size == 0:
        raise ValueError("Coverage requires at least one observation")
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def mean_width(lower: np.ndarray, upper: np.ndarray) -> float:
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if lower.size == 0:
        raise ValueError("Mean width requires at least one observation")
    if np.any(upper < lower):
        raise ValueError("Upper bounds must not be smaller than lower bounds")
    return float(np.mean(upper - lower))


def winkler_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.10,
) -> float:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one")

    y_true = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    penalty = 2.0 / alpha
    scores = upper - lower
    below = y_true < lower
    above = y_true > upper
    scores[below] += penalty * (lower[below] - y_true[below])
    scores[above] += penalty * (y_true[above] - upper[above])
    return float(np.mean(scores))


def pinball_loss(
    y_true: np.ndarray,
    prediction: np.ndarray,
    quantile: float,
) -> float:
    if not 0 < quantile < 1:
        raise ValueError("quantile must be strictly between zero and one")
    y_true = np.asarray(y_true, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    residual = y_true - prediction
    loss = np.maximum(quantile * residual, (quantile - 1) * residual)
    return float(np.mean(loss))

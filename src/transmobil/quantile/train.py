from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from transmobil.metrics.probabilistic import pinball_loss

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
METRICS_PATH = ROOT / "metrics.json"
QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
TRAIN_SAMPLE_SIZE = 30_000

FORMULA = (
    "duration_min ~ bs(departure_hour, df=6)*C(mode)"
    " + C(weather) + C(event)"
    " + n_stops + distance_km"
    " + traffic_index + driver_experience_y + vehicle_age_y"
)


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()
    prepared["departure_hour"] = prepared["departure_ts"].dt.hour
    return prepared


def crossing_rate(predictions: np.ndarray) -> float:
    if predictions.ndim != 2:
        raise ValueError("Prediction matrix must be two-dimensional")
    if predictions.shape[1] < 2:
        return 0.0
    return float(np.mean(np.any(np.diff(predictions, axis=1) < 0, axis=1)))


def correct_crossing(predictions: np.ndarray) -> np.ndarray:
    return np.sort(predictions, axis=1)


def train_quantreg() -> dict[str, float]:
    train = prepare_features(pd.read_parquet(DATA_DIR / "train.parquet"))
    validation = prepare_features(pd.read_parquet(DATA_DIR / "validation.parquet"))

    train = train.sample(
        n=min(TRAIN_SAMPLE_SIZE, len(train)),
        random_state=2025,
        replace=False,
    ).reset_index(drop=True)

    traffic_median = float(train["traffic_index"].median())
    train["traffic_index"] = train["traffic_index"].fillna(traffic_median)
    validation["traffic_index"] = validation["traffic_index"].fillna(traffic_median)

    raw_predictions: dict[float, np.ndarray] = {}
    for quantile in QUANTILES:
        model = smf.quantreg(FORMULA, train)
        fitted = model.fit(q=quantile, max_iter=1000)
        raw_predictions[quantile] = fitted.predict(validation)

    raw_matrix = np.column_stack([raw_predictions[q] for q in QUANTILES])
    corrected_matrix = correct_crossing(raw_matrix)
    before = crossing_rate(raw_matrix)
    after = crossing_rate(corrected_matrix)

    y_true = validation["duration_min"].to_numpy(dtype=float)
    pinball_mean = float(
        np.mean(
            [
                pinball_loss(y_true, corrected_matrix[:, i], quantile)
                for i, quantile in enumerate(QUANTILES)
            ]
        )
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        MODEL_DIR / "quantreg_validation.npz",
        quantiles=np.asarray(QUANTILES),
        predictions=corrected_matrix,
        y_true=y_true,
    )

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    metrics["quantile_models"]["quantreg"] = {
        "pinball_mean": pinball_mean,
        "crossing_rate_before": before,
        "crossing_rate_after": after,
    }
    METRICS_PATH.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "pinball_mean": pinball_mean,
                "crossing_rate_before": before,
                "crossing_rate_after": after,
            },
            indent=2,
        )
    )
    return {
        "pinball_mean": pinball_mean,
        "crossing_rate_before": before,
        "crossing_rate_after": after,
    }


if __name__ == "__main__":
    train_quantreg()

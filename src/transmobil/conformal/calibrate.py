from __future__ import annotations

import json
import math
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from transmobil.quantile.boosting import FEATURE_COLUMNS, prepare_features

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
METRICS_PATH = ROOT / "metrics.json"
QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)



def finite_sample_quantile(values: np.ndarray, alpha: float) -> float:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one")
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        raise ValueError("Cannot calibrate an empty residual array")
    level = math.ceil((values.size + 1) * (1 - alpha)) / values.size
    level = min(level, 1.0)
    return float(np.quantile(values, level, method="higher"))


def conformal_quantile(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.10,
) -> float:
    y_true = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    scores = np.maximum(0.0, np.maximum(lower - y_true, y_true - upper))
    return finite_sample_quantile(scores, alpha)


def interval_metrics(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> dict:
    from transmobil.metrics.probabilistic import coverage, mean_width, winkler_score

    return {
        "coverage": coverage(y_true, lower, upper),
        "mean_width": mean_width(lower, upper),
        "winkler": winkler_score(y_true, lower, upper, alpha=0.10),
    }


def train_quantile_models(train: pd.DataFrame) -> dict[float, lgb.LGBMRegressor]:
    models: dict[float, lgb.LGBMRegressor] = {}
    for quantile in QUANTILES:
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=quantile,
            metric="quantile",
            verbosity=-1,
            bagging_freq=1,
            n_estimators=361,
            learning_rate=0.045390224483608736,
            num_leaves=36,
            min_child_samples=92,
            feature_fraction=0.7749994978863985,
            bagging_fraction=0.9391698938589114,
        )
        model.fit(
            train[FEATURE_COLUMNS],
            train["duration_min"],
            categorical_feature=[
                "line_id",
                "mode",
                "origin_stop",
                "dest_stop",
                "weather",
                "event",
            ],
        )
        models[quantile] = model
    return models


def predict_all(
    models: dict[float, lgb.LGBMRegressor],
    frame: pd.DataFrame,
) -> np.ndarray:
    return np.column_stack(
        [models[quantile].predict(frame[FEATURE_COLUMNS]) for quantile in QUANTILES]
    )


def calibrate() -> dict:
    train = prepare_features(pd.read_parquet(DATA_DIR / "train.parquet"))
    calibration = prepare_features(pd.read_parquet(DATA_DIR / "calibration.parquet"))
    validation = prepare_features(pd.read_parquet(DATA_DIR / "validation.parquet"))

    models = train_quantile_models(train)
    calibration_predictions = predict_all(models, calibration)
    validation_predictions = predict_all(models, validation)

    calibration_predictions = np.sort(calibration_predictions, axis=1)
    validation_predictions = np.sort(validation_predictions, axis=1)

    q05 = calibration_predictions[:, QUANTILES.index(0.05)]
    q95 = calibration_predictions[:, QUANTILES.index(0.95)]
    y_calibration = calibration["duration_min"].to_numpy(dtype=float)
    cqr_width = conformal_quantile(y_calibration, q05, q95, alpha=0.10)

    val_lower = validation_predictions[:, QUANTILES.index(0.05)] - cqr_width
    val_upper = validation_predictions[:, QUANTILES.index(0.95)] + cqr_width
    y_validation = validation["duration_min"].to_numpy(dtype=float)
    cqr_metrics = interval_metrics(y_validation, val_lower, val_upper)

    median_residual = np.abs(
        y_calibration
        - calibration_predictions[:, QUANTILES.index(0.50)]
    )
    split_width = finite_sample_quantile(median_residual, alpha=0.10)
    split_lower = (
        validation_predictions[:, QUANTILES.index(0.50)] - split_width
    )
    split_upper = (
        validation_predictions[:, QUANTILES.index(0.50)] + split_width
    )
    split_metrics = interval_metrics(y_validation, split_lower, split_upper)

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    metrics["intervals"]["split"] = split_metrics
    metrics["intervals"]["cqr"] = cqr_metrics
    METRICS_PATH.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        MODEL_DIR / "conformal_calibration.npz",
        cqr_width=cqr_width,
        split_width=split_width,
    )
    with (MODEL_DIR / "runtime_quantile_models.pkl").open("wb") as model_file:
        pickle.dump(models, model_file, protocol=pickle.HIGHEST_PROTOCOL)
    print(
        json.dumps(
            {
                "split": split_metrics,
                "cqr": cqr_metrics,
                "cqr_width": cqr_width,
                "split_width": split_width,
            },
            indent=2,
        )
    )
    return {"split": split_metrics, "cqr": cqr_metrics}


if __name__ == "__main__":
    calibrate()

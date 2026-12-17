from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd

from transmobil.metrics.probabilistic import pinball_loss

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
METRICS_PATH = ROOT / "metrics.json"
QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)

FEATURE_COLUMNS = [
    "line_id",
    "mode",
    "origin_stop",
    "dest_stop",
    "n_stops",
    "distance_km",
    "departure_hour",
    "departure_dow",
    "weather",
    "event",
    "traffic_index",
    "traffic_index_missing",
    "driver_experience_y",
    "vehicle_age_y",
]


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()
    prepared["departure_hour"] = prepared["departure_ts"].dt.hour
    prepared["departure_dow"] = prepared["departure_ts"].dt.dayofweek
    prepared["traffic_index_missing"] = prepared["traffic_index"].isna().astype("int8")
    prepared["traffic_index"] = prepared["traffic_index"].fillna(-1.0)
    categorical = [
        "line_id",
        "mode",
        "origin_stop",
        "dest_stop",
        "weather",
        "event",
    ]
    for column in categorical:
        if column in prepared.columns:
            prepared[column] = prepared[column].astype("category")
    return prepared


def optimize_hyperparameters(train: pd.DataFrame) -> dict:
    month = train["departure_ts"].dt.month
    inner_train = train.loc[month <= 6]
    inner_valid = train.loc[month == 7]

    x_train = inner_train[FEATURE_COLUMNS]
    y_train = inner_train["duration_min"]
    x_valid = inner_valid[FEATURE_COLUMNS]
    y_valid = inner_valid["duration_min"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "quantile",
            "alpha": 0.50,
            "metric": "quantile",
            "verbosity": -1,
            "n_estimators": trial.suggest_int("n_estimators", 150, 450),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 120),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.7, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.7, 1.0),
            "bagging_freq": 1,
        }
        model = lgb.LGBMRegressor(**params)
        model.fit(
            x_train,
            y_train,
            categorical_feature=[
                "line_id",
                "mode",
                "origin_stop",
                "dest_stop",
                "weather",
                "event",
            ],
        )
        prediction = model.predict(x_valid)
        return pinball_loss(y_valid.to_numpy(), prediction, quantile=0.50)

    study = optuna.create_study(direction="minimize", study_name="transmobil_quantile")
    study.optimize(objective, n_trials=30, show_progress_bar=False)
    return study.best_params


def train_lgbm() -> dict:
    train = prepare_features(pd.read_parquet(DATA_DIR / "train.parquet"))
    validation = prepare_features(pd.read_parquet(DATA_DIR / "validation.parquet"))
    best_params = optimize_hyperparameters(train)

    raw_predictions: dict[float, np.ndarray] = {}
    for quantile in QUANTILES:
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=quantile,
            metric="quantile",
            verbosity=-1,
            bagging_freq=1,
            **best_params,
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
        raw_predictions[quantile] = model.predict(validation[FEATURE_COLUMNS])

    raw_matrix = np.column_stack([raw_predictions[q] for q in QUANTILES])
    predictions = np.sort(raw_matrix, axis=1)
    y_true = validation["duration_min"].to_numpy(dtype=float)

    before = float(np.mean(np.any(np.diff(raw_matrix, axis=1) < 0, axis=1)))
    after = float(np.mean(np.any(np.diff(predictions, axis=1) < 0, axis=1)))
    pinball_mean = float(
        np.mean(
            [
                pinball_loss(y_true, predictions[:, i], quantile)
                for i, quantile in enumerate(QUANTILES)
            ]
        )
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        MODEL_DIR / "lgbm_validation.npz",
        quantiles=np.asarray(QUANTILES),
        predictions=predictions,
        y_true=y_true,
    )

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    metrics["quantile_models"]["lgbm"] = {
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
                "best_params": best_params,
                "optuna_trials": 30,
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
    train_lgbm()

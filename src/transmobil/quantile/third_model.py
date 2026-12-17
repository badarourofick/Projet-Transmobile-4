from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
METRICS_PATH = ROOT / "metrics.json"
QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)


def train_quantile_forest() -> dict:
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    train = pd.read_parquet(DATA_DIR / "train.parquet")
    validation = pd.read_parquet(DATA_DIR / "validation.parquet")
    train = train.sample(n=min(30000, len(train)), random_state=2025).reset_index(drop=True)
    validation = validation.sample(n=min(30000, len(validation)), random_state=2025).reset_index(drop=True)

    features = [
        "line_id", "mode", "origin_stop", "dest_stop", "n_stops", "distance_km",
        "weather", "event", "traffic_index", "driver_experience_y", "vehicle_age_y",
    ]
    train = train.copy()
    validation = validation.copy()
    train["traffic_index"] = train["traffic_index"].fillna(-1.0)
    validation["traffic_index"] = validation["traffic_index"].fillna(-1.0)

    categorical = ["line_id", "mode", "origin_stop", "dest_stop", "weather", "event"]
    numerical = [column for column in features if column not in categorical]
    preprocessor = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
            ("numerical", "passthrough", numerical),
        ]
    )

    predictions = []
    for quantile in QUANTILES:
        model = Pipeline(
            [
                ("preprocessor", preprocessor),
                (
                    "forest",
                    RandomForestRegressor(
                        n_estimators=120,
                        max_depth=18,
                        min_samples_leaf=8,
                        max_features="sqrt",
                        random_state=2025,
                        n_jobs=-1,
                        criterion="absolute_error",
                    ),
                ),
            ]
        )
        model.fit(train[features], train["duration_min"])
        predictions.append(model.predict(validation[features]))

    raw = np.column_stack(predictions)
    corrected = np.sort(raw, axis=1)
    before = float(np.mean(np.any(np.diff(raw, axis=1) < 0, axis=1)))
    after = float(np.mean(np.any(np.diff(corrected, axis=1) < 0, axis=1)))

    from transmobil.metrics.probabilistic import pinball_loss

    y_true = validation["duration_min"].to_numpy(dtype=float)
    pinball_mean = float(
        np.mean([
            pinball_loss(y_true, corrected[:, index], quantile)
            for index, quantile in enumerate(QUANTILES)
        ])
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        MODEL_DIR / "qrf_validation.npz",
        quantiles=np.asarray(QUANTILES),
        predictions=corrected,
        y_true=y_true,
    )

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    metrics.setdefault("quantile_models", {}).setdefault("third", {})
    metrics["quantile_models"]["third"] = {
        "name": "random_forest_quantile_proxy",
        "pinball_mean": pinball_mean,
        "crossing_rate_before": before,
        "crossing_rate_after": after,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "name": "random_forest_quantile_proxy",
        "pinball_mean": pinball_mean,
        "crossing_rate_before": before,
        "crossing_rate_after": after,
    }


if __name__ == "__main__":
    print(json.dumps(train_quantile_forest(), indent=2, ensure_ascii=False))

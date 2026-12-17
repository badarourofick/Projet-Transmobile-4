import json

import numpy as np
import pandas as pd

from transmobil.quantile import third_model


def test_third_model_pipeline_on_tiny_dataset(tmp_path) -> None:
    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    metrics_path = tmp_path / "metrics.json"

    rows = 120
    train = pd.DataFrame(
        {
            "line_id": ["L01"] * rows,
            "mode": ["brt"] * rows,
            "origin_stop": ["S001"] * rows,
            "dest_stop": ["S002"] * rows,
            "n_stops": np.arange(rows) % 10,
            "distance_km": np.linspace(2, 12, rows),
            "weather": ["sec"] * rows,
            "event": ["aucun"] * rows,
            "traffic_index": np.linspace(0.2, 0.8, rows),
            "driver_experience_y": np.linspace(1, 20, rows),
            "vehicle_age_y": np.linspace(1, 8, rows),
            "duration_min": 15 + np.linspace(2, 30, rows),
        }
    )
    train.to_parquet(data_dir / "train.parquet")
    train.to_parquet(data_dir / "validation.parquet")

    metrics_path.write_text(json.dumps({"quantile_models": {}}), encoding="utf-8")
    third_model.DATA_DIR = data_dir
    third_model.MODEL_DIR = model_dir
    third_model.METRICS_PATH = metrics_path

    result = third_model.train_quantile_forest()
    assert result["name"] == "random_forest_quantile_proxy"
    assert result["crossing_rate_after"] == 0.0
    assert (model_dir / "qrf_validation.npz").exists()

import numpy as np
import pandas as pd
import pytest

from transmobil.agent.providers import APIProvider, OllamaProvider
from transmobil.conformal.mondrian import MondrianCQR
from transmobil.data.prepare import temporal_split
from transmobil.metrics.evaluate import naive_validation_metrics
from transmobil.quantile.boosting import prepare_features


def test_temporal_split_uses_months() -> None:
    frame = pd.DataFrame(
        {"departure_ts": pd.to_datetime(["2025-01-10", "2025-08-10", "2025-09-10", "2025-10-10"])}
    )
    splits = temporal_split(frame)
    assert len(splits["train"]) == 1
    assert len(splits["calibration"]) == 1
    assert len(splits["validation"]) == 1


def test_prepare_features_handles_missing_traffic() -> None:
    frame = pd.DataFrame(
        {
            "departure_ts": pd.to_datetime(["2025-09-01 08:30"]),
            "traffic_index": [np.nan],
            "line_id": ["L01"],
            "mode": ["brt"],
            "origin_stop": ["S1"],
            "dest_stop": ["S2"],
            "weather": ["sec"],
            "event": ["aucun"],
        }
    )
    prepared = prepare_features(frame)
    assert prepared.loc[0, "departure_hour"] == 8
    assert prepared.loc[0, "traffic_index"] == -1.0
    assert prepared.loc[0, "traffic_index_missing"] == 1


def test_mondrian_calibration_and_apply() -> None:
    calibration = pd.DataFrame(
        {
            "departure_ts": pd.date_range("2025-08-01", periods=250, freq="h"),
            "mode": ["brt"] * 250,
            "weather": ["sec"] * 250,
            "duration_min": np.arange(250, dtype=float),
        }
    )
    lower = np.full(250, 20.0)
    upper = np.full(250, 40.0)
    mondrian = MondrianCQR(min_segment_size=200)
    keys, widths = mondrian.calibrate(calibration, lower, upper)
    assert len(keys) == 250
    adjusted_lower, adjusted_upper = mondrian.apply(calibration, lower, upper, widths)
    assert len(adjusted_lower) == 250
    assert len(adjusted_upper) == 250


def test_naive_validation_metrics() -> None:
    metrics = naive_validation_metrics()
    assert 0 <= metrics["coverage"] <= 1
    assert metrics["mean_width"] > 0


def test_provider_error_paths() -> None:
    api = APIProvider()
    api.base_url = ""
    with pytest.raises(RuntimeError):
        api.chat("test")

    ollama = OllamaProvider()
    assert ollama.model

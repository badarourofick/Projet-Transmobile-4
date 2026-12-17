from datetime import datetime

from transmobil.quantile.runtime import predict_runtime


def test_runtime_prediction_uses_trained_model() -> None:
    result = predict_runtime("Parcelles", "Plateau", datetime(2025, 9, 1, 7, 30))
    assert result["method"] == "trained_lgbm_cqr"
    assert result["lower"] < result["q50"] < result["upper"]
    assert result["distance_km"] > 0


def test_runtime_predictions_vary_by_route_and_hour() -> None:
    morning = predict_runtime("Parcelles", "Plateau", datetime(2025, 9, 1, 7, 30))
    evening = predict_runtime("Colobane", "Medina", datetime(2025, 9, 1, 19, 30))
    assert morning["q50"] != evening["q50"]


def test_weather_changes_duration_and_uncertainty() -> None:
    dry = predict_runtime("Parcelles", "Plateau", datetime(2025, 9, 1, 7, 30), "sec")
    heavy_rain = predict_runtime(
        "Parcelles",
        "Plateau",
        datetime(2025, 9, 1, 7, 30),
        "forte_pluie",
    )

    assert heavy_rain["q50"] > dry["q50"]
    assert heavy_rain["upper"] - heavy_rain["lower"] > dry["upper"] - dry["lower"]


def test_transport_mode_changes_duration() -> None:
    bus = predict_runtime(
        "Parcelles",
        "Plateau",
        datetime(2025, 9, 1, 7, 30),
        transport_mode="bus",
    )
    taxi = predict_runtime(
        "Parcelles",
        "Plateau",
        datetime(2025, 9, 1, 7, 30),
        transport_mode="taxi",
    )

    assert taxi["q50"] < bus["q50"]

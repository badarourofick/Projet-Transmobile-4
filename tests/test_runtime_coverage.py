from datetime import UTC, datetime

from transmobil.agent.tools import (
    compare_routes,
    explain_prediction,
    get_conditions,
    latest_departure,
    report_feedback,
)
from transmobil.quantile.runtime import predict_runtime


def test_calendar_conditions_are_real() -> None:
    result = get_conditions({"date": "2025-01-01T12:00:00+00:00"})
    assert result["source"] == "calendar"
    assert result["weather"] == "pluie_legere"


def test_agent_optional_tools() -> None:
    departure = datetime(2025, 9, 1, 8, 30, tzinfo=UTC)
    routes = compare_routes(
        {"origin_stop": "Parcelles", "dest_stop": "Plateau", "departure": departure.isoformat()}
    )
    latest = latest_departure(
        {"destination": "Plateau", "arrival_deadline": departure.isoformat(), "risk_accepted": "faible"}
    )
    explanation = explain_prediction({"trip_id": "trip-test"})
    feedback = report_feedback({"trip_id": "trip-test", "duration_real": 31.5})
    assert len(routes["routes"]) == 3
    assert latest["risk_accepted"] == "faible"
    assert len(explanation["factors"]) == 5
    assert feedback["status"] == "received"


def test_runtime_fallback_with_unknown_route() -> None:
    result = predict_runtime(
        "Arrêt totalement inconnu",
        "Destination totalement inconnue",
        datetime(2025, 9, 1, 12, 0),
    )
    assert result["lower"] < result["q50"] < result["upper"]
    assert result["method"] in {"trained_lgbm_cqr", "historical_segment_quantiles"}

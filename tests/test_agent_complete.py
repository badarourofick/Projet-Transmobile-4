import json
from datetime import datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from transmobil.agent.providers import OllamaProvider, get_provider
from transmobil.agent.tools import (
    compare_routes,
    explain_prediction,
    latest_departure,
    report_feedback,
    resolve_stop,
)


def test_40_agent_scenarios_are_annotated() -> None:
    path = Path(__file__).with_name("agent_scenarios.json")
    scenarios = json.loads(path.read_text(encoding="utf-8"))
    assert len(scenarios) == 40
    assert sum(bool(item["trap"]) for item in scenarios) == 10
    assert all(isinstance(item["question"], str) for item in scenarios)
    assert all(isinstance(item["tools"], list) for item in scenarios)


def test_resolve_stop_schema_validation() -> None:
    assert resolve_stop({"text": "Parcelles"})["candidates"]
    with pytest.raises(ValidationError):
        resolve_stop({"text": ""})


def test_compare_routes_returns_ranked_routes() -> None:
    result = compare_routes(
        {
            "origin_stop": "Parcelles",
            "dest_stop": "Plateau",
            "departure": datetime(2025, 9, 1, 8).isoformat(),
        }
    )
    assert len(result["routes"]) == 3
    assert result["routes"] == sorted(result["routes"], key=lambda route: route["upper"])


def test_latest_departure_schema() -> None:
    result = latest_departure(
        {
            "destination": "Plateau",
            "arrival_deadline": datetime(2025, 9, 1, 18).isoformat(),
            "risk_accepted": "moyen",
        }
    )
    assert result["risk_accepted"] == "moyen"
    assert "latest_departure" in result


def test_explain_and_feedback_tools() -> None:
    explanation = explain_prediction({"trip_id": "trip-123"})
    feedback = report_feedback({"trip_id": "trip-123", "duration_real": 31.5})
    assert len(explanation["factors"]) == 5
    assert feedback["status"] == "received"


def test_provider_factory_is_available() -> None:
    assert isinstance(get_provider(), OllamaProvider)

from fastapi.testclient import TestClient

from transmobil.api.app import app

client = TestClient(app)


def test_health_route() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_route_persists_prediction() -> None:
    response = client.post(
        "/predict",
        json={
            "origin_stop": "Parcelles",
            "dest_stop": "Plateau",
            "departure": "2025-09-01T07:30:00",
            "confidence": 0.90,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["lower"] < payload["q50"] < payload["upper"]
    assert payload["prediction_id"].startswith("pred-")


def test_feedback_route() -> None:
    prediction = client.post(
        "/predict",
        json={
            "origin_stop": "Parcelles",
            "dest_stop": "Plateau",
            "departure": "2025-09-01T12:00:00",
        },
    ).json()
    response = client.post(
        "/feedback",
        json={
            "trip_id": prediction["trip_id"],
            "duration_real": 31.5,
        },
    )
    assert response.status_code == 200
    assert response.json()["status"] == "received"


def test_chat_route_returns_prediction_id() -> None:
    response = client.post(
        "/chat",
        json={"message": "Je pars de Parcelles a 7h30, j'arrive à Plateau quand ?"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["prediction_id"].startswith("pred-")
    assert "predict_trip" in payload["tool_calls"]

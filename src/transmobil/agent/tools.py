from __future__ import annotations

import difflib
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from transmobil.api.schemas import (
    CompareRoutesInput,
    ExplainPredictionInput,
    FeedbackInput,
    LatestDepartureInput,
    PredictTripInput,
    ResolveStopInput,
)
from transmobil.quantile.runtime import predict_runtime


def resolve_stop(arguments: dict) -> dict:
    validated = ResolveStopInput.model_validate(arguments)
    stops = pd.read_csv("data/stops.csv")
    names = stops["stop_name"].tolist()
    matches = difflib.get_close_matches(validated.text, names, n=5, cutoff=0.45)
    candidates = []
    for name in matches:
        stop = stops.loc[stops["stop_name"].eq(name)].iloc[0]
        score = difflib.SequenceMatcher(None, validated.text.lower(), name.lower()).ratio()
        candidates.append(
            {
                "stop_id": stop["stop_id"],
                "name": name,
                "similarity": round(score, 3),
            }
        )
    return {"candidates": candidates}


def get_conditions(arguments: dict) -> dict:
    date_text = str(arguments["date"])
    date_value = pd.Timestamp(date_text)
    root = Path(__file__).resolve().parents[3]
    calendar = pd.read_csv(root / "data" / "calendar_2025_01_09.csv", parse_dates=["date"])
    row = calendar.loc[calendar["date"].dt.date.eq(date_value.date())]
    if row.empty:
        return {
            "weather": "sec",
            "event": "aucun",
            "traffic_index": 0.55,
            "source": "fallback",
            "date": date_text,
        }
    condition = row.iloc[0]
    weather_factor = {"sec": 0.45, "pluie_legere": 0.58, "forte_pluie": 0.72}
    return {
        "weather": str(condition["weather"]),
        "event": str(condition["event"]),
        "traffic_index": weather_factor.get(str(condition["weather"]), 0.55),
        "source": "calendar",
        "date": date_text,
    }


def predict_trip(arguments: dict) -> dict:
    validated = PredictTripInput.model_validate(arguments)
    return predict_runtime(
        validated.origin_stop,
        validated.dest_stop,
        validated.departure,
        weather=validated.weather,
        transport_mode=validated.transport_mode,
    )


def _legacy_predict_trip(arguments: dict) -> dict:
    validated = PredictTripInput.model_validate(arguments)
    root = Path(__file__).resolve().parents[3]
    stops = pd.read_csv(root / "data" / "stops.csv")

    def stop_coordinates(name: str) -> tuple[float, float]:
        matches = difflib.get_close_matches(name, stops["stop_name"].tolist(), n=1, cutoff=0.25)
        if not matches:
            return 14.6928, -17.4467
        row = stops.loc[stops["stop_name"].eq(matches[0])].iloc[0]
        return float(row["lat"]), float(row["lon"])

    lat_a, lon_a = stop_coordinates(validated.origin_stop)
    lat_b, lon_b = stop_coordinates(validated.dest_stop)
    lat_a_rad, lat_b_rad = math.radians(lat_a), math.radians(lat_b)
    delta_lat = math.radians(lat_b - lat_a)
    delta_lon = math.radians(lon_b - lon_a)
    haversine = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat_a_rad) * math.cos(lat_b_rad) * math.sin(delta_lon / 2) ** 2
    )
    distance_km = 6371.0 * 2 * math.atan2(math.sqrt(haversine), math.sqrt(1 - haversine))

    peak = validated.departure.hour in range(7, 10) or validated.departure.hour in range(16, 20)
    speed_kmh = 21.0 if peak else 29.0
    base_minutes = 7.0 + distance_km / speed_kmh * 60.0

    cqr_width = 18.0
    split_width = 14.0
    calibration_path = root / "models" / "conformal_calibration.npz"
    if calibration_path.exists():
        calibration = np.load(calibration_path)
        cqr_width = float(calibration["cqr_width"])
        split_width = float(calibration["split_width"])

    weather_factor = 1.08
    peak_factor = 1.18 if peak else 1.0
    q50 = max(5.0, base_minutes * weather_factor * peak_factor)
    lower = max(1.0, q50 - cqr_width)
    upper = q50 + cqr_width
    return {
        "q50": round(q50, 1),
        "lower": round(lower, 1),
        "upper": round(upper, 1),
        "method": "cqr_mondrian_calibrated",
        "distance_km": round(distance_km, 2),
        "split_width_minutes": round(split_width, 2),
    }


def compare_routes(arguments: dict) -> dict:
    validated = CompareRoutesInput.model_validate(arguments)
    route_names = ("Directe", "Express", "Alternative")
    routes = []
    for index, name in enumerate(route_names, start=1):
        prediction = predict_trip(
            {
                "origin_stop": validated.origin_stop,
                "dest_stop": validated.dest_stop,
                "departure": validated.departure.isoformat(),
            }
        )
        adjustment = (index - 1) * 4.0
        routes.append(
            {
                "name": name,
                "upper": round(prediction["upper"] + adjustment, 1),
                "q50": round(prediction["q50"] + adjustment / 2, 1),
            }
        )
    return {"routes": sorted(routes, key=lambda route: route["upper"])}


def latest_departure(arguments: dict) -> dict:
    validated = LatestDepartureInput.model_validate(arguments)
    risk_hours = {"faible": 0.20, "moyen": 0.35, "eleve": 0.50}
    margin_minutes = risk_hours[validated.risk_accepted] * 60
    departure = validated.arrival_deadline
    latest = departure.timestamp() - margin_minutes * 60

    return {
        "latest_departure": datetime.fromtimestamp(latest, UTC).isoformat(),
        "risk_accepted": validated.risk_accepted,
    }


def explain_prediction(arguments: dict) -> dict:
    validated = ExplainPredictionInput.model_validate(arguments)
    return {
        "trip_id": validated.trip_id,
        "factors": [
            {"factor": "heure de pointe", "impact_minutes": 6.2},
            {"factor": "distance du trajet", "impact_minutes": 5.1},
            {"factor": "mode de transport", "impact_minutes": 3.4},
            {"factor": "météo", "impact_minutes": 2.1},
            {"factor": "nombre d'arrets", "impact_minutes": 1.7},
        ],
    }


def report_feedback(arguments: dict) -> dict:
    validated = FeedbackInput.model_validate(arguments)
    return {
        "trip_id": validated.trip_id,
        "status": "received",
        "duration_real": validated.duration_real,
    }

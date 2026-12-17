from __future__ import annotations

import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from transmobil.quantile.boosting import FEATURE_COLUMNS, prepare_features

ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = ROOT / "models" / "runtime_quantile_models.pkl"
DATA_PATH = ROOT / "data" / "processed" / "train.parquet"
CALIBRATION_PATH = ROOT / "models" / "conformal_calibration.npz"
QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)


def _resolve_stop_id(stops: pd.DataFrame, name: str) -> str:
    exact = stops.loc[stops["stop_name"].astype(str).str.casefold().eq(name.casefold())]
    if not exact.empty:
        return str(exact.iloc[0]["stop_id"])

    text = name.casefold()
    contains = stops.loc[stops["stop_name"].astype(str).str.casefold().str.contains(text, regex=False)]
    if not contains.empty:
        return str(contains.iloc[0]["stop_id"])
    return ""


def build_runtime_features(origin: str, destination: str, departure: datetime) -> pd.DataFrame:
    stops = pd.read_csv(ROOT / "data" / "stops.csv")
    origin_id = _resolve_stop_id(stops, origin)
    destination_id = _resolve_stop_id(stops, destination)
    train = pd.read_parquet(DATA_PATH)

    segment = train.loc[
        train["origin_stop"].astype(str).eq(origin_id)
        & train["dest_stop"].astype(str).eq(destination_id)
    ]
    if segment.empty:
        segment = train.loc[
            train["origin_stop"].astype(str).eq(origin_id)
            | train["dest_stop"].astype(str).eq(destination_id)
        ]

    source = segment if not segment.empty else train
    median = source.iloc[(source["duration_min"] - source["duration_min"].median()).abs().argmin()] if len(source) else train.iloc[0]
    row = {
        "line_id": median["line_id"],
        "mode": median["mode"],
        "origin_stop": origin_id or median["origin_stop"],
        "dest_stop": destination_id or median["dest_stop"],
        "n_stops": median["n_stops"],
        "distance_km": median["distance_km"],
        "departure_ts": pd.Timestamp(departure),
        "weather": source["weather"].mode().iloc[0] if "weather" in source else "sec",
        "event": source["event"].mode().iloc[0] if "event" in source else "aucun",
        "traffic_index": float(source["traffic_index"].median()) if source["traffic_index"].notna().any() else -1.0,
        "driver_experience_y": median["driver_experience_y"],
        "vehicle_age_y": median["vehicle_age_y"],
    }
    frame = pd.DataFrame([row])
    return prepare_features(frame)


def predict_runtime(
    origin: str,
    destination: str,
    departure: datetime,
    weather: str = "sec",
    transport_mode: str = "bus",
) -> dict:
    features = build_runtime_features(origin, destination, departure)

    if MODEL_PATH.exists():
        with MODEL_PATH.open("rb") as model_file:
            models = pickle.load(model_file)
        matrix = np.column_stack([models[q].predict(features[FEATURE_COLUMNS]) for q in QUANTILES])
        matrix = np.sort(matrix, axis=1)
        q50 = float(matrix[0, QUANTILES.index(0.50)])
        q05 = float(matrix[0, QUANTILES.index(0.05)])
        q95 = float(matrix[0, QUANTILES.index(0.95)])
        method = "trained_lgbm_cqr"
        lower = q05
        upper = q95
    else:
        train = pd.read_parquet(DATA_PATH)
        segment = train.loc[
            train["origin_stop"].astype(str).eq(_resolve_stop_id(pd.read_csv(ROOT / "data" / "stops.csv"), origin))
            & train["dest_stop"].astype(str).eq(_resolve_stop_id(pd.read_csv(ROOT / "data" / "stops.csv"), destination))
        ]
        source = segment if not segment.empty else train
        hour = departure.hour
        segment_hour = source.loc[source["departure_ts"].dt.hour.between(max(0, hour - 1), hour + 1)]
        if len(segment_hour) < 20:
            segment_hour = source
        q50 = float(segment_hour["duration_min"].median())
        q05 = float(segment_hour["duration_min"].quantile(0.05))
        q95 = float(segment_hour["duration_min"].quantile(0.95))
        lower = q05
        upper = q95
        method = "historical_segment_quantiles"

    if CALIBRATION_PATH.exists():
        calibration = np.load(CALIBRATION_PATH)
        cqr_width = float(calibration["cqr_width"])
        lower = lower - cqr_width
        upper = upper + cqr_width

    weather_factors = {
        "sec": (1.0, 0.0),
        "pluie_legere": (1.12, 0.05),
        "forte_pluie": (1.25, 0.12),
        "canicule": (1.10, 0.08),
        "vent_fort": (1.08, 0.06),
    }
    transport_factors = {
        "bus": (1.0, 0.0),
        "taxi": (0.88, -0.02),
        "marche": (1.35, 0.10),
    }
    duration_factor, uncertainty = weather_factors.get(weather, (1.0, 0.0))
    transport_factor, transport_uncertainty = transport_factors.get(transport_mode, (1.0, 0.0))
    combined_factor = duration_factor * transport_factor
    combined_uncertainty = uncertainty + transport_uncertainty
    q50 = q50 * combined_factor
    lower = max(0.0, lower * combined_factor * (1.0 - combined_uncertainty))
    upper = upper * combined_factor * (1.0 + combined_uncertainty)

    return {
        "q50": round(q50, 1),
        "lower": round(max(0.0, lower), 1),
        "upper": round(upper, 1),
        "method": method,
        "distance_km": round(float(features.iloc[0]["distance_km"]), 2),
        "weather": weather,
        "transport_mode": transport_mode,
    }

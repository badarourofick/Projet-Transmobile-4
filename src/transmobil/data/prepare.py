from __future__ import annotations

from pathlib import Path

import pandas as pd
import pandera.pandas as pa

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = DATA_DIR / "processed"

REQUIRED_COLUMNS = [
    "trip_id",
    "line_id",
    "mode",
    "origin_stop",
    "dest_stop",
    "n_stops",
    "distance_km",
    "departure_ts",
    "weather",
    "event",
    "traffic_index",
    "driver_experience_y",
    "vehicle_age_y",
    "duration_min",
]

TRIPS_SCHEMA = pa.DataFrameSchema(
    {
        "trip_id": pa.Column(str, nullable=False),
        "line_id": pa.Column(str, nullable=False),
        "mode": pa.Column(str, pa.Check.isin(["bus", "brt", "minibus"]), nullable=False),
        "origin_stop": pa.Column(str, nullable=False),
        "dest_stop": pa.Column(str, nullable=False),
        "n_stops": pa.Column(int, pa.Check.ge(0), nullable=False),
        "distance_km": pa.Column(float, pa.Check.gt(0), nullable=False),
        "departure_ts": pa.Column(pa.DateTime, nullable=False),
        "weather": pa.Column(str, pa.Check.isin(["sec", "pluie_legere", "forte_pluie"]), nullable=False),
        "event": pa.Column(str, pa.Check.isin(["aucun", "marche", "match", "fete_religieuse"]), nullable=False),
        "traffic_index": pa.Column(float, pa.Check.in_range(0, 1), nullable=True),
        "driver_experience_y": pa.Column(float, pa.Check.ge(0), nullable=False),
        "vehicle_age_y": pa.Column(float, pa.Check.ge(0), nullable=False),
        "duration_min": pa.Column(float, pa.Check.gt(0), nullable=False),
    },
    strict=False,
)


def temporal_split(trips: pd.DataFrame) -> dict[str, pd.DataFrame]:
    month = trips["departure_ts"].dt.month
    return {
        "train": trips.loc[month.between(1, 7)].copy(),
        "calibration": trips.loc[month.eq(8)].copy(),
        "validation": trips.loc[month.eq(9)].copy(),
    }


def prepare() -> dict[str, pd.DataFrame]:
    source = DATA_DIR / "transmobil_trips_2025_01_09.parquet"
    trips = pd.read_parquet(source)
    missing = set(REQUIRED_COLUMNS).difference(trips.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if "arrival_ts" not in trips.columns:
        raise ValueError("Expected arrival_ts in source to verify the leakage guard")

    trips = TRIPS_SCHEMA.validate(trips, lazy=True)
    trips = trips.drop(columns=["arrival_ts"])

    splits = temporal_split(trips)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        split.to_parquet(OUTPUT_DIR / f"{name}.parquet", index=False)
    return splits


if __name__ == "__main__":
    prepared = prepare()
    for split_name, split in prepared.items():
        print(f"{split_name}: {len(split):,} rows")

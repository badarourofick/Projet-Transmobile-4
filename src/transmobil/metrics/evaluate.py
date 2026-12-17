from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from transmobil.metrics.probabilistic import coverage, mean_width, pinball_loss, winkler_score

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "processed"
METRICS_PATH = ROOT / "metrics.json"


def is_peak_hour(hour: pd.Series) -> pd.Series:
    return hour.between(7, 9) | hour.between(16, 19)


def naive_validation_metrics() -> dict[str, float]:
    train = pd.read_parquet(DATA_DIR / "train.parquet")
    validation = pd.read_parquet(DATA_DIR / "validation.parquet")

    train_hour = train["departure_ts"].dt.hour
    valid_hour = validation["departure_ts"].dt.hour
    train["hour_slot"] = (train_hour // 3).astype(str)
    validation["hour_slot"] = (valid_hour // 3).astype(str)

    historical = (
        train.groupby(["line_id", "hour_slot"], observed=True)["duration_min"]
        .mean()
        .rename("q50")
    )
    predicted = validation.merge(
        historical,
        left_on=["line_id", "hour_slot"],
        right_index=True,
        how="left",
    )["q50"]

    fallback = float(train["duration_min"].mean())
    predicted = predicted.fillna(fallback).to_numpy(dtype=float)
    y_true = validation["duration_min"].to_numpy(dtype=float)
    sigma = float(train["duration_min"].std(ddof=1))
    half_width = 1.645 * sigma
    lower = predicted - half_width
    upper = predicted + half_width

    return {
        "coverage": coverage(y_true, lower, upper),
        "mean_width": mean_width(lower, upper),
        "winkler": winkler_score(y_true, lower, upper, alpha=0.10),
        "q50_pinball": pinball_loss(y_true, predicted, quantile=0.50),
    }


def evaluate() -> dict:
    naive = naive_validation_metrics()
    metrics_path = METRICS_PATH
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["intervals"]["naive"] = {
        "coverage": naive["coverage"],
        "mean_width": naive["mean_width"],
        "winkler": naive["winkler"],
    }
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics


if __name__ == "__main__":
    evaluate()

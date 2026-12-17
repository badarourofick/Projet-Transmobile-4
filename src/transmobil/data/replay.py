from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRACE_PATH = ROOT / "logs" / "replay.jsonl"


def replay() -> dict:
    source = ROOT / "data" / "processed" / "validation.parquet"
    if not source.exists():
        raise FileNotFoundError("Run make data before replay")

    import pandas as pd

    validation = pd.read_parquet(source)
    validation = validation.sort_values("departure_ts").head(500)
    train = pd.read_parquet(ROOT / "data" / "processed" / "train.parquet")

    train_hour_slot = (train["departure_ts"].dt.hour // 3).astype(str)
    train["hour_slot"] = train_hour_slot
    validation["hour_slot"] = (validation["departure_ts"].dt.hour // 3).astype(str)
    q50_by_segment = (
        train.groupby(["line_id", "hour_slot"], observed=True)["duration_min"]
        .median()
    )
    q50 = (
        validation.merge(
            q50_by_segment.rename("q50"),
            left_on=["line_id", "hour_slot"],
            right_index=True,
            how="left",
        )["q50"]
        .fillna(float(train["duration_min"].median()))
        .to_numpy(dtype=float)
    )

    covered = 0
    alpha = 0.10
    gamma = 0.01
    trace_rows = []

    for index, (_, row) in enumerate(validation.iterrows()):
        width = 16.0 * (1 - alpha) / 0.90
        lower = float(q50[index]) - width
        upper = float(q50[index]) + width
        truth = float(row["duration_min"])
        is_covered = lower <= truth <= upper
        covered += int(is_covered)
        error = 1 - int(is_covered)
        alpha = max(0.001, min(0.499, alpha + gamma * (alpha - error)))
        trace_rows.append(
            {
                "trip_id": row["trip_id"],
                "covered": is_covered,
                "alpha": alpha,
            }
        )

    TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TRACE_PATH.open("a", encoding="utf-8") as trace_file:
        for row in trace_rows:
            trace_file.write(json.dumps(row) + "\n")

    return {
        "rows": len(validation),
        "coverage": covered / len(validation),
        "final_alpha": alpha,
    }


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))

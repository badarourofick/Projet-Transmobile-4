import pandas as pd

from transmobil.data.prepare import temporal_split


def test_temporal_split_uses_month_without_random_sampling() -> None:
    trips = pd.DataFrame(
        {
            "departure_ts": pd.to_datetime(
                [f"2025-{month:02d}-01" for month in (7, 8, 9)]
            ),
            "duration_min": [10.0, 20.0, 30.0],
        }
    )

    splits = temporal_split(trips)

    assert set(splits["train"]["departure_ts"].dt.month) == {7}
    assert set(splits["calibration"]["departure_ts"].dt.month) == {8}
    assert set(splits["validation"]["departure_ts"].dt.month) == {9}

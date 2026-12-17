import pandas as pd

from transmobil.quantile.boosting import prepare_features


def test_boosting_features_include_missingness_and_time() -> None:
    frame = pd.DataFrame(
        {
            "departure_ts": pd.to_datetime(["2025-09-01 18:30"]),
            "traffic_index": [float("nan")],
        }
    )
    prepared = prepare_features(frame)
    assert prepared.loc[0, "departure_hour"] == 18
    assert prepared.loc[0, "traffic_index_missing"] == 1
    assert prepared.loc[0, "traffic_index"] == -1.0

import numpy as np

from transmobil.quantile.train import correct_crossing, crossing_rate


def test_crossing_is_detected_before_correction() -> None:
    predictions = np.array([[10.0, 9.0, 12.0]])
    assert crossing_rate(predictions) == 1.0


def test_crossing_is_removed_after_correction() -> None:
    predictions = np.array(
        [
            [10.0, 9.0, 12.0],
            [8.0, 11.0, 10.0],
        ]
    )
    corrected = correct_crossing(predictions)
    assert np.all(np.diff(corrected, axis=1) >= 0)
    assert crossing_rate(corrected) == 0.0

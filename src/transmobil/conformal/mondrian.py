from __future__ import annotations

import numpy as np
import pandas as pd

from transmobil.conformal.calibrate import finite_sample_quantile


class MondrianCQR:
    def __init__(self, min_segment_size: int = 200, alpha: float = 0.10) -> None:
        if min_segment_size < 1:
            raise ValueError("min_segment_size must be positive")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be strictly between zero and one")
        self.min_segment_size = min_segment_size
        self.alpha = alpha
        self.segment_widths: dict[str, float] = {}

    @staticmethod
    def segment_key(frame: pd.DataFrame) -> pd.Series:
        hour = frame["departure_ts"].dt.hour
        peak = hour.between(7, 9) | hour.between(16, 19)
        peak_label = peak.map({True: "peak", False: "offpeak"})
        weather = frame["weather"].fillna("unknown").astype(str)
        return (
            frame["mode"].astype(str)
            + "|"
            + peak_label
            + "|"
            + weather
        )

    def calibrate(
        self,
        calibration: pd.DataFrame,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> tuple[pd.Series, np.ndarray]:
        y_true = calibration["duration_min"].to_numpy(dtype=float)
        scores = np.maximum(0.0, np.maximum(lower - y_true, y_true - upper))
        keys = self.segment_key(calibration)
        counts = keys.value_counts()
        fallback = float(np.quantile(scores, 1 - self.alpha, method="higher"))

        widths = pd.Series(index=keys.index, dtype=float)
        segment_names: dict[str, float] = {}
        for key in counts.index:
            mask = keys.eq(key).to_numpy()
            if int(mask.sum()) >= self.min_segment_size:
                segment_names[key] = finite_sample_quantile(scores[mask], self.alpha)
            else:
                segment_names[key] = fallback
            widths.loc[mask] = segment_names[key]
        self.segment_widths = {str(key): float(value) for key, value in segment_names.items()}
        return keys, widths.to_numpy(dtype=float)

    def apply(
        self,
        frame: pd.DataFrame,
        lower: np.ndarray,
        upper: np.ndarray,
        widths: pd.Series | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        keys = self.segment_key(frame)
        values = widths.to_numpy(dtype=float) if isinstance(widths, pd.Series) else np.asarray(widths)
        fallback = float(np.max(values)) if values.size else 0.0
        segment_width = np.array(
            [self.segment_widths.get(str(key), fallback) for key in keys],
            dtype=float,
        )
        return lower - segment_width, upper + segment_width

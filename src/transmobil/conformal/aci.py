from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ACI:
    gamma: float = 0.01
    alpha: float = 0.10
    alpha_min: float = 0.001
    alpha_max: float = 0.499

    def __post_init__(self) -> None:
        if not 0 < self.gamma:
            raise ValueError("gamma must be positive")
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be strictly between zero and one")

    def update(self, covered: bool) -> float:
        error = 1.0 - float(covered)
        self.alpha = float(
            np.clip(
                self.alpha + self.gamma * (self.alpha - error),
                self.alpha_min,
                self.alpha_max,
            )
        )
        return self.alpha

    def apply_stream(
        self,
        y_true: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        base_width: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y_true = np.asarray(y_true, dtype=float)
        lower = np.asarray(lower, dtype=float)
        upper = np.asarray(upper, dtype=float)
        base_width = np.asarray(base_width, dtype=float)

        adjusted_lower = np.empty_like(lower)
        adjusted_upper = np.empty_like(upper)
        alphas = np.empty_like(y_true)

        for index, (truth, base_lower, base_upper, width) in enumerate(
            zip(y_true, lower, upper, base_width, strict=True)
        ):
            scale = (1 - self.alpha) / (1 - 0.10)
            extra = max(0.0, width * scale - width)
            current_lower = base_lower - extra
            current_upper = base_upper + extra
            adjusted_lower[index] = current_lower
            adjusted_upper[index] = current_upper
            covered = bool(truth >= current_lower and truth <= current_upper)
            alphas[index] = self.alpha
            self.update(covered)

        return adjusted_lower, adjusted_upper, alphas

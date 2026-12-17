from __future__ import annotations

import numpy as np


def compare_house_and_mapie(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> dict:
    """Report empirical coverage and optional MAPIE availability without masking missing dependencies."""
    y_true = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    house_coverage = float(np.mean((y_true >= lower) & (y_true <= upper)))

    try:
        import mapie  # type: ignore

        mapie_available = True
        mapie_version = getattr(mapie, "__version__", "unknown")
    except ImportError:
        mapie_available = False
        mapie_version = None

    return {
        "house_coverage": house_coverage,
        "mapie_available": mapie_available,
        "mapie_version": mapie_version,
    }

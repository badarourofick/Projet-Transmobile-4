import numpy as np
import pandas as pd

from transmobil.conformal.aci import ACI
from transmobil.conformal.mondrian import MondrianCQR


def test_mondrian_groups_segments() -> None:
    frame = pd.DataFrame(
        {
            "departure_ts": pd.to_datetime(["2025-09-01 08:00", "2025-09-01 12:00"]),
            "mode": ["brt", "bus"],
            "weather": ["sec", "forte_pluie"],
        }
    )
    keys = MondrianCQR.segment_key(frame)
    assert keys.iloc[0] == "brt|peak|sec"
    assert keys.iloc[1] == "bus|offpeak|forte_pluie"


def test_aci_gamma_updates_alpha_toward_target() -> None:
    aci = ACI(gamma=0.01, alpha=0.10)
    initial = aci.alpha
    updated = aci.update(covered=False)
    assert updated < initial
    assert 0 < updated < 1


def test_aci_stream_returns_one_interval_per_row() -> None:
    aci = ACI(gamma=0.01)
    y_true = np.array([10.0, 11.0, 12.0])
    lower = np.array([9.0, 9.0, 9.0])
    upper = np.array([13.0, 13.0, 13.0])
    base_width = np.array([4.0, 4.0, 4.0])
    adjusted_lower, adjusted_upper, alphas = aci.apply_stream(
        y_true, lower, upper, base_width
    )
    assert len(adjusted_lower) == len(y_true)
    assert len(adjusted_upper) == len(y_true)
    assert len(alphas) == len(y_true)

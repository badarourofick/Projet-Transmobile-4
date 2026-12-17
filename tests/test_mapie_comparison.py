import numpy as np

from transmobil.conformal.mapie_comparison import compare_house_and_mapie


def test_mapie_comparison_reports_house_coverage() -> None:
    y_true = np.array([10.0, 20.0, 30.0])
    lower = np.array([8.0, 18.0, 28.0])
    upper = np.array([12.0, 22.0, 32.0])
    result = compare_house_and_mapie(y_true, lower, upper)
    assert result["house_coverage"] == 1.0
    assert isinstance(result["mapie_available"], bool)

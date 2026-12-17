from transmobil.data.replay import replay


def test_replay_runs_on_validation_stream() -> None:
    result = replay()
    assert result["rows"] == 500
    assert 0 <= result["coverage"] <= 1
    assert 0.001 <= result["final_alpha"] <= 0.499

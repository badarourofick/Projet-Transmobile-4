from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_required_project_directories_exist() -> None:
    required = [
        "src/transmobil/data",
        "src/transmobil/quantile",
        "src/transmobil/conformal",
        "src/transmobil/metrics",
        "src/transmobil/agent",
        "src/transmobil/api",
        "dashboard",
        "tests",
        "notebooks",
        "docs/sprints",
    ]
    assert all((ROOT / path).is_dir() for path in required)


def test_required_root_files_exist() -> None:
    required = ["README.md", "Makefile", "Dockerfile", "docker-compose.yml", "metrics.json", "predictions.csv"]
    assert all((ROOT / path).is_file() for path in required)

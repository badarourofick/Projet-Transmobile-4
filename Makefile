.PHONY: data train calibrate evaluate serve replay test lint

data:
	python -m transmobil.data.prepare

train:
	python -m transmobil.quantile.train
	python -m transmobil.quantile.third_model

calibrate:
	python -m transmobil.conformal.calibrate

evaluate:
	python -m transmobil.metrics.evaluate

serve:
	uvicorn transmobil.api.app:app --reload --host 0.0.0.0 --port 8000

replay:
	python -m transmobil.data.replay

test:
	pytest -q --cov=src/transmobil --cov-report=term-missing

lint:
	ruff check .
	mypy src/transmobil/conformal src/transmobil/agent

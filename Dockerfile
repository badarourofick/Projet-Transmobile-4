FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY data ./data
COPY dashboard ./dashboard
COPY models ./models
COPY config ./config
COPY logs ./logs
COPY metrics.json ./metrics.json
RUN python -m pip install --no-cache-dir -e .

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "transmobil.api.app:app", "--host", "0.0.0.0", "--port", "8000"]


FROM python:3.10-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    MLFLOW_MODEL_URI=/app/model_artifacts

COPY requirements-api.txt .

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-api.txt

COPY src/api ./src/api
COPY src/mlops ./src/mlops
COPY src/monitoring ./src/monitoring
COPY configs/label_mapping.json ./configs/label_mapping.json
COPY configs/drift_baseline.json ./configs/drift_baseline.json

# MLflow Champion version 1 artifacts
COPY model_artifacts/ ./model_artifacts/

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

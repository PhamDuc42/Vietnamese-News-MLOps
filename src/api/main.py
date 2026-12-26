
from pathlib import Path
import json
import sys
import logging
import time
import os
import secrets
import mlflow
import pandas as pd

from src.mlops.mlflow_config import setup_mlflow
from src.monitoring.drift_detector import DRIFT_DETECTOR
from fastapi import FastAPI, HTTPException, Header
from fastapi.responses import Response
from pydantic import BaseModel, Field

from prometheus_client import (
    Counter,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST,
)


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

MLFLOW_MODEL_URI = os.getenv(
    "MLFLOW_MODEL_URI",
    "models:/Vietnamese-News-Classifier@champion",
)

LABEL_PATH = PROJECT_ROOT / "configs" / "label_mapping.json"


# ============================================================
# LOGGING CONFIGURATION
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger("vietnamese_news_api")


# ============================================================
# PROMETHEUS METRICS
# ============================================================

HTTP_REQUESTS = Counter(
    "http_requests_total",
    "Total number of HTTP requests",
    ["method", "endpoint", "status_code"],
)

HTTP_ERRORS = Counter(
    "http_errors_total",
    "Total number of HTTP error responses",
    ["method", "endpoint", "status_code"],
)

HTTP_REQUEST_DURATION = Histogram(
    "http_request_duration_seconds",
    "HTTP request processing duration in seconds",
    ["method", "endpoint"],
)

PREDICTION_REQUESTS = Counter(
    "prediction_requests_total",
    "Total number of successful prediction requests",
)

PREDICTION_CATEGORIES = Counter(
    "prediction_categories_total",
    "Total number of predictions by category",
    ["category"],
)
PREDICTION_ERRORS = Counter(
    "prediction_errors_total",
    "Total number of failed prediction requests",
)


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Vietnamese News Classification API",
    description="API for classifying Vietnamese news into 11 categories.",
    version="1.1.0",
)


# ============================================================
# LOAD MODEL ARTIFACTS
# ============================================================

logger.info("Loading model from MLflow Model Registry...")

# Configure MLflow tracking URI.
setup_mlflow()

# Load the currently selected model version.
registered_model = mlflow.pyfunc.load_model(MLFLOW_MODEL_URI)

# Keep the official label mapping for API metadata.
with open(LABEL_PATH, "r", encoding="utf-8") as file:
    label_mapping = json.load(file)

logger.info(
    "MLflow model loaded successfully | model_uri=%s | num_classes=%d",
    MLFLOW_MODEL_URI,
    len(label_mapping),
)


# ============================================================
# REQUEST SCHEMA
# ============================================================

class NewsRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        description="Vietnamese news article text",
    )


# ============================================================
# REQUEST MONITORING MIDDLEWARE
# ============================================================

@app.middleware("http")
async def monitor_requests(request, call_next):
    start_time = time.perf_counter()

    method = request.method
    endpoint = request.url.path
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response

    finally:
        duration = time.perf_counter() - start_time

        # Avoid counting Prometheus scrapes as normal API traffic.
        if endpoint != "/metrics":
            HTTP_REQUESTS.labels(
                method=method,
                endpoint=endpoint,
                status_code=str(status_code),
            ).inc()

            HTTP_REQUEST_DURATION.labels(
                method=method,
                endpoint=endpoint,
            ).observe(duration)

            if status_code >= 400:
                HTTP_ERRORS.labels(
                    method=method,
                    endpoint=endpoint,
                    status_code=str(status_code),
                ).inc()

            logger.info(
                "HTTP request | method=%s | endpoint=%s | "
                "status=%s | duration=%.4fs",
                method,
                endpoint,
                status_code,
                duration,
            )


# ============================================================
# ROOT ENDPOINT
# ============================================================

@app.get("/")
def root():
    return {
        "message": "Vietnamese News Classification API",
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics",
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "MultinomialNB",
        "num_classes": len(label_mapping),
    }


# ============================================================
# PREDICTION ENDPOINT
# ============================================================

@app.post("/predict")
def predict(request: NewsRequest):
    text = request.text.strip()

    # if not text:
    #     raise HTTPException(
    #         status_code=400,
    #         detail="News text must not be empty.",
    #     )
    if not text:
        PREDICTION_ERRORS.inc()

        raise HTTPException(
            status_code=400,
            detail="News text must not be empty.",
        )
    try:
                # Predict using the registered MLflow model.
        input_data = pd.DataFrame({"text": [text]})
        prediction = registered_model.predict(input_data)

        predicted_id = int(
            prediction.iloc[0]["predicted_class_id"]
        )

        predicted_category = str(
            prediction.iloc[0]["predicted_category"]
        )

        confidence = float(
            prediction.iloc[0]["confidence"]
        )

        probability_results = json.loads(
            prediction.iloc[0]["probabilities"]
        )

        # Update prediction metrics.
        PREDICTION_REQUESTS.inc()
        PREDICTION_CATEGORIES.labels(
            category=predicted_category
        ).inc()
        DRIFT_DETECTOR.observe(text)
        # Log prediction metadata only. Do not log input text.
        logger.info(
            "Prediction completed | category=%s | confidence=%.6f",
            predicted_category,
            confidence,
        )

        return {
            "predicted_class_id": predicted_id,
            "predicted_category": predicted_category,
            "confidence": round(confidence, 6),
            "probabilities": probability_results,
        }

    except HTTPException:
        raise

    # except Exception:
    #     logger.exception("Prediction failed.")

    #     raise HTTPException(
    #         status_code=500,
    #         detail="Prediction failed due to an internal server error.",
    #     )
    except Exception:
        PREDICTION_ERRORS.inc()

        logger.exception("Prediction failed.")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal server error.",
        )


# ============================================================
# PROMETHEUS METRICS ENDPOINT
# ============================================================
@app.get("/metrics")
def metrics(authorization: str | None = Header(default=None)):
    metrics_token = os.getenv("METRICS_TOKEN")

    if not metrics_token:
        raise HTTPException(
            status_code=503,
            detail="Metrics authentication is not configured."
        )

    expected_token = f"Bearer {metrics_token}"

    # if not authorization or not secrets.compare_digest(
    #     authorization, expected_token
    # ):
    #     raise HTTPException(
    #         status_code=401,
    #         detail="Unauthorized"
    #     )
    if not authorization or not secrets.compare_digest(
        authorization, expected_token
    ):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "Bearer"}
    )
    return Response(
        generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )
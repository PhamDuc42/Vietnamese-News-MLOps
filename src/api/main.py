
from pathlib import Path
import json
import sys

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

MODEL_PATH = PROJECT_ROOT / "models" / "full_scale" / "naive_bayes.joblib"
LABEL_PATH = PROJECT_ROOT / "configs" / "label_mapping.json"

app = FastAPI(
    title="Vietnamese News Classification API",
    description="API for classifying Vietnamese news into 11 categories.",
    version="1.0.0"
)


# Load model artifacts once when the application starts
artifacts = joblib.load(MODEL_PATH)

model = artifacts["model"]
vectorizer = artifacts["vectorizer"]
tfidf = artifacts["tfidf"]

with open(LABEL_PATH, "r", encoding="utf-8") as file:
    label_mapping = json.load(file)


class NewsRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        description="Vietnamese news article text"
    )


@app.get("/")
def root():
    return {
        "message": "Vietnamese News Classification API",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "MultinomialNB",
        "num_classes": len(label_mapping)
    }


@app.post("/predict")
def predict(request: NewsRequest):
    text = request.text.strip()

    if not text:
        raise HTTPException(
            status_code=400,
            detail="News text must not be empty."
        )

    try:
        features = vectorizer.transform([text])
        features = tfidf.transform(features)

        predicted_id = int(model.predict(features)[0])
        probabilities = model.predict_proba(features)[0]

        probability_results = {
            label_mapping[str(int(class_id))]: round(float(probability), 6)
            for class_id, probability in zip(model.classes_, probabilities)
        }

        probability_results = dict(
            sorted(
                probability_results.items(),
                key=lambda item: item[1],
                reverse=True
            )
        )

        return {
            "predicted_class_id": predicted_id,
            "predicted_category": label_mapping[str(predicted_id)],
            "confidence": round(float(max(probabilities)), 6),
            "probabilities": probability_results
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )

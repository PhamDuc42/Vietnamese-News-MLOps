
import argparse
import json
from pathlib import Path

import joblib


# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Artifact paths
MODEL_PATH = PROJECT_ROOT / "models" / "full_scale" / "naive_bayes.joblib"
LABEL_PATH = PROJECT_ROOT / "configs" / "label_mapping.json"


def load_artifacts():
    """Load trained model, vectorizer, TF-IDF transformer and labels."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not LABEL_PATH.exists():
        raise FileNotFoundError(f"Label mapping not found: {LABEL_PATH}")

    artifacts = joblib.load(MODEL_PATH)

    model = artifacts["model"]
    vectorizer = artifacts["vectorizer"]
    tfidf = artifacts["tfidf"]

    with open(LABEL_PATH, "r", encoding="utf-8") as file:
        label_mapping = json.load(file)

    return model, vectorizer, tfidf, label_mapping


def predict_news(text):
    """
    Predict the category of a Vietnamese news article.

    Args:
        text: Full news article text.

    Returns:
        Dictionary containing predicted category and probabilities.
    """

    if not isinstance(text, str) or not text.strip():
        raise ValueError("News text must be a non-empty string.")

    model, vectorizer, tfidf, label_mapping = load_artifacts()

    # Apply exactly the same feature transformation as training
    features = vectorizer.transform([text])
    features = tfidf.transform(features)

    # Predict class
    predicted_id = int(model.predict(features)[0])
    predicted_label = label_mapping[str(predicted_id)]

    # Predict probabilities
    probabilities = model.predict_proba(features)[0]

    probability_results = {
        label_mapping[str(int(class_id))]: round(float(probability), 6)
        for class_id, probability in zip(model.classes_, probabilities)
    }

    # Sort probabilities from highest to lowest
    probability_results = dict(
        sorted(
            probability_results.items(),
            key=lambda item: item[1],
            reverse=True
        )
    )

    return {
        "predicted_class_id": predicted_id,
        "predicted_category": predicted_label,
        "confidence": round(float(max(probabilities)), 6),
        "probabilities": probability_results
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Vietnamese News Classification - Inference"
    )

    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="Full text of the Vietnamese news article"
    )

    args = parser.parse_args()

    result = predict_news(args.text)

    print("\n" + "=" * 60)
    print("VIETNAMESE NEWS CLASSIFICATION")
    print("=" * 60)

    print(f"\nPredicted category: {result['predicted_category']}")
    print(f"Confidence: {result['confidence']:.2%}")

    print("\nClass probabilities:")
    for category, probability in result["probabilities"].items():
        print(f"  {category:<25} {probability:.2%}")

    print("=" * 60)

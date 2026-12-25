
import json

import joblib
import pandas as pd
import mlflow.pyfunc


class NewsClassifierPyFunc(mlflow.pyfunc.PythonModel):
    """
    MLflow wrapper for the Vietnamese News Classifier.

    Input:
        DataFrame with a 'text' column.

    Output:
        predicted_class_id
        predicted_category
        confidence
        probabilities
    """

    def load_context(self, context):
        # Load complete preprocessing + classification bundle.
        artifacts = joblib.load(context.artifacts["model_bundle"])

        self.model = artifacts["model"]
        self.vectorizer = artifacts["vectorizer"]
        self.tfidf = artifacts["tfidf"]

        # Load the official label mapping.
        with open(
            context.artifacts["label_mapping"],
            "r",
            encoding="utf-8",
        ) as file:
            self.label_mapping = json.load(file)

    def predict(self, context, model_input, params=None):
        if not isinstance(model_input, pd.DataFrame):
            model_input = pd.DataFrame(model_input)

        if "text" not in model_input.columns:
            raise ValueError("Input must contain a 'text' column.")

        texts = model_input["text"].fillna("").astype(str).str.strip().tolist()

        if any(not text for text in texts):
            raise ValueError("News text must not be empty.")

        # Same preprocessing sequence as the existing API.
        features = self.vectorizer.transform(texts)
        features = self.tfidf.transform(features)

        predicted_ids = self.model.predict(features)
        probabilities = self.model.predict_proba(features)

        results = []

        for predicted_id, row_probabilities in zip(
            predicted_ids,
            probabilities,
        ):
            predicted_id = int(predicted_id)

            probability_results = {
                self.label_mapping[str(int(class_id))]: round(
                    float(probability), 6
                )
                for class_id, probability in zip(
                    self.model.classes_,
                    row_probabilities,
                )
            }

            probability_results = dict(
                sorted(
                    probability_results.items(),
                    key=lambda item: item[1],
                    reverse=True,
                )
            )

            results.append({
                "predicted_class_id": predicted_id,
                "predicted_category": self.label_mapping[str(predicted_id)],
                "confidence": round(float(max(row_probabilities)), 6),
                "probabilities": json.dumps(
                    probability_results,
                    ensure_ascii=False,
                ),
            })

        return pd.DataFrame(results)

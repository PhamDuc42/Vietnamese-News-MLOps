
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from src.mlops.mlflow_config import setup_mlflow
from src.mlops.registry_model import NewsClassifierPyFunc


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models/full_scale/dvc/naive_bayes.joblib"
LABEL_PATH = ROOT / "configs/label_mapping.json"

REGISTERED_MODEL_NAME = "Vietnamese-News-Classifier"


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model bundle not found: {MODEL_PATH}")

    if not LABEL_PATH.exists():
        raise FileNotFoundError(f"Label mapping not found: {LABEL_PATH}")

    experiment = setup_mlflow()
    client = MlflowClient()

    input_example = pd.DataFrame({
        "text": [
            "Chính phủ ban hành chính sách phát triển kinh tế.",
            "Đội tuyển bóng đá Việt Nam giành chiến thắng.",
        ]
    })

    # Generate an output example using the existing model.
    wrapper = NewsClassifierPyFunc()

    class Context:
        artifacts = {
            "model_bundle": str(MODEL_PATH),
            "label_mapping": str(LABEL_PATH),
        }

    wrapper.load_context(Context())
    output_example = wrapper.predict(None, input_example)

    signature = infer_signature(input_example, output_example)

    print("Experiment:", experiment.name)
    print("Registered model:", REGISTERED_MODEL_NAME)

    with mlflow.start_run(run_name="register_naive_bayes_model") as run:
        mlflow.set_tags({
            "project": "Vietnamese-News-MLOps",
            "model_type": "MultinomialNB",
            "dataset": "Vietnamese-News-Classification",
            "registration_method": "existing_dvc_model_bundle",
        })

        mlflow.log_params({
            "model": "MultinomialNB",
            "vectorizer": "HashingVectorizer",
            "tfidf": "TfidfTransformer",
            "num_classes": 11,
            "training_repeated": False,
        })

        model_info = mlflow.pyfunc.log_model(
            name="news_classifier",
            python_model=NewsClassifierPyFunc(),
            artifacts={
                "model_bundle": str(MODEL_PATH),
                "label_mapping": str(LABEL_PATH),
            },
            registered_model_name=REGISTERED_MODEL_NAME,
            input_example=input_example,
            signature=signature,
            pip_requirements=[
                "mlflow==3.18.2",
                "scikit-learn",
                "joblib",
                "pandas",
                "numpy",
            ],
            await_registration_for=120,
        )

        print("\nModel logged successfully.")
        print("Run ID:", run.info.run_id)
        print("Model URI:", model_info.model_uri)

    # Find the newest registered version.
    versions = client.search_model_versions(
        f"name='{REGISTERED_MODEL_NAME}'"
    )

    if not versions:
        raise RuntimeError("Model registration returned no versions.")

    latest_version = max(
        versions,
        key=lambda version: int(version.version),
    )

    client.set_registered_model_alias(
        REGISTERED_MODEL_NAME,
        "champion",
        latest_version.version,
    )

    print("\n--- REGISTRY RESULT ---")
    print("Model name:", REGISTERED_MODEL_NAME)
    print("Version:", latest_version.version)
    print("Alias: champion")
    print("Run ID:", latest_version.run_id)
    print("Status:", latest_version.status)


if __name__ == "__main__":
    main()

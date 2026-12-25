
import shutil
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.models import infer_signature

from src.mlops.registry_model import NewsClassifierPyFunc


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models/full_scale/dvc/naive_bayes.joblib"
LABEL_PATH = ROOT / "configs/label_mapping.json"
OUTPUT_PATH = ROOT / "model_artifacts"


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model bundle not found: {MODEL_PATH}")

    if not LABEL_PATH.exists():
        raise FileNotFoundError(f"Label mapping not found: {LABEL_PATH}")

    input_example = pd.DataFrame({
        "text": [
            "Chính phủ ban hành chính sách phát triển kinh tế.",
            "Đội tuyển bóng đá Việt Nam giành chiến thắng.",
        ]
    })

    wrapper = NewsClassifierPyFunc()

    class Context:
        artifacts = {
            "model_bundle": str(MODEL_PATH),
            "label_mapping": str(LABEL_PATH),
        }

    wrapper.load_context(Context())
    output_example = wrapper.predict(None, input_example)

    signature = infer_signature(input_example, output_example)

    if OUTPUT_PATH.exists():
        shutil.rmtree(OUTPUT_PATH)

    mlflow.pyfunc.save_model(
        path=str(OUTPUT_PATH),
        python_model=NewsClassifierPyFunc(),
        artifacts={
            "model_bundle": str(MODEL_PATH),
            "label_mapping": str(LABEL_PATH),
        },
        input_example=input_example,
        signature=signature,
        pip_requirements=[
            "mlflow==3.18.2",
            "scikit-learn==1.7.2",
            "joblib==1.6.0",
            "pandas==2.3.3",
            "numpy==2.2.6",
        ],
    )

    print("MLflow PyFunc package created successfully.")
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()

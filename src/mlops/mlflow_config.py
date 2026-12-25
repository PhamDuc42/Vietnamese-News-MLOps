
import os
from pathlib import Path

import mlflow


ROOT = Path(__file__).resolve().parents[2]
MLFLOW_DB = ROOT / "mlflow.db"
EXPERIMENT_NAME = "Vietnamese-News-Classification"


def setup_mlflow():
    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        f"sqlite:///{MLFLOW_DB.as_posix()}",
    )

    mlflow.set_tracking_uri(tracking_uri)

    experiment = mlflow.set_experiment(EXPERIMENT_NAME)

    return experiment

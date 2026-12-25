
from pathlib import Path
import json
import gc
import time

import joblib
import numpy as np
import pyarrow.parquet as pq
import mlflow

from src.mlops.mlflow_config import setup_mlflow

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)


ROOT = Path(__file__).resolve().parents[2]

TEST_PATH = ROOT / "data/full_scale_clean/test.parquet"
MODEL_PATH = ROOT / "models/full_scale/dvc/naive_bayes.joblib"
OUTPUT_DIR = ROOT / "reports/full_scale/evaluation"

BATCH_SIZE = 500
CLASSES = np.arange(11)


def read_batches(path):
    parquet = pq.ParquetFile(path)

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=["text", "label"]
    ):
        texts = batch.column(
            batch.schema.get_field_index("text")
        ).to_pylist()

        labels = np.asarray(
            batch.column(
                batch.schema.get_field_index("label")
            ).to_pylist(),
            dtype=np.int64
        )

        yield texts, labels



def main():
    experiment = setup_mlflow()

    print("=" * 70)
    print("FULL-SCALE TEST EVALUATION")
    print("=" * 70)
    print("MLflow experiment:", experiment.name)

    with mlflow.start_run(run_name="naive_bayes_test_evaluation"):

        mlflow.set_tags({
            "model_name": "naive_bayes",
            "dataset": "full_scale_test",
            "stage": "evaluation",
            "pipeline": "full_scale"
        })

        print("\nLoading MultinomialNB...")
        artifact = joblib.load(MODEL_PATH)

        model = artifact["model"]
        vectorizer = artifact["vectorizer"]
        tfidf = artifact["tfidf"]

        print("Model loaded successfully.")

        y_true_parts = []
        y_pred_parts = []

        start = time.time()
        processed = 0

        print("\nEvaluating test dataset...")

        for texts, labels in read_batches(TEST_PATH):
            X = vectorizer.transform(texts)
            X = tfidf.transform(X)

            predictions = model.predict(X)

            y_true_parts.append(labels)
            y_pred_parts.append(predictions)

            processed += len(labels)

            if processed % 20000 < BATCH_SIZE:
                print(f"Processed: {processed:,}", flush=True)

            del X, texts, labels, predictions
            gc.collect()

        y_true = np.concatenate(y_true_parts)
        y_pred = np.concatenate(y_pred_parts)

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )

        _, _, weighted_f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        )

        metrics = {
            "model": "naive_bayes",
            "dataset": "full_scale_test",
            "num_samples": len(y_true),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_macro": float(precision),
            "recall_macro": float(recall),
            "f1_macro": float(f1),
            "f1_weighted": float(weighted_f1),
            "evaluation_time_seconds": time.time() - start
        }

        report = classification_report(
            y_true,
            y_pred,
            labels=CLASSES,
            output_dict=True,
            zero_division=0
        )

        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=CLASSES
        )

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        metrics_path = OUTPUT_DIR / "test_metrics.json"
        report_path = OUTPUT_DIR / "test_classification_report.json"
        matrix_path = OUTPUT_DIR / "confusion_matrix.npy"

        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=4)

        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=4)

        np.save(matrix_path, matrix)

        mlflow.log_params({
            "model_name": "naive_bayes",
            "dataset": "full_scale_test",
            "batch_size": BATCH_SIZE,
            "num_samples": len(y_true),
            "number_of_classes": len(CLASSES)
        })

        mlflow.log_metrics({
            "accuracy": metrics["accuracy"],
            "precision_macro": metrics["precision_macro"],
            "recall_macro": metrics["recall_macro"],
            "f1_macro": metrics["f1_macro"],
            "f1_weighted": metrics["f1_weighted"],
            "evaluation_time_seconds": metrics["evaluation_time_seconds"]
        })

        mlflow.log_artifact(str(metrics_path), artifact_path="evaluation")
        mlflow.log_artifact(str(report_path), artifact_path="evaluation")
        mlflow.log_artifact(str(matrix_path), artifact_path="evaluation")

        print("\n" + "=" * 70)
        print("FINAL TEST RESULTS")
        print("=" * 70)

        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"{key}: {value:.6f}")
            else:
                print(f"{key}: {value}")

        print("\nConfusion matrix saved.")
        print("MLflow Run ID:", mlflow.active_run().info.run_id)
        print("Evaluation completed successfully.")

        marker_path = OUTPUT_DIR / ".evaluate.done"
        marker_path.write_text(
            "Full-scale test evaluation completed successfully.\n",
            encoding="utf-8"
        )

        del model, vectorizer, tfidf
        del y_true, y_pred, y_true_parts, y_pred_parts
        gc.collect()

if __name__ == "__main__":
    main()

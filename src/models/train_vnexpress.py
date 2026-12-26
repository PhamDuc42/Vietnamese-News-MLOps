
from pathlib import Path
import json
import gc
import time

import numpy as np
import pyarrow.parquet as pq
import joblib
import mlflow

from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs/models/vnexpress_experiment_config.json"
CLASSES = np.arange(11)


def load_config():
    with open(CONFIG_PATH, encoding="utf-8-sig") as f:
        return json.load(f)


def resolve(path):
    return ROOT / path


def read_batches(path, batch_size):
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(
        batch_size=batch_size,
        columns=["text", "label"],
    ):
        texts = batch.column(
            batch.schema.get_field_index("text")
        ).to_pylist()
        labels = np.asarray(
            batch.column(
                batch.schema.get_field_index("label")
            ).to_pylist(),
            dtype=np.int64,
        )
        yield texts, labels


def evaluate(model, vectorizer, tfidf, path, batch_size):
    y_true_parts = []
    y_pred_parts = []
    start = time.time()
    processed = 0

    for texts, labels in read_batches(path, batch_size):
        X = tfidf.transform(vectorizer.transform(texts))
        predictions = model.predict(X)

        y_true_parts.append(labels)
        y_pred_parts.append(predictions)
        processed += len(labels)

        if processed % 20000 < batch_size:
            print(f"Evaluated: {processed:,}", flush=True)

        del X, texts, labels, predictions
        gc.collect()

    y_true = np.concatenate(y_true_parts)
    y_pred = np.concatenate(y_pred_parts)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "f1_weighted": float(weighted_f1),
        "evaluation_time_seconds": time.time() - start,
        "num_samples": len(y_true),
    }

    report = classification_report(
        y_true,
        y_pred,
        labels=CLASSES,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=CLASSES)

    del y_true, y_pred, y_true_parts, y_pred_parts
    gc.collect()

    return metrics, report, matrix


def main():
    config = load_config()

    train_path = resolve(config["dataset"]["train_path"])
    val_path = resolve(config["dataset"]["validation_path"])
    test_path = resolve(config["dataset"]["test_path"])
    model_dir = resolve(config["outputs"]["model_dir"])
    report_dir = resolve(config["outputs"]["report_dir"])

    batch_size = config["vectorizer"]["batch_size"]
    experiment_name = config["experiment"]["name"]

    for path in [train_path, val_path, test_path]:
        if not path.exists():
            raise FileNotFoundError(path)

    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(
        f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    )
    experiment = mlflow.set_experiment(experiment_name)

    print("=" * 70)
    print("VNEXPRESS EXPERIMENTAL TRAINING")
    print("=" * 70)
    print("Experiment:", experiment.name)
    print("Training data:", train_path)
    print("Validation:", val_path)
    print("Test:", test_path)

    vectorizer = HashingVectorizer(
        n_features=config["vectorizer"]["n_features"],
        ngram_range=tuple(config["vectorizer"]["ngram_range"]),
        alternate_sign=config["vectorizer"]["alternate_sign"],
        norm=None,
        dtype=np.float32,
    )

    # Read expected row count from the actual Parquet dataset
    expected_train_rows = pq.ParquetFile(train_path).metadata.num_rows
    print("Expected training rows:", f"{expected_train_rows:,}")

    # Pass 1: calculate document frequencies
    print("\nPASS 1: Calculating IDF...")
    document_frequency = np.zeros(
        config["vectorizer"]["n_features"],
        dtype=np.int64,
    )
    class_counts = np.zeros(11, dtype=np.int64)
    total = 0

    for texts, labels in read_batches(train_path, batch_size):
        X = vectorizer.transform(texts)
        document_frequency += X.getnnz(axis=0)
        class_counts += np.bincount(labels, minlength=11)
        total += len(labels)

        if total % 50000 < batch_size:
            print(f"Processed: {total:,}/{expected_train_rows:,}", flush=True)

        del X, texts, labels
        gc.collect()

    if total != expected_train_rows:
        raise ValueError(
            f"Expected {expected_train_rows} train rows, got {total}"
        )

    if np.any(class_counts == 0):
        raise ValueError("At least one class is missing from training data")

    idf = (
        np.log((1.0 + total) / (1.0 + document_frequency)) + 1.0
    ).astype(np.float32)

    tfidf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True)
    tfidf.idf_ = idf

    # Pass 2: train MultinomialNB
    print("\nPASS 2: Training MultinomialNB...")
    model = MultinomialNB(alpha=config["training"]["alpha"])

    with mlflow.start_run(run_name="vnexpress_naive_bayes") as run:
        mlflow.set_tags({
            "pipeline": "vnexpress_experiment",
            "dataset": config["experiment"]["dataset_name"],
            "model_name": "naive_bayes",
            "stage": "training_and_evaluation",
            "baseline": "full_scale_champion",
        })

        mlflow.log_params({
            "training_samples": total,
            "number_of_classes": 11,
            "batch_size": batch_size,
            "n_features": config["vectorizer"]["n_features"],
            "ngram_range": str(config["vectorizer"]["ngram_range"]),
            "alpha": config["training"]["alpha"],
            "random_state": config["experiment"]["random_state"],
        })

        start = time.time()
        processed = 0

        for texts, labels in read_batches(train_path, batch_size):
            X = tfidf.transform(vectorizer.transform(texts))
            model.partial_fit(X, labels, classes=CLASSES)
            processed += len(labels)

            if processed % 50000 < batch_size:
                print(f"Training: {processed:,}/{total:,}", flush=True)

            del X, texts, labels
            gc.collect()

        training_time = time.time() - start
        mlflow.log_metric("training_time_seconds", training_time)

        # Save model to isolated directory
        model_path = model_dir / "naive_bayes.joblib"
        joblib.dump({
            "model": model,
            "vectorizer": vectorizer,
            "tfidf": tfidf,
        }, model_path, compress=3)

        np.save(model_dir / "idf.npy", idf)

        mlflow.log_artifact(str(model_path), artifact_path="model")
        mlflow.log_artifact(
            str(model_dir / "idf.npy"), artifact_path="model"
        )

        # Validation and test evaluation
        for split_name, split_path in [
            ("validation", val_path),
            ("test", test_path),
        ]:
            print(f"\nEvaluating {split_name}...")
            metrics, report, matrix = evaluate(
                model, vectorizer, tfidf, split_path, batch_size
            )

            split_dir = report_dir / split_name
            split_dir.mkdir(parents=True, exist_ok=True)

            metrics_path = split_dir / "metrics.json"
            report_path = split_dir / "classification_report.json"
            matrix_path = split_dir / "confusion_matrix.npy"

            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump(metrics, f, ensure_ascii=False, indent=4)

            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=4)

            np.save(matrix_path, matrix)

            mlflow.log_metrics({
                f"{split_name}_{key}": value
                for key, value in metrics.items()
                if isinstance(value, float)
            })

            mlflow.log_artifact(
                str(metrics_path), artifact_path=split_name
            )
            mlflow.log_artifact(
                str(report_path), artifact_path=split_name
            )
            mlflow.log_artifact(
                str(matrix_path), artifact_path=split_name
            )

            print(f"\n{split_name.upper()} METRICS")
            for key, value in metrics.items():
                print(f"{key}: {value}")

        print("\nMLflow Run ID:", run.info.run_id)

    print("\nVNEXPRESS EXPERIMENT COMPLETED")
    print("Model:", model_path)
    print("Reports:", report_dir)


if __name__ == "__main__":
    main()

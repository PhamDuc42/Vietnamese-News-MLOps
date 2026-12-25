
from pathlib import Path
import json
import gc
import time

import numpy as np
import pyarrow.parquet as pq
import joblib
import mlflow

from src.mlops.mlflow_config import setup_mlflow
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report
)


ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = ROOT / "configs/models/full_scale_config.json"
TRAIN_PATH = ROOT / "data/full_scale_clean/train.parquet"
VAL_PATH = ROOT / "data/full_scale_clean/validation.parquet"

MODEL_DIR = ROOT / "models/full_scale/dvc"
REPORT_DIR = ROOT / "reports/full_scale/models"

CLASSES = np.arange(11)


def load_config():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


def read_batches(path, batch_size):
    parquet = pq.ParquetFile(path)

    for batch in parquet.iter_batches(
        batch_size=batch_size,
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


def create_vectorizer(config):
    return HashingVectorizer(
        n_features=config["n_features"],
        ngram_range=tuple(config["ngram_range"]),
        alternate_sign=config["alternate_sign"],
        norm=None,
        dtype=np.float32
    )


def calculate_idf(vectorizer, train_path, batch_size):
    print("\nPASS 1: Calculating document frequencies...")

    document_frequency = np.zeros(
        vectorizer.n_features,
        dtype=np.int64
    )

    class_counts = np.zeros(11, dtype=np.int64)
    total_documents = 0

    start = time.time()

    for texts, labels in read_batches(train_path, batch_size):
        X = vectorizer.transform(texts)

        document_frequency += X.getnnz(axis=0)
        class_counts += np.bincount(
            labels,
            minlength=11
        )

        total_documents += len(labels)

        if total_documents % 50000 < batch_size:
            print(
                f"Processed: {total_documents:,} documents",
                flush=True
            )

        del X, texts, labels
        gc.collect()

    # Smoothed IDF, equivalent to sklearn's TfidfTransformer.
    idf = np.log(
        (1.0 + total_documents) /
        (1.0 + document_frequency)
    ) + 1.0

    print(f"Documents: {total_documents:,}")
    print(f"DF calculation time: {time.time() - start:.2f}s")

    return idf.astype(np.float32), class_counts


def create_tfidf(idf):
    transformer = TfidfTransformer(
        norm="l2",
        use_idf=True,
        smooth_idf=True
    )

    transformer.idf_ = idf

    return transformer


def create_model(name, params):
    if name == "naive_bayes":
        return MultinomialNB(
            alpha=params["alpha"]
        )

    if name == "sgd_logistic":
        return SGDClassifier(
            loss=params["loss"],
            alpha=params["alpha"],
            random_state=42,
            class_weight=None,
            max_iter=1,
            tol=None
        )

    if name == "sgd_svm":
        return SGDClassifier(
            loss=params["loss"],
            alpha=params["alpha"],
            random_state=42,
            class_weight=None,
            max_iter=1,
            tol=None
        )

    raise ValueError(f"Unknown model: {name}")


# def train_one_model(
#     name,
#     params,
#     vectorizer,
#     tfidf,
#     class_counts,
#     config
# ):
#     batch_size = config["vectorizer"]["batch_size"]

#     print("\n" + "=" * 70)
#     print(f"TRAINING: {name.upper()}")
#     print("=" * 70)

#     model = create_model(name, params)

#     total = int(class_counts.sum())

#     # Balanced sample weights for SGD models.
#     class_weights = total / (
#         len(CLASSES) * class_counts
#     )

#     start = time.time()
#     processed = 0

#     for texts, labels in read_batches(TRAIN_PATH, batch_size):
#         X = vectorizer.transform(texts)
#         X = tfidf.transform(X)

#         if name == "naive_bayes":
#             model.partial_fit(
#                 X,
#                 labels,
#                 classes=CLASSES
#             )
#         else:
#             sample_weights = class_weights[labels]

#             model.partial_fit(
#                 X,
#                 labels,
#                 classes=CLASSES,
#                 sample_weight=sample_weights
#             )

#         processed += len(labels)

#         if processed % 50000 < batch_size:
#             print(
#                 f"Training progress: {processed:,}/{total:,}",
#                 flush=True
#             )

#         del X, texts, labels
#         gc.collect()

#     training_time = time.time() - start

#     print(f"Training completed: {training_time:.2f}s")

#     # Validation in batches.
#     print("Evaluating on validation set...")

#     y_true_parts = []
#     y_pred_parts = []

#     for texts, labels in read_batches(VAL_PATH, batch_size):
#         X = vectorizer.transform(texts)
#         X = tfidf.transform(X)

#         predictions = model.predict(X)

#         y_true_parts.append(labels)
#         y_pred_parts.append(predictions)

#         del X, texts, labels, predictions
#         gc.collect()

#     y_true = np.concatenate(y_true_parts)
#     y_pred = np.concatenate(y_pred_parts)

#     precision, recall, f1, _ = precision_recall_fscore_support(
#         y_true,
#         y_pred,
#         average="macro",
#         zero_division=0
#     )

#     _, _, weighted_f1, _ = precision_recall_fscore_support(
#         y_true,
#         y_pred,
#         average="weighted",
#         zero_division=0
#     )

#     metrics = {
#         "model": name,
#         "accuracy": float(accuracy_score(y_true, y_pred)),
#         "precision_macro": float(precision),
#         "recall_macro": float(recall),
#         "f1_macro": float(f1),
#         "f1_weighted": float(weighted_f1),
#         "training_time_seconds": training_time
#     }

#     report = classification_report(
#         y_true,
#         y_pred,
#         labels=CLASSES,
#         output_dict=True,
#         zero_division=0
#     )

#     MODEL_DIR.mkdir(parents=True, exist_ok=True)
#     REPORT_DIR.mkdir(parents=True, exist_ok=True)

#     joblib.dump(
#         {
#             "model": model,
#             "vectorizer": vectorizer,
#             "tfidf": tfidf
#         },
#         MODEL_DIR / f"{name}.joblib",
#         compress=3
#     )

#     with open(
#         REPORT_DIR / f"{name}_classification_report.json",
#         "w",
#         encoding="utf-8"
#     ) as f:
#         json.dump(report, f, ensure_ascii=False, indent=4)

#     print("\nValidation metrics:")
#     for key, value in metrics.items():
#         if isinstance(value, float):
#             print(f"{key}: {value:.6f}")
#         else:
#             print(f"{key}: {value}")

#     del model, y_true, y_pred, y_true_parts, y_pred_parts
#     gc.collect()

#     return metrics


def train_one_model(
    name,
    params,
    vectorizer,
    tfidf,
    class_counts,
    config
):
    batch_size = config["vectorizer"]["batch_size"]

    print("\n" + "=" * 70)
    print(f"TRAINING: {name.upper()}")
    print("=" * 70)

    model = create_model(name, params)
    total = int(class_counts.sum())

    class_weights = total / (
        len(CLASSES) * class_counts
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run(run_name=name):

        # 1. Log parameters
        mlflow.set_tags({
            "model_name": name,
            "pipeline": "full_scale",
            "dataset": "vietnamese_news_1.35m",
            "framework": "scikit-learn",
            "stage": "training"
        })

        mlflow.log_params({
            "model_name": name,
            "batch_size": batch_size,
            "n_features": config["vectorizer"]["n_features"],
            "ngram_range": str(config["vectorizer"]["ngram_range"]),
            "alternate_sign": config["vectorizer"]["alternate_sign"],
            "training_samples": total,
            "number_of_classes": len(CLASSES),
            **params
        })

        # 2. Training
        start = time.time()
        processed = 0

        for texts, labels in read_batches(TRAIN_PATH, batch_size):
            X = vectorizer.transform(texts)
            X = tfidf.transform(X)

            if name == "naive_bayes":
                model.partial_fit(
                    X,
                    labels,
                    classes=CLASSES
                )
            else:
                sample_weights = class_weights[labels]

                model.partial_fit(
                    X,
                    labels,
                    classes=CLASSES,
                    sample_weight=sample_weights
                )

            processed += len(labels)

            if processed % 50000 < batch_size:
                print(
                    f"Training progress: {processed:,}/{total:,}",
                    flush=True
                )

            del X, texts, labels
            gc.collect()

        training_time = time.time() - start

        print(f"Training completed: {training_time:.2f}s")

        # 3. Validation
        print("Evaluating on validation set...")

        y_true_parts = []
        y_pred_parts = []

        for texts, labels in read_batches(VAL_PATH, batch_size):
            X = vectorizer.transform(texts)
            X = tfidf.transform(X)

            predictions = model.predict(X)

            y_true_parts.append(labels)
            y_pred_parts.append(predictions)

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
            "model": name,
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_macro": float(precision),
            "recall_macro": float(recall),
            "f1_macro": float(f1),
            "f1_weighted": float(weighted_f1),
            "training_time_seconds": training_time
        }

        report = classification_report(
            y_true,
            y_pred,
            labels=CLASSES,
            output_dict=True,
            zero_division=0
        )

        # 4. Save model bundle
        model_path = MODEL_DIR / f"{name}.joblib"

        joblib.dump(
            {
                "model": model,
                "vectorizer": vectorizer,
                "tfidf": tfidf
            },
            model_path,
            compress=3
        )

        # 5. Save classification report
        report_path = REPORT_DIR / f"{name}_classification_report.json"

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(report, f, ensure_ascii=False, indent=4)

        # 6. Log metrics to MLflow
        mlflow.log_metrics({
            key: value
            for key, value in metrics.items()
            if isinstance(value, float)
        })

        # 7. Log artifacts to MLflow
        mlflow.log_artifact(
            str(model_path),
            artifact_path="model_bundle"
        )

        mlflow.log_artifact(
            str(report_path),
            artifact_path="evaluation"
        )

        print("\nValidation metrics:")
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"{key}: {value:.6f}")
            else:
                print(f"{key}: {value}")

        print("MLflow Run ID:", mlflow.active_run().info.run_id)

    del model, y_true, y_pred, y_true_parts, y_pred_parts
    gc.collect()

    return metrics



def main():
    experiment = setup_mlflow()

    print("MLflow experiment:", experiment.name)
    print("MLflow experiment ID:", experiment.experiment_id)

    config = load_config()

    batch_size = config["vectorizer"]["batch_size"]

    print("=" * 70)
    print("FULL-SCALE TRAINING PIPELINE")
    print("=" * 70)
    print(f"Batch size: {batch_size}")
    print(f"Features: {config['vectorizer']['n_features']}")

    vectorizer = create_vectorizer(config["vectorizer"])

    idf, class_counts = calculate_idf(
        vectorizer,
        TRAIN_PATH,
        batch_size
    )

    tfidf = create_tfidf(idf)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    np.save(MODEL_DIR / "idf.npy", idf)

    results = []

    for name, params in config["training"]["models"].items():
        result = train_one_model(
            name,
            params,
            vectorizer,
            tfidf,
            class_counts,
            config
        )

        results.append(result)

        gc.collect()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        REPORT_DIR / "model_comparison.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    print("\n" + "=" * 70)
    print("FULL-SCALE TRAINING COMPLETED")
    print("=" * 70)

    for result in results:
        print(
            f"{result['model']:15s} "
            f"Macro F1: {result['f1_macro']:.4f} "
            f"Accuracy: {result['accuracy']:.4f}"
        )


if __name__ == "__main__":
    main()

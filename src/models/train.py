
import json
import time
from pathlib import Path

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "processed"
CONFIG_DIR = ROOT_DIR / "configs"
MODEL_DIR = ROOT_DIR / "models" / "trained"
REPORT_DIR = ROOT_DIR / "reports" / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD CONFIGURATIONS
# ============================================================

def load_configs():
    with open(CONFIG_DIR / "label_mapping.json", encoding="utf-8") as f:
        label_mapping = json.load(f)

    with open(
        CONFIG_DIR / "models" / "tfidf_config.json",
        encoding="utf-8"
    ) as f:
        tfidf_config = json.load(f)

    with open(
        CONFIG_DIR / "models" / "training_config.json",
        encoding="utf-8"
    ) as f:
        training_config = json.load(f)

    return label_mapping, tfidf_config, training_config


# ============================================================
# 3. LOAD DATA
# ============================================================

def load_data():
    print("\nLoading datasets...")

    train_df = pd.read_parquet(DATA_DIR / "train.parquet")
    val_df = pd.read_parquet(DATA_DIR / "validation.parquet")

    X_train = train_df["text"].fillna("").astype(str)
    y_train = train_df["label"].astype(int)

    X_val = val_df["text"].fillna("").astype(str)
    y_val = val_df["label"].astype(int)

    print(f"Train samples: {len(train_df):,}")
    print(f"Validation samples: {len(val_df):,}")

    return X_train, y_train, X_val, y_val


# ============================================================
# 4. BUILD MODELS
# ============================================================

def build_models(config):
    nb_config = config["models"]["naive_bayes"]
    lr_config = config["models"]["logistic_regression"]
    svm_config = config["models"]["linear_svm"]

    models = {
        "naive_bayes": MultinomialNB(
            alpha=nb_config["alpha"]
        ),

        "logistic_regression": LogisticRegression(
            C=lr_config["C"],
            max_iter=lr_config["max_iter"],
            class_weight=lr_config["class_weight"],
            random_state=config["random_state"]
        ),

        "linear_svm": LinearSVC(
            C=svm_config["C"],
            class_weight=svm_config["class_weight"],
            random_state=config["random_state"]
        )
    }

    return models


# ============================================================
# 5. EVALUATION
# ============================================================

def evaluate_model(model, X_val, y_val, label_mapping, model_name):
    predictions = model.predict(X_val)

    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(y_val, predictions),
        "precision_macro": precision_score(
            y_val, predictions, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_val, predictions, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y_val, predictions, average="macro", zero_division=0
        ),
        "f1_weighted": f1_score(
            y_val, predictions, average="weighted", zero_division=0
        )
    }

    target_names = [
        label_mapping[str(i)]
        for i in sorted(int(k) for k in label_mapping.keys())
    ]

    labels = sorted(int(k) for k in label_mapping.keys())

    report = classification_report(
        y_val,
        predictions,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(
        REPORT_DIR / f"{model_name}_classification_report.csv",
        encoding="utf-8-sig"
    )

    matrix = confusion_matrix(
        y_val,
        predictions,
        labels=labels
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=target_names,
        columns=target_names
    )

    matrix_df.to_csv(
        REPORT_DIR / f"{model_name}_confusion_matrix.csv",
        encoding="utf-8-sig"
    )

    return metrics


# ============================================================
# 6. MAIN TRAINING PIPELINE
# ============================================================

def main():
    print("=" * 70)
    print("VIETNAMESE NEWS CLASSIFICATION - MODEL TRAINING")
    print("=" * 70)

    label_mapping, tfidf_config, training_config = load_configs()

    X_train, y_train, X_val, y_val = load_data()

    # --------------------------------------------------------
    # TF-IDF
    # --------------------------------------------------------

    print("\nBuilding TF-IDF features...")

    vectorizer = TfidfVectorizer(
        max_features=tfidf_config["max_features"],
        ngram_range=tuple(tfidf_config["ngram_range"]),
        min_df=tfidf_config["min_df"],
        max_df=tfidf_config["max_df"],
        sublinear_tf=tfidf_config["sublinear_tf"],
        lowercase=tfidf_config["lowercase"],
        strip_accents=tfidf_config["strip_accents"]
    )

    start_time = time.time()

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_val_tfidf = vectorizer.transform(X_val)

    vectorization_time = time.time() - start_time

    print(f"TF-IDF vocabulary size: {len(vectorizer.vocabulary_):,}")
    print(f"Train matrix shape: {X_train_tfidf.shape}")
    print(f"Validation matrix shape: {X_val_tfidf.shape}")
    print(f"Vectorization time: {vectorization_time:.2f} seconds")

    # Save vectorizer
    joblib.dump(
        vectorizer,
        MODEL_DIR / "tfidf_vectorizer.joblib"
    )

    # --------------------------------------------------------
    # Model training and evaluation
    # --------------------------------------------------------

    models = build_models(training_config)

    all_results = []

    for model_name, model in models.items():
        print("\n" + "=" * 70)
        print(f"TRAINING: {model_name.upper()}")
        print("=" * 70)

        start_time = time.time()

        model.fit(X_train_tfidf, y_train)

        training_time = time.time() - start_time

        print(f"Training time: {training_time:.2f} seconds")

        metrics = evaluate_model(
            model,
            X_val_tfidf,
            y_val,
            label_mapping,
            model_name
        )

        metrics["training_time_seconds"] = training_time
        metrics["vectorization_time_seconds"] = vectorization_time

        all_results.append(metrics)

        # Save classifier
        joblib.dump(
            model,
            MODEL_DIR / f"{model_name}.joblib"
        )

        print("\nValidation metrics:")

        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")

    # --------------------------------------------------------
    # Save comparison results
    # --------------------------------------------------------

    results_df = pd.DataFrame(all_results)

    results_df = results_df.sort_values(
        by="f1_macro",
        ascending=False
    )

    results_df.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)

    print(results_df.to_string(index=False))

    print("\nBest model:", results_df.iloc[0]["model"])
    print("Best Macro F1:", round(results_df.iloc[0]["f1_macro"], 4))

    print("\nTraining completed successfully.")


if __name__ == "__main__":
    main()

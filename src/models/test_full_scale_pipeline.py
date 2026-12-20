
from pathlib import Path
import json
import gc

import numpy as np
import pyarrow.parquet as pq

from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import SGDClassifier


ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = ROOT / "configs/models/full_scale_config.json"
TRAIN_PATH = ROOT / "data/full_scale_clean/train.parquet"


def main():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        config = json.load(f)

    batch_size = config["vectorizer"]["batch_size"]

    print("=" * 65)
    print("FULL-SCALE PIPELINE SMOKE TEST")
    print("=" * 65)

    parquet = pq.ParquetFile(TRAIN_PATH)

    batch = next(
        parquet.iter_batches(
            batch_size=1000,
            columns=["text", "label"]
        )
    )

    texts = batch.column("text").to_pylist()
    labels = np.asarray(
        batch.column("label").to_pylist(),
        dtype=np.int64
    )

    print(f"Loaded samples: {len(texts)}")

    vectorizer = HashingVectorizer(
        n_features=config["vectorizer"]["n_features"],
        ngram_range=tuple(config["vectorizer"]["ngram_range"]),
        alternate_sign=False,
        norm=None,
        dtype=np.float32
    )

    X = vectorizer.transform(texts)

    print(f"Hashing matrix shape: {X.shape}")
    print(f"Hashing matrix dtype: {X.dtype}")
    print(f"Non-zero elements: {X.nnz:,}")

    # Test TF-IDF transformation.
    transformer = TfidfTransformer(
        norm="l2",
        use_idf=False
    )

    X_tfidf = transformer.fit_transform(X)

    print(f"TF-IDF matrix shape: {X_tfidf.shape}")
    print(f"TF-IDF matrix dtype: {X_tfidf.dtype}")

    # Test Naive Bayes.
    nb = MultinomialNB(alpha=1.0)
    nb.partial_fit(
        X_tfidf,
        labels,
        classes=np.arange(11)
    )

    nb_predictions = nb.predict(X_tfidf)

    print(f"Naive Bayes predictions: {len(nb_predictions)}")

    # Test SGD Logistic Regression.
    logistic = SGDClassifier(
        loss="log_loss",
        random_state=42
    )

    logistic.partial_fit(
        X_tfidf,
        labels,
        classes=np.arange(11)
    )

    logistic_predictions = logistic.predict(X_tfidf)

    print(f"SGD Logistic predictions: {len(logistic_predictions)}")

    # Test SGD SVM.
    svm = SGDClassifier(
        loss="hinge",
        random_state=42
    )

    svm.partial_fit(
        X_tfidf,
        labels,
        classes=np.arange(11)
    )

    svm_predictions = svm.predict(X_tfidf)

    print(f"SGD SVM predictions: {len(svm_predictions)}")

    assert X_tfidf.shape[0] == 1000
    assert X_tfidf.shape[1] == config["vectorizer"]["n_features"]
    assert len(np.unique(nb_predictions)) > 0
    assert len(np.unique(logistic_predictions)) > 0
    assert len(np.unique(svm_predictions)) > 0

    print("\n" + "=" * 65)
    print("SMOKE TEST PASSED")
    print("=" * 65)

    del X, X_tfidf, texts, labels
    gc.collect()


if __name__ == "__main__":
    main()

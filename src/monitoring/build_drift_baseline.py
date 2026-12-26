
from pathlib import Path
import json

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data" / "full_scale_clean" / "train.parquet"
OUTPUT_PATH = PROJECT_ROOT / "configs" / "drift_baseline.json"

FEATURES = [
    "char_length",
    "word_count",
    "digit_ratio",
    "non_ascii_ratio",
]

NUM_BINS = 10


def extract_features(texts):
    rows = []

    for value in texts:
        text = str(value) if value is not None else ""
        length = len(text)

        rows.append({
            "char_length": float(length),
            "word_count": float(len(text.split())),
            "digit_ratio": (
                sum(ch.isdigit() for ch in text) / length
                if length else 0.0
            ),
            "non_ascii_ratio": (
                sum(ord(ch) > 127 for ch in text) / length
                if length else 0.0
            ),
        })

    return pd.DataFrame(rows, columns=FEATURES)


def build_feature_baseline(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        raise ValueError("Cannot build baseline from empty values.")

    quantiles = np.linspace(0, 1, NUM_BINS + 1)
    edges = np.quantile(values, quantiles)
    edges = np.unique(edges)

    if len(edges) < 2:
        value = float(edges[0])
        edges = np.array([value - 0.5, value + 0.5])

    # Keep values outside the training range in the first/last bins.
    edges[0] = -1e12
    edges[-1] = 1e12

    counts, _ = np.histogram(values, bins=edges)
    proportions = counts / counts.sum()

    return {
        "edges": edges.tolist(),
        "proportions": proportions.tolist(),
    }


def main():
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_PATH}"
        )

    print(f"Loading training data: {TRAIN_PATH}")

    # Only the text column is needed.
    df = pd.read_parquet(TRAIN_PATH, columns=["text"])

    print(f"Training rows: {len(df):,}")
    print("Extracting reference features...")

    features = extract_features(df["text"])

    baseline = {
        "version": 1,
        "source": "data/full_scale_clean/train.parquet",
        "sample_count": int(len(features)),
        "features": {},
    }

    for feature in FEATURES:
        baseline["features"][feature] = build_feature_baseline(
            features[feature].to_numpy()
        )

        print(
            f"{feature}: "
            f"{len(baseline['features'][feature]['proportions'])} bins"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(
            baseline,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nBaseline saved: {OUTPUT_PATH}")
    print(f"Reference samples: {baseline['sample_count']:,}")


if __name__ == "__main__":
    main()

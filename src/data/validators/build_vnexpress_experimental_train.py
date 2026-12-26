
import json
import hashlib
import re
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


# ============================================================
# PATH CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[3]

TRAIN_PATH = ROOT_DIR / "data/full_scale_clean/train.parquet"

CANDIDATE_PATH = (
    ROOT_DIR
    / "data/candidates/vnexpress/"
    / "vnexpress_candidate_20261227_023248.parquet"
)

LABEL_MAPPING_PATH = ROOT_DIR / "configs/label_mapping.json"

OUTPUT_DIR = ROOT_DIR / "data/experiments/vnexpress"

OUTPUT_NAME = "vnexpress_train_augmented_20261227.parquet"
REPORT_NAME = "vnexpress_train_augmented_report_20261227.json"

EXPECTED_COLUMNS = ["label", "title", "description", "text"]


# ============================================================
# HELPERS
# ============================================================

def calculate_text_hash(text):
    normalized = re.sub(r"\s+", " ", str(text)).strip().casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def load_label_mapping():
    with open(LABEL_MAPPING_PATH, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    return {name: int(label_id) for label_id, name in mapping.items()}


def validate_labels(train_df, candidate_df, label_mapping):
    valid_ids = set(label_mapping.values())
    valid_names = set(label_mapping.keys())

    train_labels = set(train_df["label"].unique())
    candidate_labels = set(candidate_df["label"].unique())

    if not train_labels.issubset(valid_ids):
        raise ValueError(
            f"Invalid labels in original Train: {train_labels - valid_ids}"
        )

    unknown_names = candidate_labels - valid_names

    if unknown_names:
        raise ValueError(
            f"Unknown Candidate labels: {unknown_names}"
        )


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("BUILD VNEXPRESS EXPERIMENTAL TRAIN")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / OUTPUT_NAME
    report_path = OUTPUT_DIR / REPORT_NAME

    # Never overwrite existing experiment files.
    if output_path.exists() or report_path.exists():
        raise FileExistsError(
            "Experimental output already exists. "
            "Choose a new output filename before running again."
        )

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    print("\nLoading original Train...")
    train_df = pd.read_parquet(TRAIN_PATH)

    print("Loading VnExpress Candidate...")
    candidate_df = pd.read_parquet(CANDIDATE_PATH)

    print(f"Original Train: {len(train_df):,}")
    print(f"Candidate: {len(candidate_df):,}")

    # --------------------------------------------------------
    # Validate schemas
    # --------------------------------------------------------

    if train_df.columns.tolist() != EXPECTED_COLUMNS:
        raise ValueError(
            f"Unexpected Train schema: {train_df.columns.tolist()}"
        )

    required_candidate_columns = {"title", "text", "label"}

    missing = required_candidate_columns - set(candidate_df.columns)

    if missing:
        raise ValueError(
            f"Missing Candidate columns: {missing}"
        )

    # --------------------------------------------------------
    # Map labels
    # --------------------------------------------------------

    label_mapping = load_label_mapping()

    validate_labels(train_df, candidate_df, label_mapping)

    candidate_df = candidate_df.copy()

    candidate_df["label"] = candidate_df["label"].map(label_mapping)

    if candidate_df["label"].isna().any():
        raise ValueError("Some Candidate labels could not be mapped.")

    candidate_df["label"] = candidate_df["label"].astype("int64")

    # --------------------------------------------------------
    # Normalize Candidate schema
    # --------------------------------------------------------

    candidate_train = pd.DataFrame({
        "label": candidate_df["label"],
        "title": candidate_df["title"],
        "description": "",
        "text": candidate_df["text"],
    })

    candidate_train = candidate_train[EXPECTED_COLUMNS]

    candidate_train["label"] = candidate_train["label"].astype("int64")

    # --------------------------------------------------------
    # Basic quality checks
    # --------------------------------------------------------

    if candidate_train[["title", "text"]].isna().any().any():
        raise ValueError("Candidate contains null title/text.")

    if candidate_train["text"].astype(str).str.strip().eq("").any():
        raise ValueError("Candidate contains empty text.")

    if candidate_train["label"].nunique() > len(label_mapping):
        raise ValueError("Unexpected number of Candidate classes.")

    # --------------------------------------------------------
    # Cross-dataset duplicate safety check
    # --------------------------------------------------------

    print("\nChecking exact text duplicates...")

    train_hashes = set(
        train_df["text"].map(calculate_text_hash)
    )

    candidate_hashes = candidate_train["text"].map(calculate_text_hash)

    if candidate_hashes.duplicated().any():
        raise ValueError("Candidate contains internal duplicate texts.")

    overlap = set(candidate_hashes) & train_hashes

    if overlap:
        raise ValueError(
            f"Found {len(overlap)} duplicate texts against original Train."
        )

    print("Internal Candidate duplicates: 0")
    print("Duplicates against original Train: 0")

    # --------------------------------------------------------
    # Combine datasets
    # --------------------------------------------------------

    experimental_train = pd.concat(
        [train_df, candidate_train],
        ignore_index=True
    )

    experimental_train["label"] = experimental_train["label"].astype(
        "int64"
    )

    expected_rows = len(train_df) + len(candidate_train)

    if len(experimental_train) != expected_rows:
        raise RuntimeError("Unexpected final row count.")

    if experimental_train[EXPECTED_COLUMNS].isna().any().any():
        raise RuntimeError("Experimental Train contains null values.")

    # --------------------------------------------------------
    # Save experiment dataset
    # --------------------------------------------------------

    experimental_train.to_parquet(
        output_path,
        index=False
    )

    # --------------------------------------------------------
    # Save report
    # --------------------------------------------------------

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "original_train": str(TRAIN_PATH.relative_to(ROOT_DIR)),
        "candidate": str(CANDIDATE_PATH.relative_to(ROOT_DIR)),
        "output": str(output_path.relative_to(ROOT_DIR)),
        "original_train_rows": len(train_df),
        "candidate_rows": len(candidate_train),
        "experimental_train_rows": len(experimental_train),
        "duplicate_with_original_train": 0,
        "internal_candidate_duplicates": 0,
        "candidate_description_policy": "empty_string",
        "columns": EXPECTED_COLUMNS,
        "label_distribution": {
            str(int(k)): int(v)
            for k, v in experimental_train["label"].value_counts().sort_index().items()
        },
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=4)

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("EXPERIMENTAL TRAIN CREATED")
    print("=" * 70)

    print(f"Original Train: {len(train_df):,}")
    print(f"New Candidate: {len(candidate_train):,}")
    print(f"Experimental Train: {len(experimental_train):,}")

    print("\nLabel distribution:")
    print(
        experimental_train["label"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nOutput:")
    print(output_path)

    print("\nReport:")
    print(report_path)

    print("\nOriginal dataset was not modified.")
    print("Champion and MLflow were not modified.")


if __name__ == "__main__":
    main()

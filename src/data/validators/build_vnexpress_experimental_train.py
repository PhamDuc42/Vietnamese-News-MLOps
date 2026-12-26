import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


# ============================================================
# PATH CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[3]

TRAIN_PATH = ROOT_DIR / "data/full_scale_clean/train.parquet"
CANDIDATE_DIR = ROOT_DIR / "data/candidates/vnexpress"
LABEL_MAPPING_PATH = ROOT_DIR / "configs/label_mapping.json"

OUTPUT_DIR = ROOT_DIR / "data/experiments/vnexpress_20261227"

OUTPUT_PATH = OUTPUT_DIR / "train_experimental.parquet"
REPORT_PATH = OUTPUT_DIR / "experiment_report.json"

EXPECTED_COLUMNS = ["label", "title", "description", "text"]


# ============================================================
# HELPERS
# ============================================================

def calculate_text_hash(text):
    normalized = re.sub(r"\s+", " ", str(text)).strip().casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def calculate_file_hash(path):
    sha256 = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def atomic_write_json(data, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)

    fd, temp_name = tempfile.mkstemp(
        dir=destination.parent,
        suffix=".tmp"
    )
    os.close(fd)

    temp_path = Path(temp_name)

    try:
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)

        os.replace(temp_path, destination)

    finally:
        if temp_path.exists():
            temp_path.unlink()


def load_label_mapping():
    with open(LABEL_MAPPING_PATH, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    return {name: int(label_id) for label_id, name in mapping.items()}


def find_latest_candidate():
    candidates = list(CANDIDATE_DIR.glob("vnexpress_candidate_*.parquet"))

    if not candidates:
        raise FileNotFoundError(
            f"No Candidate Parquet found in {CANDIDATE_DIR}"
        )

    candidates.sort(
        key=lambda p: (p.stat().st_mtime_ns, p.name),
        reverse=True
    )

    return candidates[0]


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


def atomic_write_parquet(df, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)

    fd, temp_name = tempfile.mkstemp(
        dir=destination.parent,
        suffix=".parquet.tmp"
    )
    os.close(fd)

    temp_path = Path(temp_name)

    try:
        df.to_parquet(temp_path, index=False, engine="pyarrow")

        # Verify temporary Parquet before replacing the destination.
        check_df = pd.read_parquet(temp_path)

        if len(check_df) != len(df):
            raise RuntimeError("Temporary Parquet row count mismatch.")

        if check_df.columns.tolist() != EXPECTED_COLUMNS:
            raise RuntimeError("Temporary Parquet schema mismatch.")

        os.replace(temp_path, destination)

    finally:
        if temp_path.exists():
            temp_path.unlink()


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Build isolated VnExpress experimental training dataset."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and report without writing output files."
    )
    args = parser.parse_args()

    print("=" * 70)
    print("BUILD VNEXPRESS EXPERIMENTAL TRAIN")
    print("=" * 70)

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(TRAIN_PATH)

    if not LABEL_MAPPING_PATH.exists():
        raise FileNotFoundError(LABEL_MAPPING_PATH)

    candidate_path = find_latest_candidate()

    print(f"\nOriginal Train: {TRAIN_PATH}")
    print(f"Candidate: {candidate_path}")
    print(f"Output: {OUTPUT_PATH}")

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    print("\nLoading Original Train...")
    train_df = pd.read_parquet(TRAIN_PATH)

    print("Loading Candidate...")
    candidate_df = pd.read_parquet(candidate_path)

    print(f"Original Train rows: {len(train_df):,}")
    print(f"Candidate rows: {len(candidate_df):,}")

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
        raise ValueError(f"Missing Candidate columns: {missing}")

    # --------------------------------------------------------
    # Validate and map labels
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
    # Quality checks
    # --------------------------------------------------------

    if candidate_train[["title", "text"]].isna().any().any():
        raise ValueError("Candidate contains null title/text.")

    if candidate_train["text"].astype(str).str.strip().eq("").any():
        raise ValueError("Candidate contains empty text.")

    if candidate_train["title"].astype(str).str.strip().eq("").any():
        raise ValueError("Candidate contains empty titles.")

    if candidate_train.empty:
        raise ValueError("Candidate dataset is empty.")

    # --------------------------------------------------------
    # Duplicate checks
    # --------------------------------------------------------

    print("\nChecking text duplicates...")

    train_hashes = set(train_df["text"].map(calculate_text_hash))
    candidate_hashes = candidate_train["text"].map(calculate_text_hash)

    if candidate_hashes.duplicated().any():
        raise ValueError("Candidate contains internal duplicate texts.")

    overlap = set(candidate_hashes) & train_hashes

    if overlap:
        raise ValueError(
            f"Found {len(overlap)} duplicate texts against Original Train."
        )

    print("Internal Candidate duplicates: 0")
    print("Duplicates against Original Train: 0")

    # --------------------------------------------------------
    # Build experimental dataset from scratch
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
    # Build report
    # --------------------------------------------------------

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "original_train": str(TRAIN_PATH.relative_to(ROOT_DIR)),
        "candidate": str(candidate_path.relative_to(ROOT_DIR)),
        "candidate_sha256": calculate_file_hash(candidate_path),
        "output": str(OUTPUT_PATH.relative_to(ROOT_DIR)),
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
        "dry_run": args.dry_run,
    }

    # --------------------------------------------------------
    # Dry run or atomic save
    # --------------------------------------------------------

    if args.dry_run:
        print("\nDRY RUN: No output files were modified.")

    else:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        atomic_write_parquet(experimental_train, OUTPUT_PATH)

        report["output_sha256"] = calculate_file_hash(OUTPUT_PATH)

        atomic_write_json(report, REPORT_PATH)

        print("\nExperimental Train and report saved successfully.")

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("EXPERIMENTAL TRAIN SUMMARY")
    print("=" * 70)

    print(f"Original Train: {len(train_df):,}")
    print(f"Candidate: {len(candidate_train):,}")
    print(f"Experimental Train: {len(experimental_train):,}")

    print("\nLabel distribution:")
    print(
        experimental_train["label"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    if args.dry_run:
        print("\nNo files were written.")
    else:
        print(f"\nOutput: {OUTPUT_PATH}")
        print(f"Report: {REPORT_PATH}")

    print("\nOriginal Train was not modified.")
    print("Validation and Test were not modified.")
    print("Champion and MLflow were not modified.")


if __name__ == "__main__":
    main()

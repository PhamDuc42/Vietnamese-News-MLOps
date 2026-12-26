
import argparse
import hashlib
import json
import logging
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]

CANDIDATE_DIR = PROJECT_ROOT / "data" / "candidates" / "vnexpress"
REPORT_DIR = PROJECT_ROOT / "reports" / "candidates" / "vnexpress"

VALID_LABELS = [
    "Thời sự",
    "Thế giới",
    "Kinh doanh",
    "Khoa học - Công nghệ",
    "Bất động sản",
    "Sức khỏe",
    "Thể thao",
    "Giải trí",
    "Pháp luật",
    "Giáo dục",
    "Đời sống",
]

REQUIRED_COLUMNS = [
    "candidate_id",
    "title",
    "text",
    "label",
    "source",
    "source_category",
    "url",
    "published_at",
    "text_hash",
    "collected_at",
]

MIN_TEXT_LENGTH = 200
MIN_LABEL_SAMPLES_WARNING = 20

# Chuẩn hóa tên chuyên mục nguồn về nhãn chuẩn.
SOURCE_CATEGORY_MAP = {
    "thoi su": "Thời sự",
    "the gioi": "Thế giới",
    "kinh doanh": "Kinh doanh",
    "khoa hoc cong nghe": "Khoa học - Công nghệ",
    "khoa hoc - cong nghe": "Khoa học - Công nghệ",
    "bat dong san": "Bất động sản",
    "suc khoe": "Sức khỏe",
    "the thao": "Thể thao",
    "giai tri": "Giải trí",
    "phap luat": "Pháp luật",
    "giao duc": "Giáo dục",
    "doi song": "Đời sống",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def normalize_category(value):
    """Normalize category text and map it to a canonical label."""
    text = unicodedata.normalize("NFKC", str(value))
    text = text.casefold().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s*-\s*", " - ", text)

    # Remove Vietnamese diacritics for robust source matching.
    decomposed = unicodedata.normalize("NFD", text)
    ascii_like = "".join(
        char for char in decomposed
        if unicodedata.category(char) != "Mn"
    )
    ascii_like = ascii_like.replace("đ", "d")
    ascii_like = re.sub(r"\s+", " ", ascii_like).strip()

    return SOURCE_CATEGORY_MAP.get(ascii_like)


def calculate_hash(text):
    normalized = re.sub(
        r"\s+", " ", str(text)
    ).strip().casefold()

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def add_check(checks, name, status, details):
    checks.append({
        "check": name,
        "status": status,
        "details": details,
    })


def inspect_dataset(path):
    checks = []
    errors = []
    warnings = []

    logging.info("Reading Candidate Parquet: %s", path.name)
    df = pd.read_parquet(path)

    # 1. Dataset not empty
    if len(df) == 0:
        add_check(checks, "non_empty_dataset", "FAIL",
                  "Candidate dataset contains zero records.")
        errors.append("Candidate dataset is empty.")
    else:
        add_check(checks, "non_empty_dataset", "PASS",
                  f"{len(df)} records found.")

    # 2. Schema
    missing_columns = [
        col for col in REQUIRED_COLUMNS if col not in df.columns
    ]
    extra_columns = [
        col for col in df.columns if col not in REQUIRED_COLUMNS
    ]

    if missing_columns:
        add_check(checks, "schema", "FAIL",
                  f"Missing columns: {missing_columns}")
        errors.append(f"Missing required columns: {missing_columns}")
    else:
        add_check(checks, "schema", "PASS",
                  f"All {len(REQUIRED_COLUMNS)} required columns exist.")

    if extra_columns:
        warnings.append(f"Unexpected extra columns: {extra_columns}")

    if missing_columns:
        return df, checks, errors, warnings, {}

    # 3. Null values
    null_counts = df[REQUIRED_COLUMNS].isnull().sum().to_dict()
    total_nulls = int(sum(null_counts.values()))

    if total_nulls:
        add_check(checks, "null_values", "FAIL",
                  f"Null values detected: {null_counts}")
        errors.append(
            f"Found {total_nulls} null values in required columns."
        )
    else:
        add_check(checks, "null_values", "PASS",
                  "No null values in required columns.")

    # 4. Blank strings
    blank_counts = {}
    for column in REQUIRED_COLUMNS:
        blank_counts[column] = int(
            df[column].fillna("").astype(str).str.strip().eq("").sum()
        )

    blank_total = sum(blank_counts.values())

    if blank_total:
        add_check(checks, "blank_values", "FAIL",
                  f"Blank values: {blank_counts}")
        errors.append(f"Found {blank_total} blank required fields.")
    else:
        add_check(checks, "blank_values", "PASS",
                  "No blank required fields.")

    # 5. Label validity
    invalid_labels = sorted(
        set(df["label"].dropna()) - set(VALID_LABELS)
    )

    if invalid_labels:
        add_check(checks, "label_validity", "FAIL",
                  f"Invalid labels: {invalid_labels}")
        errors.append(f"Invalid labels detected: {invalid_labels}")
    else:
        add_check(checks, "label_validity", "PASS",
                  "All labels belong to the 11 target classes.")

    # 6. Source validity
    invalid_sources = int(
        (
            df["source"].fillna("").astype(str).str.strip()
            != "VnExpress"
        ).sum()
    )

    if invalid_sources:
        add_check(checks, "source_validity", "FAIL",
                  f"{invalid_sources} records have unexpected source.")
        errors.append("Unexpected source values found.")
    else:
        add_check(checks, "source_validity", "PASS",
                  "All records originate from VnExpress.")

    # 7. Text length
    text_lengths = (
        df["text"].fillna("").astype(str).str.len()
    )
    short_text_count = int((text_lengths < MIN_TEXT_LENGTH).sum())

    if short_text_count:
        add_check(checks, "minimum_text_length", "FAIL",
                  f"{short_text_count} records shorter than "
                  f"{MIN_TEXT_LENGTH} characters.")
        errors.append(
            f"{short_text_count} records have insufficient text length."
        )
    else:
        add_check(checks, "minimum_text_length", "PASS",
                  f"All records have at least {MIN_TEXT_LENGTH} characters.")

    # 8. Duplicate IDs, URLs and hashes
    duplicate_checks = {
        "candidate_id": int(df["candidate_id"].duplicated().sum()),
        "url": int(df["url"].duplicated().sum()),
        "text_hash": int(df["text_hash"].duplicated().sum()),
    }
    duplicate_total = sum(duplicate_checks.values())

    if duplicate_total:
        add_check(checks, "duplicate_detection", "FAIL",
                  f"Duplicate counts: {duplicate_checks}")
        errors.append("Duplicate records detected.")
    else:
        add_check(checks, "duplicate_detection", "PASS",
                  "No duplicate candidate IDs, URLs or text hashes.")

    # 9. Recalculate text hashes
    hash_mismatches = sum(
        calculate_hash(row["text"]) != row["text_hash"]
        for _, row in df.iterrows()
    )

    if hash_mismatches:
        add_check(checks, "text_hash_integrity", "FAIL",
                  f"{hash_mismatches} text hashes do not match article content.")
        errors.append("Text hash integrity check failed.")
    else:
        add_check(checks, "text_hash_integrity", "PASS",
                  "All text hashes match article content.")

    # 10. URL validity
    invalid_urls = 0

    for url in df["url"].fillna("").astype(str):
        try:
            parsed = urlsplit(url)
            if (
                parsed.scheme != "https"
                or parsed.hostname not in {
                    "vnexpress.net", "www.vnexpress.net"
                }
            ):
                invalid_urls += 1
        except ValueError:
            invalid_urls += 1

    if invalid_urls:
        add_check(checks, "url_validity", "FAIL",
                  f"{invalid_urls} invalid VnExpress URLs.")
        errors.append("Invalid article URLs detected.")
    else:
        add_check(checks, "url_validity", "PASS",
                  "All URLs use HTTPS and the VnExpress domain.")

    # 11. Label distribution
    label_counts = (
        df["label"].value_counts()
        .reindex(VALID_LABELS, fill_value=0)
        .to_dict()
    )

    missing_labels = [
        label for label, count in label_counts.items() if count == 0
    ]
    low_sample_labels = [
        label for label, count in label_counts.items()
        if 0 < count < MIN_LABEL_SAMPLES_WARNING
    ]

    if missing_labels:
        warnings.append(f"Missing classes: {missing_labels}")

    if low_sample_labels:
        warnings.append(
            f"Classes with fewer than {MIN_LABEL_SAMPLES_WARNING} "
            f"samples: {low_sample_labels}"
        )

    add_check(
        checks,
        "label_distribution",
        "WARNING" if missing_labels or low_sample_labels else "PASS",
        {
            "distribution": label_counts,
            "missing_classes": missing_labels,
            "low_sample_classes": low_sample_labels,
        },
    )

    # 12. Label-source consistency (canonical comparison)
    normalized_source = df["source_category"].apply(
        normalize_category
    )

    mismatch_mask = (
        normalized_source.isna()
        | (df["label"] != normalized_source)
    )

    mismatch_count = int(mismatch_mask.sum())

    unknown_categories = sorted(
        df.loc[normalized_source.isna(), "source_category"]
        .dropna().astype(str).unique().tolist()
    )

    if mismatch_count:
        warnings.append(
            f"{mismatch_count} records have unknown or inconsistent "
            "source categories."
        )

    add_check(
        checks,
        "source_label_consistency",
        "WARNING" if mismatch_count else "PASS",
        {
            "mismatch_count": mismatch_count,
            "unknown_source_categories": unknown_categories,
        },
    )

    metrics = {
        "record_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "null_counts": null_counts,
        "blank_counts": blank_counts,
        "text_length": {
            "minimum": int(text_lengths.min()) if len(text_lengths) else 0,
            "maximum": int(text_lengths.max()) if len(text_lengths) else 0,
            "mean": float(text_lengths.mean()) if len(text_lengths) else 0,
        },
        "duplicate_counts": duplicate_checks,
        "hash_mismatches": int(hash_mismatches),
        "label_distribution": label_counts,
        "missing_labels": missing_labels,
        "low_sample_labels": low_sample_labels,
        "source_label_mismatch_count": mismatch_count,
        "unknown_source_categories": unknown_categories,
    }

    return df, checks, errors, warnings, metrics


def main():
    parser = argparse.ArgumentParser(
        description="Quality Gate for VnExpress Candidate Dataset"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Candidate Parquet file to inspect.",
    )
    args = parser.parse_args()

    if args.input:
        candidate_path = Path(args.input)
        if not candidate_path.is_absolute():
            candidate_path = PROJECT_ROOT / candidate_path
    else:
        candidates = sorted(
            CANDIDATE_DIR.glob("vnexpress_candidate_*.parquet"),
            key=lambda path: path.stat().st_mtime,
        )
        if not candidates:
            raise FileNotFoundError(
                f"No Candidate Parquet found in {CANDIDATE_DIR}"
            )
        candidate_path = candidates[-1]

    if not candidate_path.is_file():
        raise FileNotFoundError(candidate_path)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    df, checks, errors, warnings, metrics = inspect_dataset(
        candidate_path
    )

    failed_checks = sum(
        check["status"] == "FAIL" for check in checks
    )
    warning_checks = sum(
        check["status"] == "WARNING" for check in checks
    )

    if failed_checks:
        overall_status = "FAIL"
    elif warning_checks or warnings:
        overall_status = "WARNING"
    else:
        overall_status = "PASS"

    report = {
        "created_at": datetime.now().astimezone().isoformat(),
        "candidate_file": str(candidate_path),
        "candidate_sha256": hashlib.sha256(
            candidate_path.read_bytes()
        ).hexdigest(),
        "overall_status": overall_status,
        "checks": checks,
        "metrics": metrics,
        "errors": errors,
        "warnings": warnings,
        "promotion_eligible": False,
        "notes": [
            "Quality Gate does not modify the Candidate Dataset.",
            "WARNING indicates a reviewable data-quality limitation.",
            "PASS does not automatically authorize model training.",
            "Champion and original DVC dataset remain unchanged.",
        ],
    }

    report_path = (
        REPORT_DIR / f"vnexpress_quality_report_{timestamp}.json"
    )
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print(" VNEXPRESS CANDIDATE QUALITY GATE")
    print("=" * 70)
    print(f"Candidate: {candidate_path}")
    print(f"Records:   {len(df)}")
    print("\nCHECK RESULTS")

    for check in checks:
        print(
            f"[{check['status']:7s}] "
            f"{check['check']}: {check['details']}"
        )

    print("\nERRORS")
    print("\n".join(f"- {error}" for error in errors) if errors else "None")

    print("\nWARNINGS")
    print("\n".join(f"- {warning}" for warning in warnings)
          if warnings else "None")

    print("\n" + "-" * 70)
    print(f"OVERALL STATUS: {overall_status}")
    print("Promotion eligible: False")
    print(f"Report: {report_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()

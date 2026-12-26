
import argparse
import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse


PROJECT_ROOT = Path(__file__).resolve().parents[3]

RAW_DIR = (
    PROJECT_ROOT
    / "data"
    / "external"
    / "vnexpress"
    / "raw"
)

PROCESSED_DIR = (
    PROJECT_ROOT
    / "data"
    / "external"
    / "vnexpress"
    / "processed"
)

REJECTED_DIR = (
    PROJECT_ROOT
    / "data"
    / "external"
    / "vnexpress"
    / "rejected"
)

METADATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "external"
    / "vnexpress"
    / "metadata"
)

VALID_LABELS = {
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
}

MIN_TEXT_LENGTH = 200

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def normalize_text(value):
    if not isinstance(value, str):
        return ""

    return re.sub(r"\s+", " ", value).strip()


def calculate_hash(text):
    normalized = normalize_text(text).casefold()

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def load_jsonl(file_path):
    records = []

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)

                if not isinstance(record, dict):
                    raise ValueError("JSON record must be an object")

                records.append(record)

            except (json.JSONDecodeError, ValueError) as exc:
                records.append({
                    "_invalid_json": True,
                    "_line_number": line_number,
                    "_error": str(exc),
                })

    return records


def validate_record(record):
    errors = []
    warnings = []

    if record.get("_invalid_json"):
        return {
            "valid": False,
            "errors": [
                "Invalid JSON at line "
                + str(record.get("_line_number"))
                + ": "
                + str(record.get("_error"))
            ],
            "warnings": [],
        }

    title = normalize_text(record.get("title"))
    text = normalize_text(record.get("text"))
    url = normalize_text(record.get("url"))
    source = normalize_text(record.get("source"))
    category = normalize_text(record.get("source_category"))
    label = normalize_text(record.get("mapped_label"))

    # Required fields.
    if not title:
        errors.append("Missing title")

    if not text:
        errors.append("Missing article text")
    elif len(text) < MIN_TEXT_LENGTH:
        errors.append(
            f"Article text too short: {len(text)} characters"
        )

    if not url:
        errors.append("Missing URL")
    else:
        hostname = urlparse(url).hostname

        if hostname not in {
            "vnexpress.net",
            "www.vnexpress.net",
        }:
            errors.append("Invalid VnExpress URL")

    if source != "VnExpress":
        errors.append("Unexpected source")

    # Label checks.
    if not category:
        warnings.append("Missing source category")

    if not label:
        warnings.append("Missing mapped label")

    elif label not in VALID_LABELS:
        warnings.append(
            f"Unknown mapped label: {label}"
        )

    if label and label in VALID_LABELS and not category:
        warnings.append(
            "Label exists but source category is missing"
        )

    # Content checks.
    if title and text:
        if title.casefold() in text.casefold():
            pass
        else:
            warnings.append(
                "Title does not appear in article text"
            )

    if text:
        if len(text.split()) < 30:
            warnings.append("Very few words in article")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
    }


def write_jsonl(file_path, records):
    file_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with file_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )


def main():
    parser = argparse.ArgumentParser(
        description="Validate collected VnExpress articles"
    )

    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Input JSONL file. Defaults to the latest raw file.",
    )

    args = parser.parse_args()

    if args.input:
        input_file = Path(args.input)

        if not input_file.is_absolute():
            input_file = PROJECT_ROOT / input_file

    else:
        raw_files = list(RAW_DIR.glob("vnexpress_*.jsonl"))

        if not raw_files:
            raise FileNotFoundError(
                f"No raw JSONL files found in {RAW_DIR}"
            )

        input_file = max(
            raw_files,
            key=lambda path: path.stat().st_mtime,
        )

    if not input_file.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_file}"
        )

    logging.info("Input: %s", input_file)

    records = load_jsonl(input_file)

    if not records:
        raise RuntimeError("Input file contains no records")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    validated = []
    needs_review = []
    rejected = []

    seen_hashes = set()
    seen_urls = set()

    for index, record in enumerate(records, start=1):
        result = validate_record(record)

        if not result["valid"]:
            record["validation_status"] = "REJECTED"
            record["validation_errors"] = result["errors"]
            record["validation_warnings"] = result["warnings"]

            rejected.append(record)

            logging.warning(
                "[%d/%d] REJECTED | %s",
                index,
                len(records),
                result["errors"],
            )
            continue

        text_hash = calculate_hash(record["text"])
        url = normalize_text(record.get("url"))

        # Duplicate detection within the input batch.
        if text_hash in seen_hashes:
            record["validation_status"] = "REJECTED"
            record["validation_errors"] = [
                "Duplicate article text within input batch"
            ]
            record["validation_warnings"] = result["warnings"]

            rejected.append(record)
            continue

        if url in seen_urls:
            record["validation_status"] = "REJECTED"
            record["validation_errors"] = [
                "Duplicate article URL within input batch"
            ]
            record["validation_warnings"] = result["warnings"]

            rejected.append(record)
            continue

        seen_hashes.add(text_hash)
        seen_urls.add(url)

        record["text_hash"] = text_hash
        record["validation_errors"] = []
        record["validation_warnings"] = result["warnings"]

        # Technical validation is not human label approval.
        record["label_review_status"] = "NOT_REQUIRED"

        if (
            record.get("status") != "MAPPED"
            or record.get("mapped_label") not in VALID_LABELS
            or not record.get("source_category")
        ):
            record["validation_status"] = "NEEDS_REVIEW"
            needs_review.append(record)

        else:
            record["validation_status"] = "VALIDATED"
            validated.append(record)

    processed_file = (
        PROCESSED_DIR
        / f"vnexpress_validated_{timestamp}.jsonl"
    )

    review_file = (
        PROCESSED_DIR
        / f"vnexpress_needs_review_{timestamp}.jsonl"
    )

    rejected_file = (
        REJECTED_DIR
        / f"vnexpress_validation_rejected_{timestamp}.jsonl"
    )

    write_jsonl(processed_file, validated)
    write_jsonl(review_file, needs_review)
    write_jsonl(rejected_file, rejected)

    summary = {
        "source": "VnExpress",
        "input_file": str(input_file),
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "total_records": len(records),
        "validated": len(validated),
        "needs_review": len(needs_review),
        "rejected": len(rejected),
        "label_review_required": len(validated),
        "outputs": {
            "validated": str(processed_file),
            "needs_review": str(review_file),
            "rejected": str(rejected_file),
        },
    }

    report_file = (
        METADATA_DIR
        / f"vnexpress_validation_report_{timestamp}.json"
    )

    report_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_file.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    logging.info("========== VALIDATION SUMMARY ==========")
    logging.info("Total records: %d", len(records))
    logging.info("Validated: %d", len(validated))
    logging.info("Needs review: %d", len(needs_review))
    logging.info("Rejected: %d", len(rejected))
    logging.info(
        "Human label review required: %d",
        len(validated),
    )
    logging.info("Validated output: %s", processed_file)
    logging.info("Review output: %s", review_file)
    logging.info("Rejected output: %s", rejected_file)
    logging.info("Report: %s", report_file)


if __name__ == "__main__":
    main()

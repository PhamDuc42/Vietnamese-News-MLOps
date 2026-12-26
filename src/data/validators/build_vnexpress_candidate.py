
import argparse
import hashlib
import json
import logging
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "external"
    / "vnexpress"
    / "processed"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "candidates"
    / "vnexpress"
)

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

MIN_TEXT_LENGTH = 200

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def normalize_text(text):
    """Normalize text for duplicate detection."""
    return re.sub(r"\s+", " ", str(text)).strip().casefold()


def calculate_text_hash(text):
    normalized = normalize_text(text)
    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def normalize_url(url):
    """Normalize URL to reduce duplicate articles."""
    if not url:
        return ""

    url = str(url).strip()

    try:
        parts = urlsplit(url)

        return urlunsplit((
            parts.scheme.lower(),
            parts.netloc.lower(),
            parts.path.rstrip("/"),
            parts.query,
            "",
        ))

    except ValueError:
        return url.rstrip("/")


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_jsonl(path):
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)

                if not isinstance(record, dict):
                    raise ValueError("Record must be a JSON object")

                records.append(record)

            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}: {exc}"
                ) from exc

    return records


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


def resolve_input_files(input_paths=None):
    if input_paths:
        files = []

        for item in input_paths:
            path = Path(item)

            if not path.is_absolute():
                path = PROJECT_ROOT / path

            if not path.is_file():
                raise FileNotFoundError(path)

            files.append(path)

        return sorted(set(files))

    files = sorted(INPUT_DIR.glob("vnexpress_validated_*.jsonl"))

    if not files:
        raise FileNotFoundError(
            f"No validated JSONL files found in {INPUT_DIR}"
        )

    return files


def build_candidate(input_files):
    candidates = []

    seen_hashes = set()
    seen_urls = set()

    stats = Counter()
    label_counts = Counter()

    source_file_stats = []

    for input_file in input_files:
        logging.info("Reading: %s", input_file.name)

        records = load_jsonl(input_file)

        source_file_stats.append({
            "file": str(input_file.relative_to(PROJECT_ROOT)),
            "sha256": sha256_file(input_file),
            "records": len(records),
        })

        for record in records:
            stats["total_input_records"] += 1

            # Only technically validated records are eligible.
            if record.get("validation_status") != "VALIDATED":
                stats["skipped_not_validated"] += 1
                continue

            label = record.get("mapped_label")

            if label not in VALID_LABELS:
                stats["skipped_invalid_label"] += 1
                continue

            title = str(record.get("title") or "").strip()
            text = str(record.get("text") or "").strip()
            url = str(record.get("url") or "").strip()

            if not title or not text or not url:
                stats["skipped_missing_fields"] += 1
                continue

            if len(text) < MIN_TEXT_LENGTH:
                stats["skipped_short_text"] += 1
                continue

            text_hash = calculate_text_hash(text)
            normalized_url = normalize_url(url)

            # Remove duplicates across all collected batches.
            if (
                text_hash in seen_hashes
                or normalized_url in seen_urls
            ):
                stats["skipped_duplicates"] += 1
                continue

            seen_hashes.add(text_hash)
            seen_urls.add(normalized_url)

            candidate = dict(record)

            # Keep original mapping and provide a standard label field.
            candidate["label"] = label
            candidate["text_hash"] = text_hash
            candidate["candidate_id"] = text_hash
            candidate["candidate_source_file"] = input_file.name

            candidates.append(candidate)

            label_counts[label] += 1
            stats["included"] += 1

    return candidates, stats, label_counts, source_file_stats


def write_parquet(path, candidates):
    """Write a compact training-oriented Parquet dataset."""
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError(
            "pandas is required to write Parquet. "
            "Install it with: pip install pandas"
        ) from exc

    columns = [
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

    rows = [
        {column: record.get(column) for column in columns}
        for record in candidates
    ]

    dataframe = pd.DataFrame(rows, columns=columns)

    try:
        dataframe.to_parquet(path, index=False)
    except ImportError as exc:
        raise RuntimeError(
            "A Parquet engine is required. "
            "Install pyarrow with: pip install pyarrow"
        ) from exc

    return dataframe


def main():
    parser = argparse.ArgumentParser(
        description="Build an isolated VnExpress Candidate Dataset"
    )

    parser.add_argument(
        "--input",
        nargs="+",
        default=None,
        help="Optional validated JSONL files. Default: all validated files.",
    )

    args = parser.parse_args()

    input_files = resolve_input_files(args.input)

    logging.info("Input files: %d", len(input_files))

    candidates, stats, label_counts, source_file_stats = (
        build_candidate(input_files)
    )

    if not candidates:
        raise RuntimeError(
            "No eligible candidate records found. "
            "Check validation status and mapped labels."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    jsonl_path = OUTPUT_DIR / f"vnexpress_candidate_{timestamp}.jsonl"
    parquet_path = OUTPUT_DIR / f"vnexpress_candidate_{timestamp}.parquet"
    report_path = OUTPUT_DIR / f"vnexpress_candidate_report_{timestamp}.json"

    # Write JSONL first so the candidate records remain available
    # even if the Parquet dependency is missing.
    write_jsonl(jsonl_path, candidates)

    parquet_created = False

    try:
        dataframe = write_parquet(parquet_path, candidates)
        parquet_created = True
        parquet_rows = len(dataframe)

    except RuntimeError as exc:
        logging.warning("%s", exc)
        parquet_rows = 0

    report = {
        "created_at": datetime.now().astimezone().isoformat(),
        "source": "VnExpress",
        "input_files": source_file_stats,
        "input_file_count": len(input_files),
        "minimum_text_length": MIN_TEXT_LENGTH,
        "valid_labels": VALID_LABELS,
        "statistics": dict(stats),
        "candidate_count": len(candidates),
        "label_distribution": {
            label: label_counts.get(label, 0)
            for label in VALID_LABELS
        },
        "outputs": {
            "jsonl": str(jsonl_path.relative_to(PROJECT_ROOT)),
            "parquet": (
                str(parquet_path.relative_to(PROJECT_ROOT))
                if parquet_created else None
            ),
            "parquet_created": parquet_created,
            "parquet_rows": parquet_rows,
        },
        "notes": [
            "Only records with validation_status=VALIDATED are eligible.",
            "mapped_label from VnExpress mapping is used directly.",
            "No human label review is required.",
            "Original raw and validated files are not modified.",
            "This candidate dataset is isolated from the production dataset.",
            "No DVC pipeline or model training was executed.",
        ],
    }

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    print("\n" + "=" * 65)
    print(" VNEXPRESS CANDIDATE DATASET SUMMARY")
    print("=" * 65)
    print(f"Input files:             {len(input_files)}")
    print(f"Input records:           {stats['total_input_records']}")
    print(f"Included:                {stats['included']}")
    print(f"Skipped not validated:   {stats['skipped_not_validated']}")
    print(f"Skipped invalid label:   {stats['skipped_invalid_label']}")
    print(f"Skipped missing fields:  {stats['skipped_missing_fields']}")
    print(f"Skipped short text:      {stats['skipped_short_text']}")
    print(f"Skipped duplicates:      {stats['skipped_duplicates']}")
    print("-" * 65)
    print("LABEL DISTRIBUTION")

    for label in VALID_LABELS:
        print(f"{label:25s}: {label_counts.get(label, 0)}")

    print("-" * 65)
    print(f"JSONL:   {jsonl_path}")

    if parquet_created:
        print(f"Parquet: {parquet_path}")
    else:
        print("Parquet: NOT CREATED (dependency unavailable)")

    print(f"Report:  {report_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()

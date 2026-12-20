
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import sqlite3

import pyarrow.parquet as pq

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data" / "full_scale"
REPORT_DIR = ROOT_DIR / "reports" / "full_scale"

SPLITS = ["train", "validation", "test"]
VALID_LABELS = set(range(11))
BATCH_SIZE = 10_000


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    db_path = DATA_DIR / "duplicate_check.sqlite"
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE seen (
            digest BLOB PRIMARY KEY,
            first_split TEXT NOT NULL
        )
    """)

    summary = []
    duplicate_summary = defaultdict(int)

    print("=" * 70)
    print("FULL-SCALE DATA QUALITY CHECK")
    print("=" * 70)

    try:
        for split_name in SPLITS:
            file_path = DATA_DIR / f"{split_name}.parquet"
            parquet_file = pq.ParquetFile(file_path)

            total = 0
            missing_text = 0
            invalid_labels = 0
            duplicate_internal = 0
            duplicate_previous = 0
            min_length = None
            total_length = 0

            print(f"\nChecking {split_name.upper()}...")

            for batch in parquet_file.iter_batches(
                batch_size=BATCH_SIZE,
                columns=["text", "label"]
            ):
                texts = batch.column("text").to_pylist()
                labels = batch.column("label").to_pylist()

                for text_value, label in zip(texts, labels):
                    total += 1

                    if text_value is None or not text_value.strip():
                        missing_text += 1
                        continue

                    if label not in VALID_LABELS:
                        invalid_labels += 1

                    text_length = len(text_value)
                    total_length += text_length

                    if min_length is None or text_length < min_length:
                        min_length = text_length

                    digest = hashlib.sha256(
                        text_value.strip().encode("utf-8")
                    ).digest()

                    cursor = conn.execute(
                        "INSERT OR IGNORE INTO seen VALUES (?, ?)",
                        (digest, split_name)
                    )

                    if cursor.rowcount == 0:
                        first_split = conn.execute(
                            "SELECT first_split FROM seen WHERE digest = ?",
                            (digest,)
                        ).fetchone()[0]

                        if first_split == split_name:
                            duplicate_internal += 1
                        else:
                            duplicate_previous += 1

                conn.commit()

            mean_length = (
                total_length / (total - missing_text)
                if total > missing_text else 0
            )

            result = {
                "split": split_name,
                "samples": total,
                "missing_text": missing_text,
                "invalid_labels": invalid_labels,
                "duplicate_internal": duplicate_internal,
                "duplicate_with_previous_splits": duplicate_previous,
                "min_text_length": min_length,
                "mean_text_length": round(mean_length, 2)
            }

            summary.append(result)
            duplicate_summary[split_name] = (
                duplicate_internal + duplicate_previous
            )

            print(f"Samples: {total:,}")
            print(f"Missing text: {missing_text:,}")
            print(f"Invalid labels: {invalid_labels:,}")
            print(f"Internal duplicates: {duplicate_internal:,}")
            print(f"Duplicates with previous splits: {duplicate_previous:,}")

        report_path = REPORT_DIR / "full_dataset_quality_report.json"

        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=4)

        print("\n" + "=" * 70)
        print("FULL-SCALE CHECK COMPLETED")
        print("=" * 70)
        print(f"Report saved: {report_path}")

    finally:
        conn.close()
        if db_path.exists():
            db_path.unlink()


if __name__ == "__main__":
    main()

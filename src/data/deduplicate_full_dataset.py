
from pathlib import Path
import hashlib
import json
import sqlite3
import gc

import pyarrow as pa
import pyarrow.parquet as pq


ROOT_DIR = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT_DIR / "data" / "full_scale"
OUTPUT_DIR = ROOT_DIR / "data" / "full_scale_clean"
REPORT_DIR = ROOT_DIR / "reports" / "full_scale"

SPLITS = ["train", "validation", "test"]
BATCH_SIZE = 5000


def get_hash(text):
    if text is None:
        return None

    return hashlib.sha256(
        text.encode("utf-8")
    ).digest()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    db_path = OUTPUT_DIR / "dedup_temp.sqlite"

    if db_path.exists():
        db_path.unlink()

    connection = sqlite3.connect(db_path)

    connection.execute("""
        CREATE TABLE seen_texts (
            text_hash BLOB PRIMARY KEY,
            first_split TEXT NOT NULL
        )
    """)

    report = []

    print("=" * 70)
    print("FULL-SCALE DATA DEDUPLICATION")
    print("=" * 70)

    try:
        for split_name in SPLITS:
            input_path = INPUT_DIR / f"{split_name}.parquet"
            output_path = OUTPUT_DIR / f"{split_name}.parquet"
            temp_path = OUTPUT_DIR / f"{split_name}.tmp.parquet"

            print(f"\nProcessing {split_name.upper()}...")

            parquet_file = pq.ParquetFile(input_path)
            writer = None

            original_count = 0
            kept_count = 0
            duplicate_internal = 0
            duplicate_previous = 0

            try:
                for batch in parquet_file.iter_batches(
                    batch_size=BATCH_SIZE
                ):
                    original_count += batch.num_rows

                    texts = batch.column(
                        batch.schema.get_field_index("text")
                    ).to_pylist()

                    keep_mask = []

                    for text in texts:
                        digest = get_hash(text)

                        if digest is None:
                            keep_mask.append(False)
                            continue

                        cursor = connection.execute(
                            """
                            INSERT OR IGNORE INTO seen_texts
                            (text_hash, first_split)
                            VALUES (?, ?)
                            """,
                            (digest, split_name)
                        )

                        if cursor.rowcount == 1:
                            keep_mask.append(True)
                        else:
                            keep_mask.append(False)

                            first_split = connection.execute(
                                """
                                SELECT first_split
                                FROM seen_texts
                                WHERE text_hash = ?
                                """,
                                (digest,)
                            ).fetchone()[0]

                            if first_split == split_name:
                                duplicate_internal += 1
                            else:
                                duplicate_previous += 1

                    filtered_batch = batch.filter(
                        pa.array(keep_mask)
                    )

                    if filtered_batch.num_rows > 0:
                        if writer is None:
                            writer = pq.ParquetWriter(
                                temp_path,
                                filtered_batch.schema,
                                compression="snappy"
                            )

                        writer.write_batch(filtered_batch)
                        kept_count += filtered_batch.num_rows

                    connection.commit()

                    del batch, texts, keep_mask, filtered_batch
                    gc.collect()

                if writer is not None:
                    writer.close()
                    writer = None
                else:
                    raise RuntimeError(
                        f"No valid records found in {split_name}"
                    )

                temp_path.replace(output_path)

            finally:
                if writer is not None:
                    writer.close()

                if temp_path.exists():
                    temp_path.unlink()

            removed_count = original_count - kept_count

            print(f"Original samples: {original_count:,}")
            print(f"Kept samples: {kept_count:,}")
            print(f"Removed duplicates: {removed_count:,}")
            print(f"  Internal: {duplicate_internal:,}")
            print(f"  Previous splits: {duplicate_previous:,}")

            report.append({
                "split": split_name,
                "original_samples": original_count,
                "kept_samples": kept_count,
                "removed_duplicates": removed_count,
                "internal_duplicates": duplicate_internal,
                "duplicates_with_previous_splits": duplicate_previous
            })

        total_original = sum(
            item["original_samples"] for item in report
        )
        total_kept = sum(
            item["kept_samples"] for item in report
        )

        report_data = {
            "method": "SHA-256 + SQLite",
            "batch_size": BATCH_SIZE,
            "priority": SPLITS,
            "total_original": total_original,
            "total_kept": total_kept,
            "total_removed": total_original - total_kept,
            "splits": report
        }

        report_path = REPORT_DIR / "deduplication_report.json"

        with open(report_path, "w", encoding="utf-8") as file:
            json.dump(
                report_data,
                file,
                ensure_ascii=False,
                indent=4
            )

        print("\n" + "=" * 70)
        print("DEDUPLICATION COMPLETED")
        print("=" * 70)
        print(f"Original total: {total_original:,}")
        print(f"Clean total: {total_kept:,}")
        print(f"Removed total: {total_original - total_kept:,}")
        print(f"Output: {OUTPUT_DIR}")
        print(f"Report: {report_path}")

    finally:
        connection.close()

        if db_path.exists():
            db_path.unlink()


if __name__ == "__main__":
    main()

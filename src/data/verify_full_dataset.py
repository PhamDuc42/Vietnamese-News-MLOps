
from pathlib import Path
import hashlib
import sqlite3
import json

import pyarrow.parquet as pq


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data" / "full_scale_clean"
REPORT_DIR = ROOT_DIR / "reports" / "full_scale"

SPLITS = ["train", "validation", "test"]
VALID_LABELS = set(range(11))
BATCH_SIZE = 5000


def text_hash(value):
    if value is None:
        return None
    return hashlib.sha256(value.encode("utf-8")).digest()


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    db_path = DATA_DIR / "verify_temp.sqlite"

    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)

    conn.execute("""
        CREATE TABLE seen (
            digest BLOB PRIMARY KEY,
            split TEXT NOT NULL
        )
    """)

    results = []
    all_passed = True

    try:
        print("=" * 70)
        print("VERIFYING CLEAN FULL-SCALE DATASET")
        print("=" * 70)

        for split in SPLITS:
            path = DATA_DIR / f"{split}.parquet"
            parquet = pq.ParquetFile(path)

            total = 0
            missing = 0
            invalid = 0
            internal_duplicates = 0
            cross_duplicates = 0

            print(f"\nChecking {split.upper()}...")

            for batch in parquet.iter_batches(
                batch_size=BATCH_SIZE,
                columns=["text", "label"]
            ):
                texts = batch.column(
                    batch.schema.get_field_index("text")
                ).to_pylist()

                labels = batch.column(
                    batch.schema.get_field_index("label")
                ).to_pylist()

                total += len(texts)

                for content, label in zip(texts, labels):
                    if content is None or not content.strip():
                        missing += 1
                        continue

                    if label not in VALID_LABELS:
                        invalid += 1

                    digest = text_hash(content)

                    cursor = conn.execute(
                        "INSERT OR IGNORE INTO seen VALUES (?, ?)",
                        (digest, split)
                    )

                    if cursor.rowcount == 0:
                        first_split = conn.execute(
                            "SELECT split FROM seen WHERE digest = ?",
                            (digest,)
                        ).fetchone()[0]

                        if first_split == split:
                            internal_duplicates += 1
                        else:
                            cross_duplicates += 1

                conn.commit()

            passed = (
                missing == 0
                and invalid == 0
                and internal_duplicates == 0
                and cross_duplicates == 0
            )

            all_passed = all_passed and passed

            print(f"Samples: {total:,}")
            print(f"Missing text: {missing:,}")
            print(f"Invalid labels: {invalid:,}")
            print(f"Internal duplicates: {internal_duplicates:,}")
            print(f"Duplicates with previous splits: {cross_duplicates:,}")
            print(f"Status: {'PASS' if passed else 'FAIL'}")

            results.append({
                "split": split,
                "samples": total,
                "missing_text": missing,
                "invalid_labels": invalid,
                "internal_duplicates": internal_duplicates,
                "cross_duplicates": cross_duplicates,
                "status": "PASS" if passed else "FAIL"
            })

        report = {
            "total_samples": sum(x["samples"] for x in results),
            "all_checks_passed": all_passed,
            "splits": results
        }

        report_path = REPORT_DIR / "final_data_quality_report.json"

        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=4)

        print("\n" + "=" * 70)
        print("FINAL DATA QUALITY VERIFICATION")
        print("=" * 70)
        print(f"Total samples: {report['total_samples']:,}")
        print(f"Overall status: {'PASS' if all_passed else 'FAIL'}")
        print(f"Report: {report_path}")
        if not all_passed:
            raise RuntimeError("Data quality verification failed.")

        marker_path = REPORT_DIR / ".verify.done"
        marker_path.write_text(
            "Data quality verification passed.\n",
            encoding="utf-8"
        )

    finally:
        conn.close()

        if db_path.exists():
            db_path.unlink()


if __name__ == "__main__":
    main()

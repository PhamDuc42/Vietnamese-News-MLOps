
from pathlib import Path
from collections import Counter
import json

from datasets import load_dataset

# ============================================================
# CONFIGURATION
# ============================================================

DATASET_NAME = "NamSyntax/vietnamese-news-classification"

ROOT_DIR = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT_DIR / "data" / "full_scale"
REPORT_DIR = ROOT_DIR / "reports" / "full_scale"

SEED = 42


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("FULL-SCALE DATASET PREPARATION")
    print("=" * 70)

    # --------------------------------------------------------
    # Load original dataset
    # --------------------------------------------------------

    print("\nLoading original dataset...")

    dataset = load_dataset(
        DATASET_NAME,
        split="train"
    )

    print(f"Original samples: {len(dataset):,}")

    # --------------------------------------------------------
    # First split: Train 70%, Temporary 30%
    # --------------------------------------------------------

    print("\nCreating Train / Temporary split...")

    first_split = dataset.train_test_split(
        test_size=0.30,
        seed=SEED,
        stratify_by_column="label"
    )

    train_dataset = first_split["train"]
    temp_dataset = first_split["test"]

    # --------------------------------------------------------
    # Second split: Validation 15%, Test 15%
    # --------------------------------------------------------

    print("\nCreating Validation / Test split...")

    second_split = temp_dataset.train_test_split(
        test_size=0.50,
        seed=SEED,
        stratify_by_column="label"
    )

    validation_dataset = second_split["train"]
    test_dataset = second_split["test"]

    splits = {
        "train": train_dataset,
        "validation": validation_dataset,
        "test": test_dataset
    }

    # --------------------------------------------------------
    # Save datasets
    # --------------------------------------------------------

    print("\nSaving Parquet files...")

    summary = []

    for name, split_dataset in splits.items():

        output_path = OUTPUT_DIR / f"{name}.parquet"

        split_dataset.to_parquet(str(output_path))

        label_counts = Counter(split_dataset["label"])

        print(f"\n{name.upper()}")
        print(f"Samples: {len(split_dataset):,}")
        print(f"Saved: {output_path}")

        summary.append({
            "split": name,
            "samples": len(split_dataset)
        })

    # --------------------------------------------------------
    # Save summary
    # --------------------------------------------------------

    summary_path = REPORT_DIR / "dataset_summary.json"

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": DATASET_NAME,
                "random_seed": SEED,
                "total_samples": len(dataset),
                "splits": summary
            },
            f,
            ensure_ascii=False,
            indent=4
        )

    print("\n" + "=" * 70)
    print("FULL-SCALE DATASET PREPARATION COMPLETED")
    print("=" * 70)

    for item in summary:
        print(f"{item['split']:12s}: {item['samples']:,}")

    print(f"Total: {sum(x['samples'] for x in summary):,}")

    print(f"\nOutput directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

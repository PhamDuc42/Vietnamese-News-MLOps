
from datasets import load_dataset
from pathlib import Path
from sklearn.model_selection import train_test_split
import pandas as pd

DATASET_NAME = "NamSyntax/vietnamese-news-classification"

OUTPUT_DIR = Path("data/processed")
REPORT_DIR = Path("reports")

RANDOM_SEED = 42

# Proportional sampling targets: total = 55,000
SAMPLE_COUNTS = {
    0: 7866,
    1: 5306,
    2: 6597,
    3: 9261,
    4: 1445,
    5: 4199,
    6: 5986,
    7: 5332,
    8: 2427,
    9: 2969,
    10: 3612
}

LABEL_NAMES = {
    0: "Thoi su",
    1: "The gioi",
    2: "Kinh doanh",
    3: "Khoa hoc - Cong nghe",
    4: "Bat dong san",
    5: "Suc khoe",
    6: "The thao",
    7: "Giai tri",
    8: "Phap luat",
    9: "Giao duc",
    10: "Doi song"
}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("PREPARING PROPORTIONAL VIETNAMESE NEWS DATASET")
    print("=" * 65)

    print("\nLoading source dataset...")
    dataset = load_dataset(DATASET_NAME, split="train")

    print(f"Original dataset size: {len(dataset):,}")

    sampled_parts = []

    print("\nSampling each class...")

    for label_id, sample_count in SAMPLE_COUNTS.items():

        print(f"\nProcessing: {LABEL_NAMES[label_id]}")

        class_dataset = dataset.filter(
            lambda example: example["label"] == label_id,
            desc=f"Filtering {LABEL_NAMES[label_id]}"
        )

        available = len(class_dataset)

        if available < sample_count:
            raise ValueError(
                f"Not enough samples for class {label_id}: "
                f"{available} available, {sample_count} required"
            )

        sampled = (
            class_dataset
            .shuffle(seed=RANDOM_SEED)
            .select(range(sample_count))
        )

        class_df = sampled.to_pandas()

        sampled_parts.append(class_df)

        print(
            f"Selected {len(class_df):,} / "
            f"{available:,} samples"
        )

    # Combine all classes
    df = pd.concat(sampled_parts, ignore_index=True)

    # Shuffle the combined dataset
    df = df.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    # Stratified train / validation / test split
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_SEED,
        stratify=df["label"]
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=temp_df["label"]
    )

    # Save datasets
    train_df.to_parquet(
        OUTPUT_DIR / "train.parquet",
        index=False
    )

    val_df.to_parquet(
        OUTPUT_DIR / "validation.parquet",
        index=False
    )

    test_df.to_parquet(
        OUTPUT_DIR / "test.parquet",
        index=False
    )

    # Save split summary
    split_summary = pd.DataFrame([
        {"split": "train", "samples": len(train_df)},
        {"split": "validation", "samples": len(val_df)},
        {"split": "test", "samples": len(test_df)}
    ])

    split_summary.to_csv(
        REPORT_DIR / "dataset_summary.csv",
        index=False
    )

    # Save class distribution
    distribution = (
        df["label"]
        .value_counts()
        .sort_index()
        .rename_axis("label")
        .reset_index(name="samples")
    )

    distribution["category"] = distribution["label"].map(
        LABEL_NAMES
    )

    distribution.to_csv(
        REPORT_DIR / "sampled_label_distribution.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("DATASET PREPARATION COMPLETED")
    print("=" * 65)

    print("\nSplit summary:")
    print(split_summary.to_string(index=False))

    print("\nClass distribution:")
    print(distribution.to_string(index=False))

    print(f"\nTotal samples: {len(df):,}")
    print(f"Output directory: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()

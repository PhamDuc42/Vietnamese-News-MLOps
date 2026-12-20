
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/processed")
REPORT_DIR = Path("reports")

SPLITS = ["train", "validation", "test"]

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


def validate_split(split_name):
    path = DATA_DIR / f"{split_name}.parquet"
    df = pd.read_parquet(path)

    print(f"\n{'=' * 60}")
    print(f"VALIDATING: {split_name.upper()}")
    print(f"{'=' * 60}")

    print(f"Number of samples: {len(df):,}")

    # Check required columns
    required_columns = ["label", "title", "description", "text"]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    print("Missing columns:", missing_columns)

    # Check missing values
    print("\nMissing values:")
    print(df[required_columns].isna().sum())

    # Check duplicate records
    print("\nDuplicate text:", df["text"].duplicated().sum())

    # Check invalid labels
    valid_labels = set(LABEL_NAMES.keys())
    invalid_labels = set(df["label"].unique()) - valid_labels

    print("Invalid labels:", invalid_labels)

    # Text length statistics
    text_lengths = df["text"].astype(str).str.len()

    print("\nText length statistics:")
    print(text_lengths.describe())

    # Label distribution
    print("\nLabel distribution:")
    print(
        df["label"]
        .value_counts()
        .sort_index()
        .rename(index=LABEL_NAMES)
    )

    return {
        "split": split_name,
        "samples": len(df),
        "missing_text": int(df["text"].isna().sum()),
        "duplicate_text": int(df["text"].duplicated().sum()),
        "invalid_labels": len(invalid_labels),
        "min_text_length": int(text_lengths.min()),
        "mean_text_length": round(text_lengths.mean(), 2)
    }


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    for split in SPLITS:
        results.append(validate_split(split))

    summary = pd.DataFrame(results)

    summary.to_csv(
        REPORT_DIR / "data_validation_report.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("DATA VALIDATION SUMMARY")
    print("=" * 60)

    print(summary.to_string(index=False))

    print("\nSaved: reports/data_validation_report.csv")


if __name__ == "__main__":
    main()

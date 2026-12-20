
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/processed")
BACKUP_DIR = Path("data/processed/backup_before_deduplication")

def main():
    print("=" * 65)
    print("REMOVING DUPLICATE TEXTS")
    print("=" * 65)

    splits = {
        "train": pd.read_parquet(DATA_DIR / "train.parquet"),
        "validation": pd.read_parquet(DATA_DIR / "validation.parquet"),
        "test": pd.read_parquet(DATA_DIR / "test.parquet"),
    }

    # Backup original datasets
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)

    for name, df in splits.items():
        df.to_parquet(BACKUP_DIR / f"{name}.parquet", index=False)

    seen = set()

    for name in ["train", "validation", "test"]:
        df = splits[name].copy()

        # Remove missing text and duplicate text
        df = df.dropna(subset=["text"])
        df = df.drop_duplicates(subset=["text"], keep="first")

        before = len(df)

        # Remove texts already present in earlier splits
        mask = ~df["text"].isin(seen)
        cleaned = df[mask].copy()

        seen.update(cleaned["text"].tolist())

        splits[name] = cleaned

        print(
            f"{name}: {len(df)} -> {len(cleaned)} "
            f"(removed {before - len(cleaned)})"
        )

    # Save cleaned datasets
    for name, df in splits.items():
        df.to_parquet(DATA_DIR / f"{name}.parquet", index=False)

    print("\nFinal dataset sizes:")

    total = 0
    for name, df in splits.items():
        print(f"{name}: {len(df)}")
        total += len(df)

    print(f"Total: {total}")
    print("\nDeduplication completed.")

if __name__ == "__main__":
    main()

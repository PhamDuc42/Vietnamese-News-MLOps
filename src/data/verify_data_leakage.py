
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/processed")

def main():
    splits = {
        name: pd.read_parquet(DATA_DIR / f"{name}.parquet")
        for name in ["train", "validation", "test"]
    }

    print("=" * 65)
    print("FINAL DATA LEAKAGE VERIFICATION")
    print("=" * 65)

    for name, df in splits.items():
        print(f"{name}: {len(df)} samples")
        print(f"{name} internal duplicates: {df['text'].duplicated().sum()}")

    names = list(splits.keys())

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlap = (
                set(splits[a]["text"].dropna())
                & set(splits[b]["text"].dropna())
            )
            print(f"{a} vs {b}: {len(overlap)} duplicates")

    print("\nVerification completed.")

if __name__ == "__main__":
    main()

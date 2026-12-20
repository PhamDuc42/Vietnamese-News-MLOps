
from datasets import load_dataset
from collections import Counter

DATASET_NAME = "NamSyntax/vietnamese-news-classification"

def main():
    print("=" * 70)
    print("FULL-SCALE DATASET INSPECTION")
    print("=" * 70)

    print("\nLoading cached dataset...")

    dataset = load_dataset(
        DATASET_NAME,
        split="train"
    )

    print("\nDataset information:")
    print(f"Total samples: {len(dataset):,}")
    print(f"Columns: {dataset.column_names}")
    print(f"Features: {dataset.features}")

    print("\nLabel distribution:")

    counts = Counter(dataset["label"])
    total = len(dataset)

    for label in sorted(counts):
        percentage = counts[label] / total * 100

        print(
            f"Label {label:2d}: "
            f"{counts[label]:>9,} "
            f"({percentage:6.2f}%)"
        )

    print("\nSample records:")

    for i in range(3):
        sample = dataset[i]

        print(f"\nSample {i + 1}")
        print(f"Label: {sample['label']}")
        print(f"Title: {sample['title']}")
        print(f"Text: {sample['text'][:300]}")

    print("\nDataset inspection completed.")

if __name__ == "__main__":
    main()

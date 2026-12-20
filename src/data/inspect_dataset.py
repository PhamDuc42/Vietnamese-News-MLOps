
from datasets import load_dataset

def main():
    print("=" * 60)
    print("VIETNAMESE NEWS DATASET INSPECTION")
    print("=" * 60)

    dataset = load_dataset(
        "NamSyntax/vietnamese-news-classification",
        split="train"
    )

    print("\nDataset information:")
    print(dataset)

    print("\nColumns:")
    print(dataset.column_names)

    print("\nFirst sample:")
    print(dataset[0])

    print("\nNumber of samples:")
    print(len(dataset))


if __name__ == "__main__":
    main()


from datasets import load_dataset
from collections import Counter
import pandas as pd

DATASET_NAME = "NamSyntax/vietnamese-news-classification"

def main():
    print("=" * 65)
    print("VIETNAMESE NEWS - LABEL DISTRIBUTION ANALYSIS")
    print("=" * 65)

    dataset = load_dataset(DATASET_NAME, split="train")

    # Count samples by label
    label_counts = Counter(dataset["label"])

    # Original label mapping
    label_names = {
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

    results = []

    for label_id, count in sorted(label_counts.items()):
        results.append({
            "label_id": label_id,
            "category": label_names.get(label_id, "Unknown"),
            "samples": count,
            "percentage": count / len(dataset) * 100
        })

    df = pd.DataFrame(results)

    print("\nLABEL DISTRIBUTION:")
    print(df.to_string(
        index=False,
        formatters={"percentage": "{:.2f}%".format}
    ))

    print("\nTotal samples:", len(dataset))
    print("Number of labels:", len(label_counts))

    # Save report
    df.to_csv(
        "reports/label_distribution.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nSaved to reports/label_distribution.csv")


if __name__ == "__main__":
    main()

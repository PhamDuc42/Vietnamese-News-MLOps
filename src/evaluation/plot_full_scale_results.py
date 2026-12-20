
from pathlib import Path
import json

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


ROOT = Path(__file__).resolve().parents[2]

MATRIX_PATH = ROOT / "reports/full_scale/evaluation/confusion_matrix.npy"
REPORT_PATH = ROOT / "reports/full_scale/evaluation/test_classification_report.json"
OUTPUT_DIR = ROOT / "reports/full_scale/figures"

LABELS = [
    "Thời sự",
    "Thế giới",
    "Kinh doanh",
    "Khoa học - Công nghệ",
    "Bất động sản",
    "Sức khỏe",
    "Thể thao",
    "Giải trí",
    "Pháp luật",
    "Giáo dục",
    "Đời sống"
]


def plot_confusion_matrix(cm):
    plt.figure(figsize=(13, 10))

    sns.heatmap(
        cm,
        annot=True,
        fmt=",d",
        cmap="Blues",
        xticklabels=LABELS,
        yticklabels=LABELS,
        linewidths=0.5,
        cbar=True
    )

    plt.title(
        "Confusion Matrix - Full-scale MultinomialNB",
        fontsize=16,
        fontweight="bold",
        pad=18
    )

    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)

    plt.xticks(rotation=40, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


def plot_normalized_confusion_matrix(cm):
    row_sums = cm.sum(axis=1, keepdims=True)

    normalized_cm = np.divide(
        cm,
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums != 0
    )

    plt.figure(figsize=(13, 10))

    sns.heatmap(
        normalized_cm,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        xticklabels=LABELS,
        yticklabels=LABELS,
        linewidths=0.5,
        vmin=0,
        vmax=1,
        cbar=True
    )

    plt.title(
        "Normalized Confusion Matrix - Full-scale MultinomialNB",
        fontsize=16,
        fontweight="bold",
        pad=18
    )

    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)

    plt.xticks(rotation=40, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "confusion_matrix_normalized.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


def plot_class_f1(report):
    f1_scores = [
        report[str(i)]["f1-score"] * 100
        for i in range(11)
    ]

    plt.figure(figsize=(13, 6))

    bars = plt.bar(
        LABELS,
        f1_scores,
        edgecolor="black",
        linewidth=0.5
    )

    plt.axhline(
        75.0047,
        linestyle="--",
        linewidth=1.5,
        label="Macro F1 = 75.00%"
    )

    for bar, score in zip(bars, f1_scores):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{score:.1f}%",
            ha="center",
            fontsize=9
        )

    plt.title(
        "F1-score by News Category - Full-scale MultinomialNB",
        fontsize=15,
        fontweight="bold"
    )

    plt.xlabel("News Category")
    plt.ylabel("F1-score (%)")

    plt.ylim(0, 110)
    plt.xticks(rotation=35, ha="right")
    plt.legend()
    plt.grid(axis="y", alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "class_f1_scores.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("FULL-SCALE RESULT VISUALIZATION")
    print("=" * 65)

    print("\nLoading evaluation results...")

    cm = np.load(MATRIX_PATH)

    with open(REPORT_PATH, encoding="utf-8") as f:
        report = json.load(f)

    print("Confusion matrix:", cm.shape)

    print("\nGenerating figures...")

    plot_confusion_matrix(cm)
    print("[OK] confusion_matrix.png")

    plot_normalized_confusion_matrix(cm)
    print("[OK] confusion_matrix_normalized.png")

    plot_class_f1(report)
    print("[OK] class_f1_scores.png")

    print("\nAll figures saved to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()

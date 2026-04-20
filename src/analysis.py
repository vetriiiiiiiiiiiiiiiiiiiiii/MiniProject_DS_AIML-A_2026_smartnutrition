from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .preprocessing import MANIFEST_CSV, load_nutrition_data
except ImportError:
    from preprocessing import MANIFEST_CSV, load_nutrition_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRAPH_DIR = PROJECT_ROOT / "outputs" / "graphs"

def load_manifest(manifest_path: Path = MANIFEST_CSV) -> pd.DataFrame:
    return pd.read_csv(manifest_path)


def plot_class_distribution(manifest: pd.DataFrame, output_path: Path | None = None) -> Path:
    """Visualize the number of images in each food class."""
    output_path = output_path or GRAPH_DIR / "class_distribution.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    counts = manifest["label"].value_counts()
    plt.figure(figsize=(9, 5))
    plt.bar(counts.index, counts.values, color=plt.cm.viridis(np.linspace(0.2, 0.8, len(counts))))
    plt.title("Food Class Distribution")
    plt.xlabel("Food Class")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def plot_nutrition_comparison(nutrition_df: pd.DataFrame, output_path: Path | None = None) -> Path:
    """Compare calories and macronutrients for each food class."""
    output_path = output_path or GRAPH_DIR / "nutrition_comparison.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if len(nutrition_df) > 20:
        nutrition_df = nutrition_df.sort_values("calories", ascending=False).head(20).reset_index(drop=True)

    plot_df = nutrition_df.melt(
        id_vars="food_name",
        value_vars=["calories", "protein_g", "fat_g", "carbs_g"],
        var_name="metric",
        value_name="value",
    )

    plt.figure(figsize=(11, 6))
    metrics = plot_df["metric"].unique().tolist()
    foods = nutrition_df["food_name"].tolist()
    x = np.arange(len(foods))
    width = 0.2

    for index, metric in enumerate(metrics):
        metric_values = nutrition_df[metric].tolist()
        plt.bar(x + (index - 1.5) * width, metric_values, width=width, label=metric)

    plt.title("Nutrition Comparison Across Food Classes")
    plt.xlabel("Food Class")
    plt.ylabel("Value")
    plt.xticks(x, foods, rotation=30)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def plot_confusion_matrix(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    labels: list[str],
    output_path: Path | None = None,
) -> Path:
    """Save confusion matrix visualization."""
    output_path = output_path or GRAPH_DIR / "confusion_matrix.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    label_count = len(labels)
    cm = [[0 for _ in range(label_count)] for _ in range(label_count)]
    for actual, predicted in zip(y_true, y_pred):
        cm[int(actual)][int(predicted)] += 1

    fig, ax = plt.subplots(figsize=(7, 6))
    matrix = np.array(cm)
    image = ax.imshow(matrix, cmap="Blues")
    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            ax.text(col_index, row_index, str(matrix[row_index, col_index]), ha="center", va="center", color="black")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_training_history(history: dict[str, list[float]], output_path: Path | None = None) -> Path:
    """Save train/validation learning curves."""
    output_path = output_path or GRAPH_DIR / "training_history.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(history.get("accuracy", [])) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history.get("accuracy", []), marker="o", label="Train Accuracy")
    axes[0].plot(epochs, history.get("val_accuracy", []), marker="o", label="Validation Accuracy")
    axes[0].set_title("Accuracy by Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(epochs, history.get("loss", []), marker="o", label="Train Loss")
    axes[1].plot(epochs, history.get("val_loss", []), marker="o", label="Validation Loss")
    axes[1].set_title("Loss by Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def generate_all_eda_assets() -> list[Path]:
    """Create the standard EDA plots used in the project."""
    manifest = load_manifest()
    nutrition_df = load_nutrition_data()
    return [
        plot_class_distribution(manifest),
        plot_nutrition_comparison(nutrition_df),
    ]


if __name__ == "__main__":
    created_files = generate_all_eda_assets()
    for created_file in created_files:
        print("Generated:", created_file)

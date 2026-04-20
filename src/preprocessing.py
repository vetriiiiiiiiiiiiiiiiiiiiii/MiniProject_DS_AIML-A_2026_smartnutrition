from __future__ import annotations

from pathlib import Path
import re
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd

try:
    import tensorflow as tf
except ImportError:
    tf = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "dataset"
RAW_DATA_DIR = DATASET_DIR / "raw_data"
RAW_IMAGE_DIR = RAW_DATA_DIR / "images"
INDIAN_IMAGE_ROOT = (
    RAW_DATA_DIR / "indian_food_images" / "extracted" / "Indian Food Images" / "Indian Food Images"
)
INDIAN_NUTRITION_CSV = (
    RAW_DATA_DIR / "indian_food_nutrition" / "extracted" / "Indian_Food_Nutrition_Processed.csv"
)
FOOD101TINY_ROOT = RAW_DATA_DIR / "food101tiny" / "data" / "food-101-tiny"
FOOD101TINY_TRAIN_DIR = FOOD101TINY_ROOT / "train"
FOOD101TINY_VALID_DIR = FOOD101TINY_ROOT / "valid"
PROCESSED_DATA_DIR = DATASET_DIR / "processed_data"
MANIFEST_CSV = PROCESSED_DATA_DIR / "image_manifest.csv"
NUTRITION_CSV = PROCESSED_DATA_DIR / "nutrition_lookup.csv"

IMAGE_SIZE = (224, 224)
RANDOM_STATE = 42


def load_nutrition_data(csv_path: Path = NUTRITION_CSV) -> pd.DataFrame:
    """Load the nutrition lookup table."""
    return pd.read_csv(csv_path)


def normalize_label(text: str) -> str:
    """Normalize class and dish names to a consistent snake_case format."""
    text = text.lower().strip()
    text = text.replace("&", "and")
    text = re.sub(r"\([^)]*\)", "", text)
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def create_indian_nutrition_lookup(
    image_root: Path = INDIAN_IMAGE_ROOT,
    nutrition_csv: Path = INDIAN_NUTRITION_CSV,
    output_csv: Path = NUTRITION_CSV,
) -> pd.DataFrame:
    """Create a nutrition lookup table using only exact overlaps between datasets."""
    if not image_root.exists() or not nutrition_csv.exists():
        raise FileNotFoundError("Indian image or nutrition dataset was not found.")

    image_classes = sorted([path.name for path in image_root.iterdir() if path.is_dir()])
    nutrition_df = pd.read_csv(nutrition_csv)
    nutrition_df["food_name"] = nutrition_df["Dish Name"].map(normalize_label)
    aggregated = (
        nutrition_df.groupby("food_name", as_index=False)
        .agg(
            calories=("Calories (kcal)", "mean"),
            protein_g=("Protein (g)", "mean"),
            fat_g=("Fats (g)", "mean"),
            carbs_g=("Carbohydrates (g)", "mean"),
            nutrition_source=("Dish Name", "first"),
        )
        .reset_index(drop=True)
    )
    aggregated[["calories", "protein_g", "fat_g", "carbs_g"]] = aggregated[
        ["calories", "protein_g", "fat_g", "carbs_g"]
    ].round(2)
    merged = aggregated.loc[aggregated["food_name"].isin(image_classes)].copy()
    merged["match_type"] = "exact"
    merged["match_score"] = 1.0
    merged = merged.sort_values("food_name").reset_index(drop=True)

    if merged.empty:
        raise ValueError("No exact overlapping food classes were found between the image and nutrition datasets.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_csv, index=False)
    return merged


def list_image_paths(image_root: Path = RAW_IMAGE_DIR) -> List[Path]:
    """Collect all JPG and PNG files stored in class folders."""
    patterns = ("*.png", "*.jpg", "*.jpeg")
    image_paths: List[Path] = []
    for pattern in patterns:
        image_paths.extend(image_root.rglob(pattern))
    return sorted(image_paths)


def get_active_image_roots() -> List[Path]:
    """Prefer the downloaded Food-101 tiny split folders when available."""
    if INDIAN_IMAGE_ROOT.exists():
        return [INDIAN_IMAGE_ROOT]
    if FOOD101TINY_TRAIN_DIR.exists() and FOOD101TINY_VALID_DIR.exists():
        return [FOOD101TINY_TRAIN_DIR, FOOD101TINY_VALID_DIR]
    return [RAW_IMAGE_DIR]


def build_image_manifest(image_root: Path | None = None) -> pd.DataFrame:
    """Create a dataframe containing image paths, labels, and dataset split when available."""
    records = []
    roots = [image_root] if image_root is not None else get_active_image_roots()
    overlapping_classes: set[str] | None = None

    if image_root is None and INDIAN_IMAGE_ROOT.exists() and INDIAN_NUTRITION_CSV.exists():
        nutrition_lookup = create_indian_nutrition_lookup()
        overlapping_classes = set(nutrition_lookup["food_name"].tolist())

    for root in roots:
        if not root.exists():
            continue
        for image_path in list_image_paths(root):
            label = image_path.parent.name
            if overlapping_classes is not None and label not in overlapping_classes:
                continue
            split_name = image_path.parents[1].name if root in (FOOD101TINY_TRAIN_DIR, FOOD101TINY_VALID_DIR) else "all"
            records.append(
                {
                    "filepath": str(image_path),
                    "label": label,
                    "filename": image_path.name,
                    "split": split_name,
                }
            )

    manifest = pd.DataFrame(records)
    if manifest.empty:
        raise FileNotFoundError(
            "No images were found in the active raw data directories. Download Food-101 tiny or add images first."
        )

    return manifest


def save_manifest(manifest: pd.DataFrame, output_path: Path = MANIFEST_CSV) -> Path:
    """Persist the manifest for downstream analysis and notebooks."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output_path, index=False)
    return output_path


def preprocess_image(image_path: Path, image_size: Tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """Load an image with OpenCV, resize it, and normalize pixels to [0, 1]."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, image_size)
    image = image.astype("float32") / 255.0
    return image


def split_manifest(
    manifest: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split the manifest into train and validation sets with stratification."""
    rng = np.random.default_rng(random_state)
    train_parts = []
    val_parts = []

    for _, group in manifest.groupby("label"):
        indices = np.arange(len(group))
        rng.shuffle(indices)
        split_index = max(1, min(len(group) - 1, int(round(len(group) * (1 - test_size)))))
        group = group.iloc[indices].reset_index(drop=True)
        train_part = group.iloc[:split_index].copy()
        val_part = group.iloc[split_index:].copy()
        train_part["split"] = "train"
        val_part["split"] = "valid"
        train_parts.append(train_part)
        val_parts.append(val_part)

    train_df = pd.concat(train_parts, ignore_index=True)
    val_df = pd.concat(val_parts, ignore_index=True)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def create_tf_datasets(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    image_size: Tuple[int, int] = IMAGE_SIZE,
    batch_size: int = 16,
) -> Tuple["tf.data.Dataset", "tf.data.Dataset", List[str]]:
    """Build TensorFlow datasets from dataframes."""
    if tf is None:
        raise ImportError("TensorFlow is not available in this environment.")

    class_names = sorted(train_df["label"].unique().tolist())
    label_to_index = {label: idx for idx, label in enumerate(class_names)}

    def _build_dataset(dataframe: pd.DataFrame, shuffle: bool) -> tf.data.Dataset:
        filepaths = dataframe["filepath"].astype(str).tolist()
        labels = dataframe["label"].map(label_to_index).astype("int32").tolist()

        ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))

        if shuffle:
            ds = ds.shuffle(buffer_size=len(dataframe), seed=RANDOM_STATE)

        def _load_image(path: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
            image_bytes = tf.io.read_file(path)
            image = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
            image = tf.image.resize(image, image_size)
            image = tf.cast(image, tf.float32) / 255.0
            return image, label

        ds = ds.map(_load_image, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        return ds

    train_ds = _build_dataset(train_df, shuffle=True)
    val_ds = _build_dataset(val_df, shuffle=False)
    return train_ds, val_ds, class_names


def prepare_datasets(batch_size: int = 16) -> Tuple[object, object, List[str], pd.DataFrame]:
    """Full preprocessing pipeline used by the training script."""
    manifest = build_image_manifest()
    if "split" in manifest.columns and {"train", "valid"}.issubset(set(manifest["split"].unique())):
        train_df = manifest.loc[manifest["split"] == "train"].reset_index(drop=True)
        val_df = manifest.loc[manifest["split"] == "valid"].reset_index(drop=True)
    else:
        train_df, val_df = split_manifest(manifest)
        manifest = pd.concat([train_df, val_df], ignore_index=True)
    save_manifest(manifest)
    train_ds, val_ds, class_names = create_tf_datasets(train_df, val_df, batch_size=batch_size)
    return train_ds, val_ds, class_names, manifest


def summarize_dataset(manifest: pd.DataFrame) -> Dict[str, int]:
    """Return class counts for quick inspection."""
    return manifest["label"].value_counts().sort_index().to_dict()


if __name__ == "__main__":
    manifest_df = build_image_manifest()
    save_manifest(manifest_df)
    print("Saved manifest to:", MANIFEST_CSV)
    print("Class distribution:", summarize_dataset(manifest_df))

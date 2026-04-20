from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

try:
    import tensorflow as tf
except ImportError:
    tf = None

try:
    from .analysis import (
        plot_class_distribution,
        plot_confusion_matrix,
        plot_nutrition_comparison,
        plot_training_history,
    )
    from .preprocessing import (
        IMAGE_SIZE,
        INDIAN_IMAGE_ROOT,
        NUTRITION_CSV,
        RAW_IMAGE_DIR,
        build_image_manifest,
        create_indian_nutrition_lookup,
        get_active_image_roots,
        load_nutrition_data,
        prepare_datasets,
        save_manifest,
        split_manifest,
    )
except ImportError:
    from analysis import (
        plot_class_distribution,
        plot_confusion_matrix,
        plot_nutrition_comparison,
        plot_training_history,
    )
    from preprocessing import (
        IMAGE_SIZE,
        INDIAN_IMAGE_ROOT,
        NUTRITION_CSV,
        RAW_IMAGE_DIR,
        build_image_manifest,
        create_indian_nutrition_lookup,
        get_active_image_roots,
        load_nutrition_data,
        prepare_datasets,
        save_manifest,
        split_manifest,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"
TF_MODEL_PATH = OUTPUT_RESULTS_DIR / "food_classifier.keras"
TORCH_MODEL_PATH = OUTPUT_RESULTS_DIR / "food_classifier.pt"
MODEL_PATH = TF_MODEL_PATH if tf is not None else TORCH_MODEL_PATH
LABEL_MAP_PATH = OUTPUT_RESULTS_DIR / "label_map.json"
METRICS_JSON = OUTPUT_RESULTS_DIR / "metrics.json"
CLASSIFICATION_REPORT_CSV = OUTPUT_RESULTS_DIR / "classification_report.csv"
TRAINING_HISTORY_CSV = OUTPUT_RESULTS_DIR / "training_history.csv"
DATASET_SUMMARY_JSON = OUTPUT_RESULTS_DIR / "dataset_summary.json"

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if tf is not None:
    tf.random.set_seed(SEED)


def ensure_sample_dataset(image_root: Path = RAW_IMAGE_DIR, samples_per_class: int = 18) -> None:
    """Generate a small synthetic dataset when no real dataset is available."""
    for root in get_active_image_roots():
        if root.exists() and (any(root.rglob("*.png")) or any(root.rglob("*.jpg")) or any(root.rglob("*.jpeg"))):
            return
    if any(image_root.rglob("*.png")):
        return

    import cv2

    image_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    class_specs = {
        "apple": {"base_color": (40, 40, 220), "shape": "circle"},
        "burger": {"base_color": (40, 180, 210), "shape": "burger"},
        "dosa": {"base_color": (80, 200, 230), "shape": "triangle"},
        "idli": {"base_color": (220, 220, 220), "shape": "idli"},
        "pizza": {"base_color": (60, 140, 240), "shape": "pizza"},
        "salad": {"base_color": (70, 200, 80), "shape": "salad"},
    }

    for label, spec in class_specs.items():
        class_dir = image_root / label
        class_dir.mkdir(parents=True, exist_ok=True)

        for index in range(samples_per_class):
            canvas = np.full((256, 256, 3), 245, dtype=np.uint8)
            noise = rng.integers(0, 25, size=(256, 256, 3), dtype=np.uint8)
            canvas = cv2.subtract(canvas, noise)
            color = tuple(int(min(255, max(0, value + rng.integers(-18, 18)))) for value in spec["base_color"])

            if spec["shape"] == "circle":
                cv2.circle(canvas, (128, 128), 72, color, -1)
                cv2.circle(canvas, (158, 98), 18, (255, 255, 255), -1)
            elif spec["shape"] == "burger":
                cv2.ellipse(canvas, (128, 92), (85, 34), 0, 0, 180, (70, 180, 230), -1)
                cv2.rectangle(canvas, (54, 98), (202, 122), (40, 170, 60), -1)
                cv2.rectangle(canvas, (44, 122), (212, 145), (70, 80, 130), -1)
                cv2.rectangle(canvas, (52, 145), (204, 168), (40, 210, 220), -1)
                cv2.ellipse(canvas, (128, 168), (85, 30), 0, 180, 360, (65, 170, 215), -1)
            elif spec["shape"] == "triangle":
                points = np.array([[64, 176], [192, 176], [128, 72]])
                cv2.fillConvexPoly(canvas, points, color)
                cv2.circle(canvas, (125, 130), 10, (120, 80, 100), -1)
            elif spec["shape"] == "idli":
                for center in [(90, 110), (155, 105), (120, 155)]:
                    cv2.circle(canvas, center, 42, color, -1)
                    cv2.circle(canvas, (center[0] - 10, center[1] - 10), 10, (255, 255, 255), -1)
            elif spec["shape"] == "pizza":
                points = np.array([[70, 188], [190, 164], [116, 58]])
                cv2.fillConvexPoly(canvas, points, color)
                cv2.line(canvas, (72, 188), (191, 165), (60, 90, 180), 12)
                for center in [(128, 130), (108, 98), (150, 112)]:
                    cv2.circle(canvas, center, 12, (30, 60, 180), -1)
            elif spec["shape"] == "salad":
                for _ in range(20):
                    center = (int(rng.integers(70, 190)), int(rng.integers(70, 190)))
                    axes = (int(rng.integers(18, 34)), int(rng.integers(10, 22)))
                    angle = int(rng.integers(0, 180))
                    leaf_color = (
                        int(rng.integers(35, 90)),
                        int(rng.integers(150, 230)),
                        int(rng.integers(35, 90)),
                    )
                    cv2.ellipse(canvas, center, axes, angle, 0, 360, leaf_color, -1)
                cv2.circle(canvas, (155, 110), 12, (40, 40, 210), -1)
                cv2.circle(canvas, (100, 140), 10, (40, 40, 210), -1)

            cv2.putText(
                canvas,
                label,
                (20, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (50, 50, 50),
                2,
                cv2.LINE_AA,
            )
            output_path = class_dir / f"{label}_{index:02d}.png"
            cv2.imwrite(str(output_path), canvas)


def build_model(num_classes: int, input_shape: tuple[int, int, int] = (224, 224, 3)) -> tf.keras.Model:
    """Build a MobileNetV2 transfer learning model."""
    if tf is None:
        raise ImportError("TensorFlow is not available in this environment.")

    try:
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights="imagenet",
        )
    except Exception:
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights=None,
        )

    base_model.trainable = False

    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs * 255.0)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_label_map(class_names: list[str], output_path: Path = LABEL_MAP_PATH) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump({str(idx): label for idx, label in enumerate(class_names)}, file, indent=2)
    return output_path


def load_label_map(label_map_path: Path = LABEL_MAP_PATH) -> dict[int, str]:
    with label_map_path.open("r", encoding="utf-8") as file:
        raw = json.load(file)
    return {int(key): value for key, value in raw.items()}


def train_model(epochs: int = 4, batch_size: int = 16) -> Dict[str, Any]:
    """Train the food classification model on the available dataset."""
    if INDIAN_IMAGE_ROOT.exists():
        create_indian_nutrition_lookup()
    ensure_sample_dataset()

    if tf is not None:
        train_ds, val_ds, class_names, manifest = prepare_datasets(batch_size=batch_size)
        model = build_model(num_classes=len(class_names))

        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=2, restore_best_weights=True)
        ]

        history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=1)

        OUTPUT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        model.save(MODEL_PATH)
        save_label_map(class_names)

        evaluation = evaluate_model(model, val_ds, class_names, manifest, history.history)
        evaluation["history"] = history.history
        evaluation["backend"] = "tensorflow"
        return evaluation

    return train_model_torch(epochs=epochs, batch_size=batch_size)


def classification_report_dict(y_true: list[int], y_pred: list[int], class_names: list[str]) -> dict[str, dict[str, float]]:
    report: dict[str, dict[str, float]] = {}
    total_correct = sum(int(a == b) for a, b in zip(y_true, y_pred))
    total = len(y_true)
    precisions = []
    recalls = []
    f1_scores = []
    supports = []

    for index, class_name in enumerate(class_names):
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == index and b == index)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != index and b == index)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == index and b != index)
        support = sum(1 for a in y_true if a == index)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        report[class_name] = {
            "precision": precision,
            "recall": recall,
            "f1-score": f1_score,
            "support": float(support),
        }
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1_score)
        supports.append(float(support))

    report["accuracy"] = {
        "precision": total_correct / total if total else 0.0,
        "recall": total_correct / total if total else 0.0,
        "f1-score": total_correct / total if total else 0.0,
        "support": float(total),
    }

    if supports:
        total_support = sum(supports)
        report["macro avg"] = {
            "precision": float(sum(precisions) / len(precisions)),
            "recall": float(sum(recalls) / len(recalls)),
            "f1-score": float(sum(f1_scores) / len(f1_scores)),
            "support": float(total_support),
        }
        report["weighted avg"] = {
            "precision": float(sum(p * s for p, s in zip(precisions, supports)) / total_support),
            "recall": float(sum(r * s for r, s in zip(recalls, supports)) / total_support),
            "f1-score": float(sum(f * s for f, s in zip(f1_scores, supports)) / total_support),
            "support": float(total_support),
        }
    return report


def evaluate_model(
    model: Any,
    val_ds: Any,
    class_names: list[str],
    manifest: pd.DataFrame,
    history: dict[str, list[float]] | None = None,
) -> Dict[str, Any]:
    """Compute evaluation metrics and save them to disk."""
    if tf is not None and hasattr(model, "predict"):
        probabilities = model.predict(val_ds, verbose=0)
        y_pred = probabilities.argmax(axis=1).tolist()

        y_true_batches = []
        for _, labels in val_ds:
            y_true_batches.extend(labels.numpy().tolist())
    else:
        device = next(model.parameters()).device
        y_true_batches = []
        y_pred = []
        model.eval()
        with torch.no_grad():
            for images, labels in val_ds:
                images = images.to(device)
                outputs = model(images)
                predictions = outputs.argmax(dim=1).cpu().numpy().tolist()
                y_pred.extend(predictions)
                y_true_batches.extend(labels.numpy().tolist())

    accuracy = sum(int(actual == predicted) for actual, predicted in zip(y_true_batches, y_pred)) / len(y_true_batches)
    report_dict = classification_report_dict(y_true_batches, y_pred, class_names)

    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv(CLASSIFICATION_REPORT_CSV)
    plot_class_distribution(manifest)
    plot_confusion_matrix(y_true_batches, y_pred, class_names)
    plot_nutrition_comparison(load_nutrition_data())
    if history:
        pd.DataFrame(history).to_csv(TRAINING_HISTORY_CSV, index_label="epoch")
        plot_training_history(history)

    split_counts = manifest["split"].value_counts().sort_index().to_dict() if "split" in manifest.columns else {}
    class_counts = manifest["label"].value_counts().sort_index().to_dict()
    dataset_summary = {
        "total_samples": int(len(manifest)),
        "num_classes": int(len(class_names)),
        "classes": class_names,
        "split_counts": {key: int(value) for key, value in split_counts.items()},
        "class_counts": {key: int(value) for key, value in class_counts.items()},
    }
    with DATASET_SUMMARY_JSON.open("w", encoding="utf-8") as file:
        json.dump(dataset_summary, file, indent=2)

    metrics_payload = {
        "accuracy": float(accuracy),
        "macro_precision": float(report_dict["macro avg"]["precision"]),
        "macro_recall": float(report_dict["macro avg"]["recall"]),
        "macro_f1_score": float(report_dict["macro avg"]["f1-score"]),
        "weighted_precision": float(report_dict["weighted avg"]["precision"]),
        "weighted_recall": float(report_dict["weighted avg"]["recall"]),
        "weighted_f1_score": float(report_dict["weighted avg"]["f1-score"]),
        "classes": class_names,
        "samples_evaluated": int(len(y_true_batches)),
        "dataset_summary_path": str(DATASET_SUMMARY_JSON),
        "training_history_path": str(TRAINING_HISTORY_CSV) if history else None,
    }

    with METRICS_JSON.open("w", encoding="utf-8") as file:
        json.dump(metrics_payload, file, indent=2)

    return metrics_payload


class FoodTorchDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, class_names: list[str], transform: transforms.Compose):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform
        self.label_to_index = {label: idx for idx, label in enumerate(class_names)}

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.dataframe.iloc[index]
        image = Image.open(row["filepath"]).convert("RGB")
        image_tensor = self.transform(image)
        label_tensor = torch.tensor(self.label_to_index[row["label"]], dtype=torch.long)
        return image_tensor, label_tensor


def build_torch_model(num_classes: int) -> nn.Module:
    try:
        weights = models.MobileNet_V2_Weights.DEFAULT
        model = models.mobilenet_v2(weights=weights)
    except Exception:
        model = models.mobilenet_v2(weights=None)

    for parameter in model.features.parameters():
        parameter.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def train_model_torch(epochs: int = 4, batch_size: int = 16) -> Dict[str, Any]:
    manifest = build_image_manifest()
    if "split" in manifest.columns and {"train", "valid"}.issubset(set(manifest["split"].unique())):
        train_df = manifest.loc[manifest["split"] == "train"].reset_index(drop=True)
        val_df = manifest.loc[manifest["split"] == "valid"].reset_index(drop=True)
    else:
        train_df, val_df = split_manifest(manifest)
        manifest = pd.concat([train_df, val_df], ignore_index=True)
    save_manifest(manifest)
    class_names = sorted(manifest["label"].unique().tolist())

    transform = transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
        ]
    )

    train_dataset = FoodTorchDataset(train_df, class_names, transform)
    val_dataset = FoodTorchDataset(val_df, class_names, transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_torch_model(len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.classifier[1].parameters(), lr=1e-3)

    history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * labels.size(0)
            train_correct += (outputs.argmax(dim=1) == labels).sum().item()
            train_total += labels.size(0)

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * labels.size(0)
                val_correct += (outputs.argmax(dim=1) == labels).sum().item()
                val_total += labels.size(0)

        history["loss"].append(train_loss / train_total)
        history["accuracy"].append(train_correct / train_total)
        history["val_loss"].append(val_loss / val_total)
        history["val_accuracy"].append(val_correct / val_total)
        print(
            f"Epoch {epoch + 1}/{epochs} - "
            f"loss: {history['loss'][-1]:.4f} - accuracy: {history['accuracy'][-1]:.4f} - "
            f"val_loss: {history['val_loss'][-1]:.4f} - val_accuracy: {history['val_accuracy'][-1]:.4f}"
        )

    OUTPUT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    save_label_map(class_names)

    pd.DataFrame(history).to_csv(TRAINING_HISTORY_CSV, index_label="epoch")
    evaluation = evaluate_model(model, val_loader, class_names, manifest, history)
    evaluation["history"] = history
    evaluation["backend"] = "pytorch"
    return evaluation


def load_trained_model(model_path: Path = MODEL_PATH) -> Any:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python src/model.py` to create it."
        )
    if tf is not None and model_path.suffix == ".keras":
        return tf.keras.models.load_model(model_path)

    label_map = load_label_map()
    model = build_torch_model(len(label_map))
    state_dict = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model


def map_to_nutrition(food_label: str, nutrition_csv: Path = NUTRITION_CSV) -> Dict[str, Any]:
    nutrition_df = pd.read_csv(nutrition_csv)
    match = nutrition_df.loc[nutrition_df["food_name"].str.lower() == food_label.lower()]
    if match.empty:
        raise KeyError(f"No nutrition data found for label: {food_label}")
    return match.iloc[0].to_dict()


def predict_food(
    image_path: Path,
    model: Any | None = None,
    label_map_path: Path = LABEL_MAP_PATH,
) -> Dict[str, Any]:
    """Predict the food class for a single image and attach nutrition details."""
    if model is None:
        model = load_trained_model()

    label_map = load_label_map(label_map_path)

    if tf is not None and hasattr(model, "predict"):
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not read input image: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, IMAGE_SIZE)
        image = image.astype("float32") / 255.0
        image_batch = np.expand_dims(image, axis=0)
        probabilities = model.predict(image_batch, verbose=0)[0]
        predicted_index = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_index])
    else:
        transform = transforms.Compose([transforms.Resize(IMAGE_SIZE), transforms.ToTensor()])
        image = Image.open(image_path).convert("RGB")
        image_tensor = transform(image).unsqueeze(0)
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0].numpy()
        predicted_index = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_index])

    predicted_label = label_map[predicted_index]

    return {
        "predicted_label": predicted_label,
        "confidence": confidence,
        "nutrition": map_to_nutrition(predicted_label),
    }


def main() -> None:
    results = train_model()
    print("Training complete.")
    print(f"Validation accuracy: {results['accuracy']:.4f}")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Metrics saved to: {METRICS_JSON}")


if __name__ == "__main__":
    main()

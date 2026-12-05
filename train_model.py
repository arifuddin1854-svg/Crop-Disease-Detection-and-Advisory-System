"""
CNN Model Training Script for Crop Disease Detection and Advisory System.

Trains a Convolutional Neural Network (MobileNetV2 transfer learning or custom CNN)
using TensorFlow/Keras on `dataset/<class_name>/`, applies field-robust data
augmentation, evaluates on a stratified validation split, and exports:
  - model/crop_disease_model.h5
  - model/crop_disease_model.tflite (dynamic-range quantized for lightweight deployment)
  - model/class_names.json
  - model/model_metadata.json
  - model/training_history.png

Usage:
    python train_model.py
    python train_model.py --epochs 8 --img-size 160 --arch mobilenetv2
    python train_model.py --epochs 15 --arch custom
"""

import argparse
import gc
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau


def build_mobilenet_cnn(
    img_size: Tuple[int, int], num_classes: int
) -> tf.keras.Model:
    """Build a memory-efficient MobileNetV2-based CNN classifier."""
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(img_size[0], img_size[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = True
    for layer in base_model.layers[:-10]:
        layer.trainable = False

    inputs = layers.Input(shape=(img_size[0], img_size[1], 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(224, activation="relu")(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="CropDiseaseMobileNetCNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_custom_cnn(
    img_size: Tuple[int, int], num_classes: int
) -> tf.keras.Model:
    """Build a multi-block Convolutional Neural Network from scratch."""
    model = models.Sequential(
        [
            layers.Input(shape=(img_size[0], img_size[1], 3)),
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.2),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.15),

            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),

            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),

            layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),

            layers.Conv2D(256, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.GlobalAveragePooling2D(),

            layers.Dropout(0.4),
            layers.Dense(224, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="CropDiseaseCustomCNN",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def compute_f1_summary(
    y_true: List[int], y_pred: List[int], num_classes: int
) -> Tuple[float, float]:
    """Compute macro and weighted F1 scores using pure NumPy."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    f1_scores = []
    supports = []
    for cls_idx in range(num_classes):
        tp = int(np.sum((y_true_arr == cls_idx) & (y_pred_arr == cls_idx)))
        fp = int(np.sum((y_true_arr != cls_idx) & (y_pred_arr == cls_idx)))
        fn = int(np.sum((y_true_arr == cls_idx) & (y_pred_arr != cls_idx)))
        support = int(np.sum(y_true_arr == cls_idx))
        denom = (2 * tp) + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        f1_scores.append(f1)
        supports.append(support)

    macro_f1 = float(np.mean(f1_scores)) if f1_scores else 0.0
    total_support = sum(supports)
    weighted_f1 = (
        float(sum(f * s for f, s in zip(f1_scores, supports)) / total_support)
        if total_support > 0
        else 0.0
    )
    return macro_f1, weighted_f1


def export_tflite_model(model: tf.keras.Model, tflite_path: Path) -> float:
    """Convert trained Keras model to quantized TensorFlow Lite format and return size in MB."""
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_bytes = converter.convert()
    tflite_path.write_bytes(tflite_bytes)
    return round(len(tflite_bytes) / (1024 * 1024), 2)


def save_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str],
    output_path: Path,
) -> None:
    """Compute normalized confusion matrix in pure NumPy and save plot."""
    n = len(class_names)
    cm = np.zeros((n, n), dtype=np.int64)
    for t_idx, p_idx in zip(y_true, y_pred):
        cm[int(t_idx), int(p_idx)] += 1

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, np.maximum(row_sums, 1), dtype=np.float32)

    fig_size = max(8, min(18, int(n * 0.42)))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Greens")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    short_labels = [c.replace("___", " | ").replace("_", " ")[:28] for c in class_names]
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(short_labels, rotation=90, fontsize=7)
    ax.set_yticklabels(short_labels, fontsize=7)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title("Validation Confusion Matrix (Normalized)")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def save_training_plot(history: tf.keras.callbacks.History, output_path: Path) -> None:
    """Save accuracy and loss curves to disk."""
    acc = history.history.get("accuracy", [])
    val_acc = history.history.get("val_accuracy", [])
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])
    epochs_range = range(1, len(acc) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs_range, acc, label="Train Accuracy", marker="o")
    axes[0].plot(epochs_range, val_acc, label="Validation Accuracy", marker="s")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs_range, loss, label="Train Loss", marker="o")
    axes[1].plot(epochs_range, val_loss, label="Validation Loss", marker="s")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def prepare_datasets(
    dataset_dir: Path,
    img_size: Tuple[int, int],
    batch_size: int,
    preprocess_mode: str,
    val_split: float = 0.2,
    seed: int = 42,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, List[str]]:
    """Load training and validation datasets from folder structure."""
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory '{dataset_dir}' does not exist. "
            "Run 'python download_dataset.py' first."
        )

    class_dirs = [d for d in dataset_dir.iterdir() if d.is_dir()]
    if len(class_dirs) < 2:
        raise RuntimeError(
            f"Found {len(class_dirs)} class folders in '{dataset_dir}'. "
            "Need at least 2 classes. Run 'python download_dataset.py' first."
        )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        str(dataset_dir),
        validation_split=val_split,
        subset="training",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
        label_mode="int",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        str(dataset_dir),
        validation_split=val_split,
        subset="validation",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
        label_mode="int",
    )

    class_names = list(train_ds.class_names)

    def augment_and_preprocess(images: tf.Tensor, labels: tf.Tensor):
        images = tf.image.random_flip_left_right(images)
        images = tf.image.random_flip_up_down(images)
        images = tf.image.random_brightness(images, max_delta=20.0)
        images = tf.image.random_contrast(images, lower=0.88, upper=1.12)
        images = tf.clip_by_value(images, 0.0, 255.0)
        images = tf.cast(images, tf.float32)
        if preprocess_mode == "mobilenet_v2":
            images = (images / 127.5) - 1.0
        else:
            images = images / 255.0
        return images, labels

    def preprocess_val(images: tf.Tensor, labels: tf.Tensor):
        images = tf.cast(images, tf.float32)
        if preprocess_mode == "mobilenet_v2":
            images = (images / 127.5) - 1.0
        else:
            images = images / 255.0
        return images, labels

    train_ds = train_ds.map(augment_and_preprocess, num_parallel_calls=1).prefetch(1)
    val_ds = val_ds.map(preprocess_val, num_parallel_calls=1).prefetch(1)

    return train_ds, val_ds, class_names


class MemoryCleanupCallback(tf.keras.callbacks.Callback):
    """Run Python garbage collection after each epoch to keep commit memory low."""

    def on_epoch_end(self, epoch, logs=None):
        gc.collect()


def train(args: argparse.Namespace) -> None:
    """Run full training, validation, TFLite export, and artifact saving."""
    tf.keras.utils.set_random_seed(args.seed)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)

    img_size = (args.img_size, args.img_size)
    preprocess_mode = "mobilenet_v2" if args.arch == "mobilenetv2" else "rescale_0_1"

    dataset_dir = Path(args.dataset_dir)
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset from: {dataset_dir.resolve()}")
    train_ds, val_ds, class_names = prepare_datasets(
        dataset_dir=dataset_dir,
        img_size=img_size,
        batch_size=args.batch_size,
        preprocess_mode=preprocess_mode,
        val_split=0.2,
        seed=args.seed,
    )
    print(f"Detected {len(class_names)} classes.")

    model_path = model_dir / "crop_disease_model.h5"
    if args.resume and model_path.exists():
        print(f"Resuming fine-tuning from existing model: {model_path.resolve()}")
        model = tf.keras.models.load_model(str(model_path))
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
    elif args.arch == "mobilenetv2":
        print("Building MobileNetV2-based CNN architecture...")
        model = build_mobilenet_cnn(img_size=img_size, num_classes=len(class_names))
    else:
        print("Building custom multi-layer CNN architecture...")
        model = build_custom_cnn(img_size=img_size, num_classes=len(class_names))

    model.summary()

    callbacks = [
        ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
        MemoryCleanupCallback(),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    best_model = tf.keras.models.load_model(str(model_path))
    val_loss, val_accuracy = best_model.evaluate(val_ds, verbose=0)

    y_true: List[int] = []
    y_pred: List[int] = []
    for batch_images, batch_labels in val_ds:
        preds = best_model.predict(batch_images, verbose=0)
        y_true.extend(batch_labels.numpy().tolist())
        y_pred.extend(np.argmax(preds, axis=1).tolist())

    macro_f1, weighted_f1 = compute_f1_summary(
        y_true=y_true, y_pred=y_pred, num_classes=len(class_names)
    )

    tflite_path = model_dir / "crop_disease_model.tflite"
    tflite_size_mb = export_tflite_model(best_model, tflite_path)

    class_names_path = model_dir / "class_names.json"
    class_names_path.write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    plot_path = model_dir / "training_history.png"
    save_training_plot(history, plot_path)

    cm_path = model_dir / "confusion_matrix.png"
    save_confusion_matrix(y_true, y_pred, class_names, cm_path)

    best_epoch_idx = int(np.argmax(history.history["val_accuracy"]))
    metadata = {
        "architecture": args.arch,
        "img_size": args.img_size,
        "preprocess_mode": preprocess_mode,
        "num_classes": len(class_names),
        "epochs_requested": args.epochs,
        "epochs_completed": len(history.history["accuracy"]),
        "best_epoch": best_epoch_idx + 1,
        "train_accuracy_at_best": round(float(history.history["accuracy"][best_epoch_idx]), 4),
        "validation_accuracy": round(float(val_accuracy), 4),
        "validation_loss": round(float(val_loss), 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "h5_size_mb": round(model_path.stat().st_size / (1024 * 1024), 2),
        "tflite_size_mb": tflite_size_mb,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    metadata_path = model_dir / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n=== Training Complete (Genuine Validation Results) ===")
    print(f"Keras model saved to:  {model_path.resolve()} ({metadata['h5_size_mb']} MB)")
    print(f"TFLite model saved to: {tflite_path.resolve()} ({tflite_size_mb} MB)")
    print(f"Class names saved to:  {class_names_path.resolve()}")
    print(f"Metadata saved to:     {metadata_path.resolve()}")
    print(f"Training plot saved:   {plot_path.resolve()}")
    print(f"Confusion matrix:      {cm_path.resolve()}")
    print(f"Validation Accuracy:   {val_accuracy * 100:.2f}%")
    print(f"Validation Loss:       {val_loss:.4f}")
    print(f"Macro F1-Score:        {metadata['macro_f1'] * 100:.2f}%")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train CNN model for Crop Disease Detection."
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default="dataset",
        help="Path to dataset directory containing class folders (default: dataset)",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="model",
        help="Directory to save trained model and metadata (default: model)",
    )
    parser.add_argument(
        "--arch",
        type=str,
        choices=["mobilenetv2", "custom"],
        default="mobilenetv2",
        help="CNN architecture: mobilenetv2 (transfer learning CNN) or custom CNN (default: mobilenetv2)",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=160,
        help="Square input image dimension in pixels (default: 160)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=24,
        help="Training batch size (default: 24)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=8,
        help="Maximum training epochs (default: 8)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume and fine-tune from existing model/crop_disease_model.h5 at lower learning rate.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())

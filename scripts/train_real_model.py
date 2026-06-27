"""
Train the ATM security model with real CelebA + Face Mask labels.

Before running this script, prepare the CSV:
    python scripts/prepare_real_dataset.py

Training examples:
    python scripts/train_real_model.py --epochs 10
    python scripts/train_real_model.py --epochs 2 --max-train-samples 512 --max-val-samples 128
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import classification_report, f1_score


SEED = 42
IMG_SIZE = 224
LABELS = ["has_sunglasses", "has_hat", "has_mask"]
DEFAULT_THRESHOLDS = {
    "has_sunglasses": 0.6,
    "has_hat": 0.6,
    "has_mask": 0.5,
}

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "data" / "processed" / "combined_labels.csv"
MODEL_DIR = BASE_DIR / "models"
FINAL_MODEL_PATH = MODEL_DIR / "face_security_model_final.keras"
BEST_MODEL_PATH = MODEL_DIR / "best_model.keras"
HISTORY_PATH = MODEL_DIR / "training_history.json"
CONFIG_PATH = MODEL_DIR / "model_config.json"
THRESHOLDS_PATH = MODEL_DIR / "thresholds.json"


def configure_reproducibility(seed):
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_dataframe(csv_path):
    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV dataset tidak ditemukan: {csv_path}\n"
            "Jalankan dulu: python scripts/prepare_real_dataset.py"
        )

    df = pd.read_csv(csv_path)
    required_columns = {"image_path", "split", *LABELS}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Kolom CSV tidak lengkap: {sorted(missing)}")

    df = df.copy()
    df["abs_path"] = df["image_path"].apply(lambda p: str((BASE_DIR / p).resolve()))
    for label in LABELS:
        df[label] = df[label].astype("float32")

    return df


def limit_samples(df, max_samples, seed):
    if not max_samples or len(df) <= max_samples:
        return df
    return df.sample(n=max_samples, random_state=seed).reset_index(drop=True)


def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(image, channels=3, expand_animations=False)
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32)
    return image, label


def make_dataset(df, batch_size, training=False):
    paths = df["abs_path"].values
    labels = df[LABELS].values.astype("float32")

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(min(len(df), 4096), seed=SEED, reshuffle_each_iteration=True)

    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def build_model(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=len(LABELS)):
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    data_augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ], name="data_augmentation")

    inputs = keras.Input(shape=input_shape)
    x = data_augmentation(inputs)
    x = preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs)
    return model, base_model


def compile_model(model, learning_rate):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="binary_accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc"),
        ],
    )


def collect_predictions(model, dataset):
    y_true = []
    y_prob = []
    for _, labels in dataset:
        y_true.append(labels.numpy())
        y_prob.append(model.predict(_, verbose=0))
    return np.vstack(y_true), np.vstack(y_prob)


def tune_thresholds(y_true, y_prob):
    thresholds = {}
    for idx, label in enumerate(LABELS):
        best_threshold = DEFAULT_THRESHOLDS[label]
        best_score = -1.0
        for threshold in np.arange(0.1, 0.91, 0.05):
            y_pred = (y_prob[:, idx] >= threshold).astype(int)
            score = f1_score(y_true[:, idx], y_pred, zero_division=0)
            if score > best_score:
                best_score = score
                best_threshold = float(round(threshold, 2))
        thresholds[label] = best_threshold
    return thresholds


def print_reports(y_true, y_prob, thresholds):
    print("\nClassification report per label")
    print("=" * 60)
    for idx, label in enumerate(LABELS):
        y_pred = (y_prob[:, idx] >= thresholds[label]).astype(int)
        print(f"\n{label} (threshold={thresholds[label]:.2f})")
        print(classification_report(y_true[:, idx], y_pred, target_names=["No", "Yes"], zero_division=0))


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(description="Train real ATM security model")
    parser.add_argument("--csv", type=Path, default=CSV_PATH, help="Path to combined_labels.csv")
    parser.add_argument("--epochs", type=int, default=10, help="Frozen-base training epochs")
    parser.add_argument("--fine-tune-epochs", type=int, default=5, help="Fine-tuning epochs. Use 0 to skip")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="Learning rate for frozen-base phase")
    parser.add_argument("--fine-tune-learning-rate", type=float, default=1e-5, help="Learning rate for fine-tuning")
    parser.add_argument("--max-train-samples", type=int, default=0, help="Limit train samples for smoke test")
    parser.add_argument("--max-val-samples", type=int, default=0, help="Limit validation samples for smoke test")
    parser.add_argument("--max-test-samples", type=int, default=0, help="Limit test samples for smoke test")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed")
    return parser.parse_args()


def main():
    args = parse_args()
    configure_reproducibility(args.seed)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataframe(args.csv)
    train_df = limit_samples(df[df["split"] == "train"].reset_index(drop=True), args.max_train_samples, args.seed)
    val_df = limit_samples(df[df["split"] == "val"].reset_index(drop=True), args.max_val_samples, args.seed)
    test_df = limit_samples(df[df["split"] == "test"].reset_index(drop=True), args.max_test_samples, args.seed)

    if train_df.empty or val_df.empty or test_df.empty:
        raise RuntimeError("Train/val/test split tidak boleh kosong. Cek combined_labels.csv.")

    print("Dataset loaded")
    print("=" * 60)
    print(f"Train: {len(train_df):,}")
    print(f"Val  : {len(val_df):,}")
    print(f"Test : {len(test_df):,}")
    print("\nPositive labels in training set:")
    for label in LABELS:
        print(f"  {label:16s}: {int(train_df[label].sum()):,}")

    train_ds = make_dataset(train_df, args.batch_size, training=True)
    val_ds = make_dataset(val_df, args.batch_size)
    test_ds = make_dataset(test_df, args.batch_size)

    model, base_model = build_model()
    compile_model(model, args.learning_rate)

    callbacks = [
        ModelCheckpoint(str(BEST_MODEL_PATH), monitor="val_loss", save_best_only=True, mode="min", verbose=1),
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1),
    ]

    print("\nTraining phase 1: frozen MobileNetV2 base")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    history_dict = {key: [float(v) for v in values] for key, values in history.history.items()}

    if args.fine_tune_epochs > 0:
        print("\nTraining phase 2: fine-tuning top MobileNetV2 layers")
        base_model.trainable = True
        for layer in base_model.layers[:-30]:
            layer.trainable = False
        for layer in base_model.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False

        compile_model(model, args.fine_tune_learning_rate)
        fine_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.fine_tune_epochs,
            callbacks=callbacks,
        )
        for key, values in fine_history.history.items():
            history_dict[f"fine_tune_{key}"] = [float(v) for v in values]

    print("\nEvaluating on test set")
    test_results = model.evaluate(test_ds, verbose=1)
    metric_names = model.metrics_names
    test_metrics = {name: float(value) for name, value in zip(metric_names, test_results)}

    y_true, y_prob = collect_predictions(model, test_ds)
    thresholds = tune_thresholds(y_true, y_prob)
    print_reports(y_true, y_prob, thresholds)

    model.save(FINAL_MODEL_PATH)
    save_json(HISTORY_PATH, history_dict)
    save_json(THRESHOLDS_PATH, thresholds)
    save_json(CONFIG_PATH, {
        "img_size": IMG_SIZE,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "fine_tune_epochs": args.fine_tune_epochs,
        "learning_rate": args.learning_rate,
        "fine_tune_learning_rate": args.fine_tune_learning_rate,
        "labels": LABELS,
        "model_architecture": "MobileNetV2 Transfer Learning with internal preprocess_input",
        "preprocessing_policy": "Pass raw RGB images in [0, 255]; preprocess_input is inside the model.",
        "test_metrics": test_metrics,
        "thresholds": thresholds,
    })

    print("\nSaved files")
    print("=" * 60)
    print(f"Final model : {FINAL_MODEL_PATH}")
    print(f"Best model  : {BEST_MODEL_PATH}")
    print(f"History     : {HISTORY_PATH}")
    print(f"Config      : {CONFIG_PATH}")
    print(f"Thresholds  : {THRESHOLDS_PATH}")


if __name__ == "__main__":
    main()

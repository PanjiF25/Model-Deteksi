"""
Utility Functions untuk Model Deteksi Keamanan ATM

Helper functions untuk loading data, preprocessing, visualization, dan evaluation.
"""

import os
from pathlib import Path
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow import keras
from sklearn.metrics import confusion_matrix, classification_report


# Configuration
IMG_SIZE = 224
LABELS = ['has_sunglasses', 'has_hat', 'has_mask']


def load_image(image_path, target_size=(IMG_SIZE, IMG_SIZE)):
    """
    Load dan resize image dari file

    Args:
        image_path: Path ke image file
        target_size: Target size untuk resize (height, width)

    Returns:
        Image array (RGB format)
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Cannot read image from {image_path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)

    return img


def load_images_from_folder(folder_path, target_size=(IMG_SIZE, IMG_SIZE)):
    """
    Load semua images dari folder

    Args:
        folder_path: Path ke folder
        target_size: Target size untuk resize

    Returns:
        List of image arrays
    """
    folder = Path(folder_path)
    extensions = ['.jpg', '.jpeg', '.png', '.bmp']

    images = []
    image_paths = []

    for ext in extensions:
        for img_path in folder.glob(f'*{ext}'):
            try:
                img = load_image(img_path, target_size)
                images.append(img)
                image_paths.append(str(img_path))
            except Exception as e:
                print(f"Error loading {img_path}: {e}")

    return np.array(images), image_paths


def preprocess_for_model(images):
    """
    Prepare images untuk model hasil training real.

    PENTING: Model sudah mengandung MobileNetV2 preprocess_input di dalam
    arsitekturnya. Function ini hanya memastikan image menjadi float32
    dengan range raw [0, 255], supaya preprocessing tidak dobel.

    Args:
        images: Numpy array of RGB images (shape: (N, H, W, 3))

    Returns:
        Float32 images in raw [0, 255] range
    """
    return images.astype('float32')


def visualize_samples(images, labels=None, predictions=None,
                     num_samples=12, figsize=(15, 10)):
    """
    Visualize sample images dengan labels dan/atau predictions

    Args:
        images: Array of images
        labels: True labels (optional)
        predictions: Predicted labels (optional)
        num_samples: Number of samples to display
        figsize: Figure size
    """
    n_rows = (num_samples + 3) // 4
    n_cols = min(4, num_samples)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if num_samples == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for i in range(num_samples):
        if i >= len(images):
            axes[i].axis('off')
            continue

        idx = i if len(images) <= num_samples else np.random.randint(0, len(images))
        img = images[idx]

        # Display image
        axes[i].imshow(img)

        # Create title
        title_parts = []

        if labels is not None:
            true_labels = [LABELS[j].replace('has_', '')
                          for j, val in enumerate(labels[idx]) if val == 1]
            if true_labels:
                title_parts.append(f"True: {', '.join(true_labels)}")
            else:
                title_parts.append("True: Clear")

        if predictions is not None:
            pred_labels = [LABELS[j].replace('has_', '')
                          for j, val in enumerate(predictions[idx]) if val == 1]
            if pred_labels:
                title_parts.append(f"Pred: {', '.join(pred_labels)}")
            else:
                title_parts.append("Pred: Clear")

        if title_parts:
            axes[i].set_title('\n'.join(title_parts), fontsize=9)

        axes[i].axis('off')

    # Hide unused subplots
    for i in range(num_samples, len(axes)):
        axes[i].axis('off')

    plt.tight_layout()
    return fig


def plot_confusion_matrices(y_true, y_pred, labels=LABELS, figsize=(15, 5)):
    """
    Plot confusion matrices untuk setiap label

    Args:
        y_true: True labels (shape: (N, num_labels))
        y_pred: Predicted labels (shape: (N, num_labels))
        labels: Label names
        figsize: Figure size
    """
    fig, axes = plt.subplots(1, len(labels), figsize=figsize)

    if len(labels) == 1:
        axes = [axes]

    for i, label_name in enumerate(labels):
        cm = confusion_matrix(y_true[:, i], y_pred[:, i])

        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                   xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])

        axes[i].set_title(f'{label_name}')
        axes[i].set_ylabel('True Label')
        axes[i].set_xlabel('Predicted Label')

    plt.tight_layout()
    return fig


def print_classification_reports(y_true, y_pred, labels=LABELS):
    """
    Print classification report untuk setiap label

    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: Label names
    """
    print("\nClassification Reports:")
    print("="*60)

    for i, label_name in enumerate(labels):
        print(f"\n{label_name.upper()}:")
        print(classification_report(y_true[:, i], y_pred[:, i],
                                   target_names=['No', 'Yes']))


def calculate_metrics(y_true, y_pred):
    """
    Calculate various metrics untuk multi-label classification

    Args:
        y_true: True labels (shape: (N, num_labels))
        y_pred: Predicted labels (shape: (N, num_labels))

    Returns:
        Dictionary of metrics
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    metrics = {}

    # Per-label metrics
    for i, label in enumerate(LABELS):
        metrics[f'{label}_accuracy'] = accuracy_score(y_true[:, i], y_pred[:, i])
        metrics[f'{label}_precision'] = precision_score(y_true[:, i], y_pred[:, i], zero_division=0)
        metrics[f'{label}_recall'] = recall_score(y_true[:, i], y_pred[:, i], zero_division=0)
        metrics[f'{label}_f1'] = f1_score(y_true[:, i], y_pred[:, i], zero_division=0)

    # Overall metrics (averaging across labels)
    metrics['overall_accuracy'] = accuracy_score(y_true, y_pred)
    metrics['micro_precision'] = precision_score(y_true, y_pred, average='micro', zero_division=0)
    metrics['micro_recall'] = recall_score(y_true, y_pred, average='micro', zero_division=0)
    metrics['micro_f1'] = f1_score(y_true, y_pred, average='micro', zero_division=0)

    metrics['macro_precision'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['macro_recall'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['macro_f1'] = f1_score(y_true, y_pred, average='macro', zero_division=0)

    return metrics


def visualize_atm_security_results(images, results, num_samples=12, figsize=(16, 12)):
    """
    Visualize hasil ATM security check

    Args:
        images: Array of images
        results: List of result dicts dari check_security()
        num_samples: Number of samples to display
        figsize: Figure size
    """
    n_rows = (num_samples + 3) // 4
    n_cols = min(4, num_samples)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten() if num_samples > 1 else [axes]

    for i in range(num_samples):
        if i >= len(images):
            axes[i].axis('off')
            continue

        idx = i if len(images) <= num_samples else np.random.randint(0, len(images))
        img = images[idx]
        result = results[idx]

        # Display image
        axes[i].imshow(img)

        # Color berdasarkan safety
        border_color = 'green' if result['is_safe'] else 'red'

        # Title
        status = "✅ AMAN" if result['is_safe'] else "⚠️ TIDAK AMAN"
        axes[i].set_title(status, fontsize=10, color=border_color, weight='bold')

        # Add detected items text
        if result['detected_items']:
            items_text = '\n'.join(result['detected_items'])
            axes[i].text(0.5, -0.1, items_text,
                        transform=axes[i].transAxes,
                        ha='center', fontsize=8, color='red')

        axes[i].axis('off')

        # Border
        for spine in axes[i].spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(3)

    # Hide unused subplots
    for i in range(num_samples, len(axes)):
        axes[i].axis('off')

    plt.tight_layout()
    plt.suptitle("ATM Security System - Results", fontsize=14, y=1.02, weight='bold')
    return fig


def save_model_with_metadata(model, save_path, config):
    """
    Save model dengan metadata

    Args:
        model: Keras model
        save_path: Path untuk save model
        config: Configuration dictionary
    """
    import json

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Save model
    model.save(save_path)
    print(f"Model saved to: {save_path}")

    # Save config
    config_path = save_path.parent / f"{save_path.stem}_config.json"
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"Config saved to: {config_path}")


def load_model_with_config(model_path):
    """
    Load model dan confignya

    Args:
        model_path: Path ke model file

    Returns:
        (model, config)
    """
    import json

    model_path = Path(model_path)

    # Load model
    model = keras.models.load_model(model_path)

    # Load config if exists
    config_path = model_path.parent / f"{model_path.stem}_config.json"
    config = None
    if config_path.exists():
        with open(config_path, 'r') as f:
            config = json.load(f)

    return model, config


def augment_image(image, augmentation_type='random'):
    """
    Apply augmentation ke image (untuk testing data augmentation)

    Args:
        image: Input image
        augmentation_type: 'random', 'flip', 'rotate', 'brightness', etc.

    Returns:
        Augmented image
    """
    import cv2
    import numpy as np

    img = image.copy()

    if augmentation_type == 'random':
        aug_type = np.random.choice(['flip', 'rotate', 'brightness', 'none'])
    else:
        aug_type = augmentation_type

    if aug_type == 'flip':
        img = cv2.flip(img, 1)  # Horizontal flip

    elif aug_type == 'rotate':
        angle = np.random.randint(-20, 20)
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
        img = cv2.warpAffine(img, M, (w, h))

    elif aug_type == 'brightness':
        factor = np.random.uniform(0.7, 1.3)
        img = np.clip(img * factor, 0, 255).astype(np.uint8)

    return img


def create_dataset_summary(images, labels):
    """
    Create summary statistics untuk dataset

    Args:
        images: Image array
        labels: Label array

    Returns:
        Summary dictionary
    """
    summary = {
        'num_samples': len(images),
        'image_shape': images[0].shape,
        'num_labels': len(LABELS),
        'label_names': LABELS,
        'label_distribution': {}
    }

    # Label distribution
    for i, label_name in enumerate(LABELS):
        count = labels[:, i].sum()
        percentage = (count / len(labels)) * 100
        summary['label_distribution'][label_name] = {
            'count': int(count),
            'percentage': float(percentage)
        }

    return summary


def print_dataset_summary(summary):
    """
    Print dataset summary dengan formatting

    Args:
        summary: Summary dictionary dari create_dataset_summary()
    """
    print("\n" + "="*60)
    print("DATASET SUMMARY")
    print("="*60)
    print(f"Total Samples: {summary['num_samples']}")
    print(f"Image Shape: {summary['image_shape']}")
    print(f"Number of Labels: {summary['num_labels']}")
    print(f"\nLabel Distribution:")

    for label, stats in summary['label_distribution'].items():
        print(f"  {label:20s}: {stats['count']:5d} ({stats['percentage']:5.1f}%)")

    print("="*60 + "\n")

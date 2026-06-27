"""
Prepare real dataset labels for ATM security model.

This script combines:
- CelebA attributes for glasses/hat labels
- Face Mask dataset folders for mask labels

Output:
    data/processed/combined_labels.csv

Usage:
    python scripts/prepare_real_dataset.py
    python scripts/prepare_real_dataset.py --max-celeba 30000 --max-mask 0
"""

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path


SEED = 42
LABELS = ["has_sunglasses", "has_hat", "has_mask"]
SPLIT_MAP = {"0": "train", "1": "val", "2": "test", 0: "train", 1: "val", 2: "test"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
DEFAULT_OUTPUT = PROCESSED_DIR / "combined_labels.csv"


def rel_path(path):
    """Return a portable project-relative path using forward slashes."""
    return path.resolve().relative_to(BASE_DIR.resolve()).as_posix()


def require_path(path, description):
    if not path.exists():
        raise FileNotFoundError(f"{description} tidak ditemukan: {path}")


def to_binary(value):
    """CelebA uses 1 for true and -1 for false."""
    return 1 if str(value).strip() == "1" else 0


def load_celeba(max_rows, seed):
    celeba_dir = RAW_DIR / "celeba"
    images_dir = celeba_dir / "img_align_celeba"
    attr_path = celeba_dir / "list_attr_celeba.csv"
    partition_path = celeba_dir / "list_eval_partition.csv"

    require_path(images_dir, "Folder gambar CelebA")
    require_path(attr_path, "File atribut CelebA")
    require_path(partition_path, "File partition CelebA")

    partitions = {}
    with partition_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            partitions[row["image_id"]] = SPLIT_MAP.get(row["partition"], "train")

    records = []
    with attr_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required_columns = {"image_id", "Eyeglasses", "Wearing_Hat"}
        missing = required_columns - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Kolom CelebA tidak lengkap: {sorted(missing)}")

        for row in reader:
            image_id = row["image_id"]
            image_path = images_dir / image_id
            if not image_path.exists():
                continue

            has_sunglasses = to_binary(row["Eyeglasses"])
            has_hat = to_binary(row["Wearing_Hat"])
            records.append({
                "image_path": rel_path(image_path),
                "source": "celeba",
                "split": partitions.get(image_id, "train"),
                "has_sunglasses": has_sunglasses,
                "has_hat": has_hat,
                "has_mask": 0,
            })

    if max_rows and len(records) > max_rows:
        rng = random.Random(seed)
        positives = [r for r in records if r["has_sunglasses"] or r["has_hat"]]
        negatives = [r for r in records if not r["has_sunglasses"] and not r["has_hat"]]

        if len(positives) >= max_rows:
            records = rng.sample(positives, max_rows)
        else:
            needed_negatives = max_rows - len(positives)
            records = positives + rng.sample(negatives, min(needed_negatives, len(negatives)))

        records.sort(key=lambda r: r["image_path"])

    return records


def list_images(folder):
    require_path(folder, f"Folder {folder.name}")
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def split_mask_images(paths, seed):
    rng = random.Random(seed)
    paths = list(paths)
    rng.shuffle(paths)

    n = len(paths)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)

    split_by_path = {}
    for i, path in enumerate(paths):
        if i < train_end:
            split = "train"
        elif i < val_end:
            split = "val"
        else:
            split = "test"
        split_by_path[path] = split

    return split_by_path


def load_face_mask(max_rows, seed):
    mask_dir = RAW_DIR / "face_mask" / "data"
    with_mask_dir = mask_dir / "with_mask"
    without_mask_dir = mask_dir / "without_mask"

    with_mask = list_images(with_mask_dir)
    without_mask = list_images(without_mask_dir)

    if max_rows:
        rng = random.Random(seed)
        half = max_rows // 2
        with_mask = rng.sample(with_mask, min(len(with_mask), half))
        without_mask = rng.sample(without_mask, min(len(without_mask), max_rows - len(with_mask)))

    split_by_path = split_mask_images(with_mask + without_mask, seed)

    records = []
    for image_path in with_mask:
        records.append({
            "image_path": rel_path(image_path),
            "source": "face_mask",
            "split": split_by_path[image_path],
            "has_sunglasses": 0,
            "has_hat": 0,
            "has_mask": 1,
        })

    for image_path in without_mask:
        records.append({
            "image_path": rel_path(image_path),
            "source": "face_mask",
            "split": split_by_path[image_path],
            "has_sunglasses": 0,
            "has_hat": 0,
            "has_mask": 0,
        })

    records.sort(key=lambda r: r["image_path"])
    return records


def print_summary(records):
    print("\nDataset summary")
    print("=" * 60)
    print(f"Total images: {len(records):,}")

    by_source = Counter(r["source"] for r in records)
    by_split = Counter(r["split"] for r in records)

    print("\nBy source:")
    for key, value in sorted(by_source.items()):
        print(f"  {key:12s}: {value:,}")

    print("\nBy split:")
    for split in ["train", "val", "test"]:
        print(f"  {split:12s}: {by_split[split]:,}")

    print("\nPositive label counts:")
    for label in LABELS:
        count = sum(int(r[label]) for r in records)
        print(f"  {label:16s}: {count:,} ({count / max(len(records), 1) * 100:.2f}%)")

    print("\nPositive label counts by source:")
    grouped = defaultdict(list)
    for record in records:
        grouped[record["source"]].append(record)
    for source, source_records in sorted(grouped.items()):
        print(f"  {source}:")
        for label in LABELS:
            count = sum(int(r[label]) for r in source_records)
            print(f"    {label:16s}: {count:,}")


def write_csv(records, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["image_path", "source", "split", *LABELS]
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare CelebA + Face Mask dataset CSV")
    parser.add_argument(
        "--max-celeba",
        type=int,
        default=30000,
        help="Maximum CelebA rows to include. Use 0 for all CelebA images. Default: 30000",
    )
    parser.add_argument(
        "--max-mask",
        type=int,
        default=0,
        help="Maximum Face Mask rows to include. Use 0 for all mask images. Default: 0",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output CSV path. Default: data/processed/combined_labels.csv",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed. Default: 42")
    return parser.parse_args()


def main():
    args = parse_args()

    print("Preparing real dataset...")
    print(f"Base dir: {BASE_DIR}")

    celeba_records = load_celeba(args.max_celeba, args.seed)
    mask_records = load_face_mask(args.max_mask, args.seed)
    records = celeba_records + mask_records

    if not records:
        raise RuntimeError("Tidak ada data yang berhasil dikumpulkan.")

    write_csv(records, args.output)
    print_summary(records)
    print("=" * 60)
    print(f"Saved: {args.output}")
    print("\nCatatan: CelebA memakai label 'Eyeglasses' sebagai proxy untuk kacamata/kacamata hitam.")


if __name__ == "__main__":
    main()

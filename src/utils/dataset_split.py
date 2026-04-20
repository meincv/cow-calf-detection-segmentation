"""
dataset_split.py
────────────────
Split extracted frames into train / val / test sets and write
corresponding file-lists that YOLO and SAM 2 training scripts consume.

Usage:
    python src/utils/dataset_split.py \\
        --frames_dir  data/frames \\
        --labels_dir  data/annotations/detection \\
        --output_dir  data/splits \\
        --train 0.70 --val 0.20 --test 0.10 \\
        --seed 42

Outputs (in output_dir):
    train.txt  —  absolute paths to training images
    val.txt    —  absolute paths to validation images
    test.txt   —  absolute paths to test images

Also copies images into YOLO-compatible tree:
    data/frames/train/<images>
    data/frames/val/<images>
    data/frames/test/<images>
"""

import argparse
import random
import shutil
import sys
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def gather_images(frames_dir: Path) -> list[Path]:
    """Recursively collect all image files under frames_dir."""
    images = sorted(
        [p for p in frames_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
    )
    return images


def write_split_file(paths: list[Path], out_file: Path) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        for p in paths:
            f.write(str(p.resolve()) + "\n")
    print(f"  Written: {out_file}  ({len(paths)} images)")


def copy_to_yolo_tree(
    images: list[Path],
    split_name: str,
    frames_dir: Path,
    labels_dir: Path,
) -> None:
    """
    Copy images (and matching .txt label files) into
    data/frames/<split>/ for YOLO training.
    """
    dest_img = frames_dir / split_name
    dest_lbl = labels_dir / split_name
    dest_img.mkdir(parents=True, exist_ok=True)
    dest_lbl.mkdir(parents=True, exist_ok=True)

    copied_img = 0
    copied_lbl = 0

    for img_path in images:
        # Copy image
        shutil.copy2(img_path, dest_img / img_path.name)
        copied_img += 1

        # Copy matching label if it exists
        lbl_path = labels_dir / (img_path.stem + ".txt")
        if lbl_path.exists():
            shutil.copy2(lbl_path, dest_lbl / lbl_path.name)
            copied_lbl += 1

    print(
        f"  [{split_name}] {copied_img} images copied "
        f"({copied_lbl} matching labels found)"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Split annotated frames into train/val/test sets."
    )
    parser.add_argument(
        "--frames_dir",
        type=Path,
        default=Path("data/frames"),
        help="Directory containing extracted frames.",
    )
    parser.add_argument(
        "--labels_dir",
        type=Path,
        default=Path("data/annotations/detection"),
        help="Directory containing YOLO-format .txt label files.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data/splits"),
        help="Where to write train/val/test .txt file lists.",
    )
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--val",   type=float, default=0.20)
    parser.add_argument("--test",  type=float, default=0.10)
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility."
    )
    parser.add_argument(
        "--no_copy",
        action="store_true",
        help="Skip copying files into YOLO split tree (just write .txt lists).",
    )
    args = parser.parse_args()

    # ── Validate ratios ────────────────────────────────────────────────────────
    total = args.train + args.val + args.test
    if abs(total - 1.0) > 1e-6:
        print(f"[ERROR] train+val+test must sum to 1.0, got {total:.4f}", file=sys.stderr)
        sys.exit(1)

    # ── Gather images ──────────────────────────────────────────────────────────
    # Only look at flat images (skip split sub-folders if they already exist)
    excluded = {"train", "val", "test"}
    all_images = [
        p for p in gather_images(args.frames_dir)
        if not any(part in excluded for part in p.parts)
    ]

    if not all_images:
        print(f"[ERROR] No images found in {args.frames_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"\n{'─' * 60}")
    print(f"  Found {len(all_images)} images")

    # ── Shuffle & split ────────────────────────────────────────────────────────
    random.seed(args.seed)
    random.shuffle(all_images)

    n_train = round(len(all_images) * args.train)
    n_val   = round(len(all_images) * args.val)

    train_imgs = all_images[:n_train]
    val_imgs   = all_images[n_train : n_train + n_val]
    test_imgs  = all_images[n_train + n_val:]

    print(f"  Split (seed={args.seed}): "
          f"train={len(train_imgs)} | val={len(val_imgs)} | test={len(test_imgs)}")
    print(f"{'─' * 60}")

    # ── Write .txt file lists ──────────────────────────────────────────────────
    write_split_file(train_imgs, args.output_dir / "train.txt")
    write_split_file(val_imgs,   args.output_dir / "val.txt")
    write_split_file(test_imgs,  args.output_dir / "test.txt")

    # ── Copy into YOLO directory tree ──────────────────────────────────────────
    if not args.no_copy:
        print(f"\n  Copying files into YOLO split tree...")
        copy_to_yolo_tree(train_imgs, "train", args.frames_dir, args.labels_dir)
        copy_to_yolo_tree(val_imgs,   "val",   args.frames_dir, args.labels_dir)
        copy_to_yolo_tree(test_imgs,  "test",  args.frames_dir, args.labels_dir)

    print(f"\n  ✅ Dataset split complete.")
    print(f"  Update configs/yolo_config.yaml if paths differ.\n")


if __name__ == "__main__":
    main()

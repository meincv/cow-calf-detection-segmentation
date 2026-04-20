"""
visualize.py
────────────
Helpers for visualising detection boxes, segmentation masks,
and evaluation metric plots.

Import in notebooks or call stand-alone:
    python src/utils/visualize.py --image path/to/img.jpg --label path/to/label.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


# ── Colour palette (BGR for OpenCV) ───────────────────────────────────────────
PALETTE = [
    (0, 165, 255),   # orange
    (0, 255, 0),     # green
    (255, 0, 0),     # blue
    (0, 0, 255),     # red
    (255, 255, 0),   # cyan
    (255, 0, 255),   # magenta
]


# ─────────────────────────────────────────────────────────────────────────────
#  Detection helpers
# ─────────────────────────────────────────────────────────────────────────────

def draw_yolo_boxes(
    image: np.ndarray,
    label_path: Path,
    class_names: list[str] | None = None,
    color: tuple[int, int, int] = (0, 165, 255),
    thickness: int = 2,
) -> np.ndarray:
    """
    Draw YOLO-format bounding boxes on an image (in-place copy).

    YOLO label format per line:
        class_id  cx  cy  w  h   (all normalised 0–1)
    """
    img = image.copy()
    h, w = img.shape[:2]

    if not Path(label_path).exists():
        return img

    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:5])

            x1 = int((cx - bw / 2) * w)
            y1 = int((cy - bh / 2) * h)
            x2 = int((cx + bw / 2) * w)
            y2 = int((cy + bh / 2) * h)

            c = PALETTE[cls_id % len(PALETTE)]
            cv2.rectangle(img, (x1, y1), (x2, y2), c, thickness)

            label = class_names[cls_id] if class_names else str(cls_id)
            cv2.putText(
                img, label, (x1, max(y1 - 6, 0)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2
            )
    return img


def show_detection_grid(
    image_paths: list[Path],
    label_paths: list[Path],
    class_names: list[str] | None = None,
    ncols: int = 4,
    figsize_per_cell: tuple[float, float] = (4.0, 3.0),
    title: str = "Detection Samples",
) -> None:
    """Show a grid of images with their bounding boxes."""
    n = len(image_paths)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(figsize_per_cell[0] * ncols, figsize_per_cell[1] * nrows),
    )
    axes = np.array(axes).flatten()

    for i, (img_path, lbl_path) in enumerate(zip(image_paths, label_paths)):
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = draw_yolo_boxes(
            cv2.cvtColor(img, cv2.COLOR_RGB2BGR), lbl_path, class_names
        )
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        axes[i].imshow(img)
        axes[i].set_title(img_path.name, fontsize=8)
        axes[i].axis("off")

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
#  Segmentation helpers
# ─────────────────────────────────────────────────────────────────────────────

def overlay_masks(
    image: np.ndarray,
    masks: list[np.ndarray],
    alpha: float = 0.45,
    colors: list[tuple[int, int, int]] | None = None,
) -> np.ndarray:
    """
    Overlay binary segmentation masks on an image.

    Args:
        image: BGR image (H, W, 3).
        masks: List of binary masks, each shape (H, W) bool/uint8.
        alpha: Blending factor for mask colour.
        colors: Optional list of BGR colours per mask.

    Returns:
        Image with masks overlaid.
    """
    out = image.copy().astype(np.float32)
    for i, mask in enumerate(masks):
        color = (colors[i] if colors else PALETTE[i % len(PALETTE)])
        color_layer = np.zeros_like(out)
        color_layer[:] = color  # broadcast
        mask_bool = mask.astype(bool)
        out[mask_bool] = out[mask_bool] * (1 - alpha) + color_layer[mask_bool] * alpha
    return out.astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
#  Metric plot helpers
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(
    results_csv: Path,
    save_path: Path | None = None,
) -> None:
    """
    Plot YOLOv11 training curves from the results.csv written by Ultralytics.

    Args:
        results_csv: Path to runs/detect/<exp>/results.csv
        save_path:   If provided, save the figure to this path.
    """
    import pandas as pd

    df = pd.read_csv(results_csv)
    df.columns = df.columns.str.strip()

    metric_groups = {
        "Loss": ["train/box_loss", "train/cls_loss", "val/box_loss", "val/cls_loss"],
        "mAP":  ["metrics/mAP50(B)", "metrics/mAP50-95(B)"],
        "P/R":  ["metrics/precision(B)", "metrics/recall(B)"],
    }

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("YOLOv11 Training Curves", fontsize=16, fontweight="bold")

    for ax, (group_name, cols) in zip(axes, metric_groups.items()):
        for col in cols:
            if col in df.columns:
                ax.plot(df["epoch"], df[col], label=col.split("/")[-1])
        ax.set_title(group_name)
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved training curves → {save_path}")
    plt.show()


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    save_path: Path | None = None,
    title: str = "Confusion Matrix",
) -> None:
    """Plot a normalised confusion matrix."""
    import seaborn as sns

    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved confusion matrix → {save_path}")
    plt.show()


def plot_pr_curve(
    precision: list[float],
    recall: list[float],
    ap: float,
    save_path: Path | None = None,
    title: str = "Precision–Recall Curve",
) -> None:
    """Plot a precision-recall curve."""
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall, precision, lw=2, color="steelblue", label=f"AP@50 = {ap:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved PR curve → {save_path}")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
#  CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Visualise a single annotated image.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--label", type=Path, required=True,
                        help="YOLO-format .txt label file.")
    parser.add_argument("--class_names", nargs="+", default=["cow"])
    args = parser.parse_args()

    img = cv2.imread(str(args.image))
    if img is None:
        print(f"[ERROR] Cannot read image: {args.image}")
        return

    img_boxes = draw_yolo_boxes(img, args.label, args.class_names)
    img_rgb = cv2.cvtColor(img_boxes, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(10, 7))
    plt.imshow(img_rgb)
    plt.title(args.image.name)
    plt.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

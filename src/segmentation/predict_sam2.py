"""
predict_sam2.py
───────────────
Run SAM 2 inference on images using point or bounding-box prompts.

Two prompt modes:
  1. --prompt_mode  point   — click a point on each cow
  2. --prompt_mode  box     — use YOLO detection boxes as prompts (best for automation)

Usage:
    # Point-prompt (interactive — specify a centre point)
    python src/segmentation/predict_sam2.py \\
        --checkpoint results/segmentation/best_sam2.pth \\
        --config     configs/sam2_config.yaml \\
        --image      data/frames/test/frame_000050.jpg \\
        --prompt_mode point \\
        --points     320,240  500,300

    # Box-prompt (automated — provide YOLO detections)
    python src/segmentation/predict_sam2.py \\
        --checkpoint  results/segmentation/best_sam2.pth \\
        --config      configs/sam2_config.yaml \\
        --image       data/frames/test/frame_000050.jpg \\
        --yolo_weights results/detection/cow_yolo11/weights/best.pt \\
        --prompt_mode box
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

try:
    import yaml
    from PIL import Image
except ImportError:
    print("[ERROR] Missing packages. Run: pip install pyyaml pillow", file=sys.stderr)
    sys.exit(1)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.segmentation.train_sam2 import load_sam2_model


MASK_COLORS = [
    [255, 140, 0],   # orange
    [0, 200, 50],    # green
    [50, 150, 255],  # blue
    [220, 50, 50],   # red
    [180, 50, 220],  # purple
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SAM 2 cow segmentation inference.")
    parser.add_argument("--checkpoint",   type=Path, required=True)
    parser.add_argument("--config",       type=Path, default=Path("configs/sam2_config.yaml"))
    parser.add_argument("--image",        type=Path, required=True)
    parser.add_argument(
        "--prompt_mode", type=str, default="box",
        choices=["point", "box"],
        help="Use point prompts or YOLO bounding boxes as prompts."
    )
    parser.add_argument(
        "--points", nargs="+", default=[],
        help="Point prompts as 'x,y' pairs (e.g. --points 320,240 500,300)."
    )
    parser.add_argument(
        "--yolo_weights", type=Path, default=None,
        help="YOLO weights for automatic box-prompts (--prompt_mode box)."
    )
    parser.add_argument("--conf",   type=float, default=0.25)
    parser.add_argument("--device", type=str,   default="cuda:0")
    parser.add_argument(
        "--save_dir", type=Path, default=Path("results/segmentation/predictions")
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def overlay_masks_on_image(
    image: np.ndarray,
    masks: list[np.ndarray],
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend binary masks onto image with distinct colours."""
    out = image.copy().astype(np.float32)
    for i, mask in enumerate(masks):
        color = np.array(MASK_COLORS[i % len(MASK_COLORS)], dtype=np.float32)
        m = mask.astype(bool)
        out[m] = out[m] * (1 - alpha) + color * alpha
        # Draw contour
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(out.astype(np.uint8), contours, -1,
                         tuple(MASK_COLORS[i % len(MASK_COLORS)]), 2)
    return out.astype(np.uint8)


def get_yolo_boxes(
    image_path: Path, yolo_weights: Path, conf: float, device: str
) -> list[list[float]]:
    """Run YOLO and return bounding boxes as [x1, y1, x2, y2] (pixel coords)."""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] ultralytics not installed.", file=sys.stderr)
        sys.exit(1)

    model = YOLO(str(yolo_weights))
    results = model.predict(str(image_path), conf=conf, device=device, verbose=False)
    boxes = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
            boxes.append([x1, y1, x2, y2])
    return boxes


def predict_with_sam2(
    model: torch.nn.Module,
    image: np.ndarray,
    point_coords: np.ndarray | None,
    point_labels: np.ndarray | None,
    boxes: np.ndarray | None,
    device: torch.device,
    image_size: int = 1024,
) -> list[np.ndarray]:
    """
    Run SAM 2 inference for one image.

    Returns a list of binary masks (one per instance).
    """
    try:
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError:
        print(
            "[ERROR] SAM 2 not installed.\n"
            "  pip install git+https://github.com/facebookresearch/sam2.git",
            file=sys.stderr,
        )
        sys.exit(1)

    predictor = SAM2ImagePredictor(model)
    predictor.set_image(image)

    all_masks = []

    if boxes is not None:
        # One mask per bounding box
        for box in boxes:
            masks, scores, _ = predictor.predict(
                point_coords=None,
                point_labels=None,
                box=np.array(box),
                multimask_output=False,
            )
            best = masks[np.argmax(scores)]
            all_masks.append(best.astype(np.uint8))

    elif point_coords is not None:
        # One mask per point (or all points together)
        for pt in point_coords:
            masks, scores, _ = predictor.predict(
                point_coords=pt[np.newaxis],
                point_labels=np.array([1]),
                box=None,
                multimask_output=False,
            )
            best = masks[np.argmax(scores)]
            all_masks.append(best.astype(np.uint8))

    return all_masks


def main():
    args = parse_args()

    if not args.image.exists():
        print(f"[ERROR] Image not found: {args.image}", file=sys.stderr)
        sys.exit(1)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    image_size = cfg["data"]["image_size"]

    # ── Load model ─────────────────────────────────────────────────────────────
    model = load_sam2_model(
        cfg["model"]["checkpoint"], cfg["model"]["config"], str(device)
    )
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model = model.to(device).eval()

    # ── Load image ─────────────────────────────────────────────────────────────
    image_bgr = cv2.imread(str(args.image))
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    # ── Build prompts ──────────────────────────────────────────────────────────
    point_coords = None
    point_labels = None
    boxes = None

    if args.prompt_mode == "point":
        if not args.points:
            print("[ERROR] --points required when --prompt_mode=point", file=sys.stderr)
            sys.exit(1)
        point_coords = np.array(
            [[float(v) for v in pt.split(",")] for pt in args.points],
            dtype=np.float32,
        )
        point_labels = np.ones(len(point_coords), dtype=np.int32)

    elif args.prompt_mode == "box":
        if args.yolo_weights is None:
            print("[ERROR] --yolo_weights required when --prompt_mode=box", file=sys.stderr)
            sys.exit(1)
        print(f"  Running YOLO to generate box prompts...")
        boxes = get_yolo_boxes(args.image, args.yolo_weights, args.conf, args.device)
        print(f"  YOLO detected {len(boxes)} cow(s)")

    # ── SAM 2 inference ────────────────────────────────────────────────────────
    print(f"  Running SAM 2 segmentation...")
    masks = predict_with_sam2(
        model=model,
        image=image_rgb,
        point_coords=point_coords,
        point_labels=point_labels,
        boxes=np.array(boxes) if boxes else None,
        device=device,
        image_size=image_size,
    )
    print(f"  Generated {len(masks)} mask(s)")

    # ── Overlay and save ───────────────────────────────────────────────────────
    result_image = overlay_masks_on_image(image_rgb, masks)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.save_dir / f"{args.image.stem}_seg.jpg"
    cv2.imwrite(str(out_path), cv2.cvtColor(result_image, cv2.COLOR_RGB2BGR))
    print(f"  ✅ Result saved → {out_path}")

    if args.show:
        plt.figure(figsize=(12, 7))
        plt.imshow(result_image)
        plt.title(f"SAM 2 — {len(masks)} cow(s) segmented")
        plt.axis("off")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()

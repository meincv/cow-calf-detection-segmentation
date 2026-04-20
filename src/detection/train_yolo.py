"""
train_yolo.py
─────────────
Fine-tune YOLOv11 on the cow detection dataset.

Usage:
    python src/detection/train_yolo.py \\
        --config  configs/yolo_config.yaml \\
        --model   yolo11m.pt \\
        --epochs  100 \\
        --imgsz   640 \\
        --batch   16 \\
        --device  0          # GPU id, or 'cpu'

After training, the best weights are saved to:
    results/detection/weights/best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# ── Sanity-check that ultralytics is installed ─────────────────────────────
try:
    from ultralytics import YOLO
except ImportError:
    print(
        "[ERROR] ultralytics is not installed.\n"
        "  Install with: pip install ultralytics",
        file=sys.stderr,
    )
    sys.exit(1)


# ─── Available YOLOv11 model variants ─────────────────────────────────────────
YOLO11_MODELS = {
    "nano":   "yolo11n.pt",   #  ~2.6M params  – fastest, lowest accuracy
    "small":  "yolo11s.pt",   #  ~9.4M params
    "medium": "yolo11m.pt",   # ~20.1M params  – good default
    "large":  "yolo11l.pt",   # ~25.3M params
    "xlarge": "yolo11x.pt",   # ~56.9M params  – highest accuracy
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLOv11 for cow detection."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/yolo_config.yaml"),
        help="Path to the dataset YAML config.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11m.pt",
        help=(
            "YOLOv11 model to fine-tune. "
            "Either a shorthand (nano/small/medium/large/xlarge) "
            "or a direct .pt filename."
        ),
    )
    parser.add_argument("--epochs",  type=int,   default=100)
    parser.add_argument("--imgsz",   type=int,   default=640)
    parser.add_argument("--batch",   type=int,   default=16,
                        help="Batch size (-1 = auto-batch).")
    parser.add_argument("--device",  type=str,   default="0",
                        help="Device: GPU id (e.g. '0') or 'cpu'.")
    parser.add_argument("--workers", type=int,   default=8)
    parser.add_argument(
        "--save_dir",
        type=Path,
        default=Path("results/detection"),
        help="Where to save weights and logs.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="cow_yolo11",
        help="Experiment name (sub-folder inside save_dir).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=20,
        help="Early stopping patience (0 = disabled).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the last checkpoint.",
    )
    return parser.parse_args()


def resolve_model(model_arg: str) -> str:
    """Resolve shorthand (e.g. 'medium') to filename (e.g. 'yolo11m.pt')."""
    if model_arg in YOLO11_MODELS:
        return YOLO11_MODELS[model_arg]
    return model_arg


def main():
    args = parse_args()

    model_name = resolve_model(args.model)
    print(f"\n{'═' * 60}")
    print(f"  🐄 Cow Detection — YOLOv11 Fine-Tuning")
    print(f"{'─' * 60}")
    print(f"  Model:    {model_name}")
    print(f"  Config:   {args.config}")
    print(f"  Epochs:   {args.epochs}")
    print(f"  Img size: {args.imgsz}px")
    print(f"  Batch:    {args.batch}")
    print(f"  Device:   {args.device}")
    print(f"  Save dir: {args.save_dir}")
    print(f"{'═' * 60}\n")

    # ── Load model (downloads pre-trained weights automatically) ───────────────
    model = YOLO(model_name)

    # ── Train ──────────────────────────────────────────────────────────────────
    results = model.train(
        data=str(args.config),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(args.save_dir),
        name=args.name,
        exist_ok=True,
        patience=args.patience,
        resume=args.resume,
        # ── Augmentation (mirrors configs/yolo_config.yaml for transparency) ───
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        # ── Optimiser & Scheduler ──────────────────────────────────────────────
        optimizer="AdamW",
        lr0=1e-3,
        lrf=0.01,
        weight_decay=5e-4,
        warmup_epochs=3,
        # ── Output ────────────────────────────────────────────────────────────
        save=True,
        save_period=10,   # save checkpoint every 10 epochs
        plots=True,
        verbose=True,
    )

    print(f"\n{'═' * 60}")
    print(f"  ✅ Training complete!")
    best_weights = Path(args.save_dir) / args.name / "weights" / "best.pt"
    print(f"  Best weights: {best_weights}")
    print(f"\n  Next step → evaluate:")
    print(f"    python src/detection/evaluate_yolo.py --weights {best_weights}")
    print(f"{'═' * 60}\n")

    return results


if __name__ == "__main__":
    main()

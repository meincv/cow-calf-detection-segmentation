"""
predict_yolo.py
───────────────
Run YOLOv11 inference on images, video, or a directory.

Usage:
    # Single image
    python src/detection/predict_yolo.py \\
        --weights results/detection/cow_yolo11/weights/best.pt \\
        --source  data/frames/topview_barn1/frame_000050.jpg

    # Directory of images
    python src/detection/predict_yolo.py \\
        --weights results/detection/cow_yolo11/weights/best.pt \\
        --source  data/frames/test/

    # Video file
    python src/detection/predict_yolo.py \\
        --weights results/detection/cow_yolo11/weights/best.pt \\
        --source  data/raw/videos/topview_barn1.mp4 \\
        --save_video
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError:
    print("[ERROR] ultralytics not installed. Run: pip install ultralytics", file=sys.stderr)
    sys.exit(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLOv11 cow detection inference.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--source",  type=str,  required=True,
                        help="Image path, directory, or video file.")
    parser.add_argument("--conf",    type=float, default=0.25,
                        help="Confidence threshold (0–1).")
    parser.add_argument("--iou",     type=float, default=0.45,
                        help="IoU threshold for NMS.")
    parser.add_argument("--imgsz",   type=int,   default=640)
    parser.add_argument("--device",  type=str,   default="0")
    parser.add_argument(
        "--save_dir", type=Path, default=Path("results/detection/predictions"),
        help="Directory to save annotated output images / video."
    )
    parser.add_argument(
        "--save_video", action="store_true",
        help="Save annotated video output (for video source)."
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Display predictions in a window (requires a display)."
    )
    parser.add_argument(
        "--count", action="store_true",
        help="Print cow count per image/frame."
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not args.weights.exists():
        print(f"[ERROR] Weights not found: {args.weights}", file=sys.stderr)
        sys.exit(1)

    print(f"\n{'═' * 60}")
    print(f"  🐄 YOLOv11 Cow Detection — Inference")
    print(f"{'─' * 60}")
    print(f"  Source:  {args.source}")
    print(f"  Weights: {args.weights}")
    print(f"  Conf:    {args.conf}  |  IoU: {args.iou}")
    print(f"{'═' * 60}\n")

    model = YOLO(str(args.weights))

    results = model.predict(
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        save=True,
        save_txt=True,          # Save predictions as YOLO .txt
        save_conf=True,         # Include confidence in .txt
        project=str(args.save_dir.parent),
        name=args.save_dir.name,
        exist_ok=True,
        show=args.show,
        verbose=True,
    )

    # ── Count cows per frame ───────────────────────────────────────────────────
    if args.count:
        print(f"\n  Cow counts per frame:")
        print(f"  {'Frame':<40} {'Count':>6}")
        print(f"  {'─' * 48}")
        total = 0
        for r in results:
            n = len(r.boxes)
            name = Path(r.path).name if r.path else "?"
            print(f"  {name:<40} {n:>6}")
            total += n
        avg = total / len(results) if results else 0
        print(f"  {'─' * 48}")
        print(f"  {'Total detections:':<40} {total:>6}")
        print(f"  {'Average per frame:':<40} {avg:>6.1f}")

    print(f"\n  ✅ Predictions saved to: {args.save_dir}\n")


if __name__ == "__main__":
    main()

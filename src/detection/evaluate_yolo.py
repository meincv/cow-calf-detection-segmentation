"""
evaluate_yolo.py
────────────────
Evaluate a fine-tuned YOLOv11 model on the test set.

Computes and saves:
  • mAP@50, mAP@50-95
  • Precision, Recall, F1
  • Confusion matrix
  • Precision-Recall curve
  • Per-class metrics table (CSV)

Usage:
    python src/detection/evaluate_yolo.py \\
        --weights results/detection/cow_yolo11/weights/best.pt \\
        --config  configs/yolo_config.yaml \\
        --split   test \\
        --imgsz   640 \\
        --device  0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    print("[ERROR] ultralytics not installed. Run: pip install ultralytics", file=sys.stderr)
    sys.exit(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned YOLOv11.")
    parser.add_argument("--weights",  type=Path, required=True,
                        help="Path to best.pt checkpoint.")
    parser.add_argument("--config",   type=Path, default=Path("configs/yolo_config.yaml"))
    parser.add_argument("--split",    type=str,  default="test",
                        choices=["val", "test"])
    parser.add_argument("--imgsz",    type=int,  default=640)
    parser.add_argument("--batch",    type=int,  default=16)
    parser.add_argument("--device",   type=str,  default="0")
    parser.add_argument("--conf",     type=float,default=0.25,
                        help="Confidence threshold for predictions.")
    parser.add_argument("--iou",      type=float,default=0.45,
                        help="IoU threshold for NMS.")
    parser.add_argument(
        "--save_dir", type=Path, default=Path("results/detection"),
        help="Where to save metric outputs and plots."
    )
    return parser.parse_args()


def save_metrics_json(metrics: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Metrics saved → {path}")


def print_metrics_table(metrics: dict) -> None:
    print(f"\n{'─' * 50}")
    print(f"  {'Metric':<25} {'Value':>10}")
    print(f"{'─' * 50}")
    for k, v in metrics.items():
        print(f"  {k:<25} {v:>10.4f}")
    print(f"{'─' * 50}\n")


def main():
    args = parse_args()

    if not args.weights.exists():
        print(f"[ERROR] Weights not found: {args.weights}", file=sys.stderr)
        sys.exit(1)

    print(f"\n{'═' * 60}")
    print(f"  🐄 YOLOv11 Evaluation — {args.split} split")
    print(f"{'─' * 60}")
    print(f"  Weights: {args.weights}")
    print(f"{'═' * 60}\n")

    model = YOLO(str(args.weights))

    # ── Run validation on the specified split ──────────────────────────────────
    val_results = model.val(
        data=str(args.config),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        plots=True,                          # saves confusion matrix + PR curves
        save_json=True,                      # COCO-style JSON predictions
        project=str(args.save_dir),
        name=f"eval_{args.split}",
        exist_ok=True,
        verbose=True,
    )

    # ── Extract scalar metrics ────────────────────────────────────────────────
    metrics = {
        "mAP50":        float(val_results.box.map50),
        "mAP50_95":     float(val_results.box.map),
        "precision":    float(val_results.box.mp),
        "recall":       float(val_results.box.mr),
        "f1":           float(2 * val_results.box.mp * val_results.box.mr
                              / (val_results.box.mp + val_results.box.mr + 1e-8)),
    }

    print_metrics_table(metrics)

    # ── Save summary JSON ──────────────────────────────────────────────────────
    save_dir = args.save_dir / f"eval_{args.split}"
    save_metrics_json(metrics, save_dir / "metrics_summary.json")

    # ── Save a human-readable text summary ────────────────────────────────────
    summary_path = save_dir / "metrics_summary.txt"
    with open(summary_path, "w") as f:
        f.write(f"YOLOv11 Evaluation — {args.split} split\n")
        f.write(f"Weights: {args.weights}\n\n")
        for k, v in metrics.items():
            f.write(f"{k:<25} {v:.4f}\n")
    print(f"  Summary saved → {summary_path}")

    # ── Plot bar chart of key metrics ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 4))
    bar_metrics = {
        "mAP@50":   metrics["mAP50"],
        "mAP@50-95":metrics["mAP50_95"],
        "Precision":metrics["precision"],
        "Recall":   metrics["recall"],
        "F1":       metrics["f1"],
    }
    bars = ax.bar(
        bar_metrics.keys(),
        bar_metrics.values(),
        color=["#2196F3", "#4CAF50", "#FF9800", "#F44336", "#9C27B0"],
        edgecolor="white",
    )
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("YOLOv11 Detection Metrics")
    ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, bar_metrics.values()):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    chart_path = save_dir / "metrics_bar_chart.png"
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  Bar chart saved → {chart_path}")

    print(f"\n  ✅ Evaluation complete. All outputs in: {save_dir}\n")


if __name__ == "__main__":
    main()

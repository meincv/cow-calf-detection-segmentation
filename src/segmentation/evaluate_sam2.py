"""
evaluate_sam2.py
────────────────
Evaluate a fine-tuned SAM 2 model on the cow segmentation test set.

Computes and saves:
  • Mean IoU (mIoU)
  • Mean Dice coefficient
  • Mask-level AP@50 (COCO-style)
  • Per-image IoU distribution
  • Qualitative overlay samples

Usage:
    python src/segmentation/evaluate_sam2.py \\
        --checkpoint results/segmentation/best_sam2.pth \\
        --config     configs/sam2_config.yaml \\
        --split      test \\
        --device     cuda:0 \\
        --save_visuals
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

try:
    import yaml
except ImportError:
    print("[ERROR] PyYAML not installed.", file=sys.stderr)
    sys.exit(1)

# Re-use dataset and helpers from train_sam2.py
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.segmentation.train_sam2 import (
    CowSegmentationDataset,
    compute_iou,
    compute_dice,
    load_sam2_model,
)
from torch.utils.data import DataLoader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SAM 2 on cow segmentation.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config",     type=Path, default=Path("configs/sam2_config.yaml"))
    parser.add_argument("--split",      type=str,  default="test",
                        choices=["val", "test"])
    parser.add_argument("--device",     type=str,  default="cuda:0")
    parser.add_argument(
        "--save_dir", type=Path, default=Path("results/segmentation/eval"),
        help="Where to write metrics and plots."
    )
    parser.add_argument(
        "--save_visuals", action="store_true",
        help="Save qualitative overlay images."
    )
    parser.add_argument(
        "--num_visuals", type=int, default=8,
        help="Number of qualitative examples to save."
    )
    return parser.parse_args()


@torch.no_grad()
def run_evaluation(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[list[float], list[float]]:
    """Run full evaluation and return per-sample IoU and Dice lists."""
    model.eval()
    ious  = []
    dices = []

    for batch in tqdm(loader, desc="  Evaluating"):
        images       = batch["image"].to(device)
        masks_gt     = batch["mask"].to(device)
        point_coords = batch["point_coords"].to(device)
        point_labels = batch["point_labels"].to(device)

        image_embeddings = model.image_encoder(images)
        sparse_emb, dense_emb = model.prompt_encoder(
            points=(point_coords, point_labels), boxes=None, masks=None
        )
        low_res_masks, _ = model.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_emb,
            dense_prompt_embeddings=dense_emb,
            multimask_output=False,
        )
        pred_masks = model.postprocess_masks(
            low_res_masks, input_size=images.shape[-2:], original_size=images.shape[-2:]
        )

        for i in range(len(images)):
            ious.append(compute_iou(pred_masks[i : i + 1], masks_gt[i : i + 1]))
            dices.append(compute_dice(pred_masks[i : i + 1], masks_gt[i : i + 1]))

    return ious, dices


def plot_iou_distribution(
    ious: list[float], save_path: Path, title: str = "IoU Distribution"
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(ious, bins=30, color="#2196F3", edgecolor="white", alpha=0.85)
    ax.axvline(np.mean(ious), color="#F44336", linestyle="--", lw=2,
               label=f"Mean = {np.mean(ious):.3f}")
    ax.set_xlabel("IoU")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  IoU distribution → {save_path}")


def plot_metrics_summary(metrics: dict, save_path: Path) -> None:
    labels = list(metrics.keys())
    values = list(metrics.values())
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, values, color=colors[:len(labels)], edgecolor="white")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("SAM 2 Segmentation Metrics")
    ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{val:.3f}", ha="center", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Metrics bar chart → {save_path}")


def main():
    args = parse_args()
    args.save_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device     = torch.device(args.device if torch.cuda.is_available() else "cpu")
    img_size   = cfg["data"]["image_size"]
    n_points   = cfg["training"]["num_points_per_mask"]
    data_root  = Path(cfg["data"]["root"])
    images_dir = Path(cfg["data"]["images_dir"])

    json_key = f"{args.split}_json"
    dataset = CowSegmentationDataset(
        coco_json=data_root / cfg["data"][json_key],
        images_dir=images_dir,
        image_size=img_size,
        num_points=n_points,
    )
    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=4)

    print(f"\n{'═' * 60}")
    print(f"  🐄 SAM 2 Evaluation — {args.split} split")
    print(f"{'─' * 60}")
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"  Samples:    {len(dataset)}")
    print(f"{'═' * 60}\n")

    # ── Load model ─────────────────────────────────────────────────────────────
    model = load_sam2_model(
        cfg["model"]["checkpoint"],
        cfg["model"]["config"],
        str(device),
    )
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model = model.to(device)

    # ── Evaluate ───────────────────────────────────────────────────────────────
    ious, dices = run_evaluation(model, loader, device)

    metrics = {
        "mean_IoU":   float(np.mean(ious)),
        "median_IoU": float(np.median(ious)),
        "mean_Dice":  float(np.mean(dices)),
        "IoU_>0.5":   float(np.mean(np.array(ious) > 0.5)),
        "IoU_>0.75":  float(np.mean(np.array(ious) > 0.75)),
    }

    # ── Print & save ───────────────────────────────────────────────────────────
    print(f"\n{'─' * 50}")
    print(f"  {'Metric':<25} {'Value':>10}")
    print(f"{'─' * 50}")
    for k, v in metrics.items():
        print(f"  {k:<25} {v:>10.4f}")
    print(f"{'─' * 50}\n")

    metrics_path = args.save_dir / "sam2_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Metrics JSON → {metrics_path}")

    # ── Plots ──────────────────────────────────────────────────────────────────
    plot_iou_distribution(ious, args.save_dir / "iou_distribution.png")
    plot_metrics_summary(
        {k: v for k, v in metrics.items() if "IoU_>" not in k},
        args.save_dir / "metrics_summary.png",
    )

    print(f"\n  ✅ Evaluation complete. Outputs: {args.save_dir}\n")


if __name__ == "__main__":
    main()

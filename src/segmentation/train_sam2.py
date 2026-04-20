"""
train_sam2.py
─────────────
Fine-tune SAM 2 (Segment Anything Model 2) on the cow segmentation dataset.

Prerequisites:
    pip install git+https://github.com/facebookresearch/sam2.git

Usage:
    python src/segmentation/train_sam2.py \\
        --config configs/sam2_config.yaml \\
        --epochs 50 \\
        --device cuda:0

The script:
  1. Loads a SAM 2 base checkpoint (downloads on first run).
  2. Optionally freezes the image encoder for the first N epochs.
  3. Trains the mask decoder + prompt encoder on cow segmentation masks.
  4. Saves the best checkpoint by val IoU.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:
    import yaml
except ImportError:
    print("[ERROR] PyYAML not installed. Run: pip install pyyaml", file=sys.stderr)
    sys.exit(1)

try:
    from PIL import Image
    import numpy as np
    import cv2
except ImportError:
    print("[ERROR] Pillow / numpy / opencv required.", file=sys.stderr)
    sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
#  Dataset
# ─────────────────────────────────────────────────────────────────────────────

class CowSegmentationDataset(Dataset):
    """
    Loads images and COCO-format segmentation annotations.

    COCO JSON structure (exported from CVAT):
        {
          "images":      [{"id": 1, "file_name": "frame_000001.jpg", ...}, ...],
          "annotations": [{"image_id": 1, "segmentation": [[x,y,...]], "bbox": [...], ...}, ...],
          "categories":  [{"id": 1, "name": "cow"}]
        }
    """

    def __init__(
        self,
        coco_json: Path,
        images_dir: Path,
        image_size: int = 1024,
        num_points: int = 5,
    ):
        self.images_dir = Path(images_dir)
        self.image_size = image_size
        self.num_points = num_points

        with open(coco_json) as f:
            coco = json.load(f)

        # Index annotations by image_id
        self.id_to_filename = {img["id"]: img["file_name"] for img in coco["images"]}
        self.annotations_by_image: dict[int, list] = {}
        for ann in coco["annotations"]:
            iid = ann["image_id"]
            self.annotations_by_image.setdefault(iid, []).append(ann)

        # Only keep image ids that have at least one annotation
        self.image_ids = [
            iid for iid in self.id_to_filename
            if iid in self.annotations_by_image
        ]

        print(f"  Dataset loaded: {len(self.image_ids)} images with annotations")

    def __len__(self) -> int:
        return len(self.image_ids)

    def _polygon_to_mask(
        self, segmentation: list, height: int, width: int
    ) -> np.ndarray:
        """Convert COCO polygon segmentation to a binary mask."""
        mask = np.zeros((height, width), dtype=np.uint8)
        for poly in segmentation:
            pts = np.array(poly, dtype=np.int32).reshape(-1, 2)
            cv2.fillPoly(mask, [pts], 1)
        return mask

    def _sample_points_from_mask(
        self, mask: np.ndarray, n: int
    ) -> np.ndarray:
        """
        Sample N foreground points from a binary mask.
        These act as point prompts for SAM 2.
        """
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            # Fall back to centre of image
            h, w = mask.shape
            return np.array([[w // 2, h // 2]] * n, dtype=np.float32)
        indices = np.random.choice(len(xs), size=min(n, len(xs)), replace=False)
        points = np.stack([xs[indices], ys[indices]], axis=1).astype(np.float32)
        # Pad to exactly n points if fewer found
        while len(points) < n:
            points = np.vstack([points, points[-1:]])
        return points

    def __getitem__(self, idx: int) -> dict:
        image_id = self.image_ids[idx]
        filename = self.id_to_filename[image_id]
        img_path = self.images_dir / filename

        # Load image
        image = Image.open(img_path).convert("RGB")
        orig_w, orig_h = image.size
        image_resized = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        image_tensor = torch.from_numpy(
            np.array(image_resized).transpose(2, 0, 1)  # (C, H, W)
        ).float() / 255.0

        # Scale factor for coordinates
        scale_x = self.image_size / orig_w
        scale_y = self.image_size / orig_h

        # Pick one annotation at random (one cow instance per sample)
        ann = np.random.choice(self.annotations_by_image[image_id])

        # Build ground-truth mask (resized to image_size)
        mask = self._polygon_to_mask(ann["segmentation"], orig_h, orig_w)
        mask_resized = cv2.resize(
            mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST
        )
        mask_tensor = torch.from_numpy(mask_resized).float().unsqueeze(0)  # (1, H, W)

        # Sample point prompts from the mask
        points = self._sample_points_from_mask(mask_resized, self.num_points)
        # Scale points to model input space
        points[:, 0] *= scale_x / scale_x   # already in resized coords
        points[:, 1] *= scale_y / scale_y

        point_coords = torch.from_numpy(points).float()               # (N, 2)
        point_labels = torch.ones(self.num_points, dtype=torch.float) # all foreground

        return {
            "image":        image_tensor,   # (3, H, W)
            "mask":         mask_tensor,    # (1, H, W)
            "point_coords": point_coords,   # (N, 2)
            "point_labels": point_labels,   # (N,)
            "image_id":     image_id,
        }


# ─────────────────────────────────────────────────────────────────────────────
#  Loss Functions
# ─────────────────────────────────────────────────────────────────────────────

class DiceLoss(nn.Module):
    """Soft Dice loss for binary segmentation."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred   = torch.sigmoid(pred).view(-1)
        target = target.view(-1)
        intersection = (pred * target).sum()
        return 1 - (2 * intersection + self.smooth) / (
            pred.sum() + target.sum() + self.smooth
        )


class SegmentationLoss(nn.Module):
    """Combined BCE + Dice loss, as used in SAM fine-tuning literature."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.bce  = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bce_weight  = bce_weight
        self.dice_weight = dice_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (
            self.bce_weight  * self.bce(pred, target) +
            self.dice_weight * self.dice(pred, target)
        )


# ─────────────────────────────────────────────────────────────────────────────
#  Metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_iou(pred_mask: torch.Tensor, gt_mask: torch.Tensor) -> float:
    """Compute binary IoU between two boolean tensors."""
    pred_bin = (torch.sigmoid(pred_mask) > 0.5).bool()
    gt_bin   = gt_mask.bool()
    intersection = (pred_bin & gt_bin).float().sum()
    union        = (pred_bin | gt_bin).float().sum()
    return (intersection / (union + 1e-8)).item()


def compute_dice(pred_mask: torch.Tensor, gt_mask: torch.Tensor) -> float:
    """Compute Dice coefficient between two tensors."""
    pred_bin = (torch.sigmoid(pred_mask) > 0.5).float()
    gt_bin   = gt_mask.float()
    intersection = (pred_bin * gt_bin).sum()
    return (2 * intersection / (pred_bin.sum() + gt_bin.sum() + 1e-8)).item()


# ─────────────────────────────────────────────────────────────────────────────
#  Training Loop
# ─────────────────────────────────────────────────────────────────────────────

def load_sam2_model(checkpoint_name: str, config_name: str, device: str):
    """
    Load a SAM 2 model.

    Requires `sam2` to be installed:
        pip install git+https://github.com/facebookresearch/sam2.git
    """
    try:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError:
        print(
            "[ERROR] SAM 2 is not installed.\n"
            "  Install with:\n"
            "    pip install git+https://github.com/facebookresearch/sam2.git",
            file=sys.stderr,
        )
        sys.exit(1)

    # SAM 2 downloads the checkpoint automatically if not cached
    model = build_sam2(config_name, checkpoint_name, device=device)
    return model


def freeze_image_encoder(model: nn.Module) -> None:
    """Freeze the image encoder parameters."""
    for name, param in model.named_parameters():
        if "image_encoder" in name:
            param.requires_grad = False


def unfreeze_image_encoder(model: nn.Module) -> None:
    """Unfreeze the image encoder parameters."""
    for name, param in model.named_parameters():
        if "image_encoder" in name:
            param.requires_grad = True


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler | None,
    grad_accum_steps: int = 4,
) -> dict[str, float]:

    model.train()
    total_loss = 0.0
    total_iou  = 0.0
    total_dice = 0.0

    optimizer.zero_grad()

    for step, batch in enumerate(tqdm(loader, desc="  Train", leave=False)):
        images        = batch["image"].to(device)
        masks_gt      = batch["mask"].to(device)
        point_coords  = batch["point_coords"].to(device)
        point_labels  = batch["point_labels"].to(device)

        use_amp = scaler is not None
        with torch.cuda.amp.autocast(enabled=use_amp):
            # SAM 2 forward pass
            # NOTE: For a full fine-tuning setup, the SAM2ImagePredictor API
            # is used at inference time.  During training we call the model
            # internals directly, as recommended in the SAM 2 fine-tuning guide.
            image_embeddings = model.image_encoder(images)
            sparse_embeddings, dense_embeddings = model.prompt_encoder(
                points=(point_coords, point_labels),
                boxes=None,
                masks=None,
            )
            low_res_masks, iou_predictions = model.mask_decoder(
                image_embeddings=image_embeddings,
                image_pe=model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False,
            )

            # Upsample to input resolution
            pred_masks = model.postprocess_masks(
                low_res_masks,
                input_size=images.shape[-2:],
                original_size=images.shape[-2:],
            )

            loss = criterion(pred_masks, masks_gt)
            loss = loss / grad_accum_steps

        if use_amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step + 1) % grad_accum_steps == 0:
            if use_amp:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item() * grad_accum_steps
        with torch.no_grad():
            total_iou  += compute_iou(pred_masks.detach(), masks_gt)
            total_dice += compute_dice(pred_masks.detach(), masks_gt)

    n = len(loader)
    return {"loss": total_loss / n, "iou": total_iou / n, "dice": total_dice / n}


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:

    model.eval()
    total_loss = 0.0
    total_iou  = 0.0
    total_dice = 0.0

    for batch in tqdm(loader, desc="  Val  ", leave=False):
        images        = batch["image"].to(device)
        masks_gt      = batch["mask"].to(device)
        point_coords  = batch["point_coords"].to(device)
        point_labels  = batch["point_labels"].to(device)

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

        total_loss += criterion(pred_masks, masks_gt).item()
        total_iou  += compute_iou(pred_masks, masks_gt)
        total_dice += compute_dice(pred_masks, masks_gt)

    n = len(loader)
    return {"loss": total_loss / n, "iou": total_iou / n, "dice": total_dice / n}


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune SAM 2 on cow segmentation.")
    parser.add_argument("--config", type=Path, default=Path("configs/sam2_config.yaml"))
    parser.add_argument("--epochs", type=int,  default=None,
                        help="Override config epochs.")
    parser.add_argument("--device", type=str,  default="cuda:0")
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Load config ────────────────────────────────────────────────────────────
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    epochs     = args.epochs or cfg["training"]["epochs"]
    batch_size = cfg["training"]["batch_size"]
    lr         = cfg["training"]["learning_rate"]
    wd         = cfg["training"]["weight_decay"]
    freeze_enc = cfg["training"]["freeze_image_encoder_epochs"]
    n_points   = cfg["training"]["num_points_per_mask"]
    accum      = cfg["training"]["grad_accum_steps"]
    mixed_prec = cfg["training"]["mixed_precision"]
    img_size   = cfg["data"]["image_size"]
    save_dir   = Path(cfg["output"]["save_dir"])
    save_every = cfg["output"]["save_every_n_epochs"]
    device     = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print(f"\n{'═' * 60}")
    print(f"  🐄 SAM 2 Fine-Tuning — Cow Segmentation")
    print(f"{'─' * 60}")
    print(f"  Device:   {device}")
    print(f"  Epochs:   {epochs}  (encoder frozen for first {freeze_enc})")
    print(f"  Batch:    {batch_size}  (accum={accum}, effective={batch_size*accum})")
    print(f"  LR:       {lr}  |  WD: {wd}")
    print(f"  Img size: {img_size}px")
    print(f"{'═' * 60}\n")

    save_dir.mkdir(parents=True, exist_ok=True)

    # ── Datasets ───────────────────────────────────────────────────────────────
    data_root = Path(cfg["data"]["root"])
    images_dir = Path(cfg["data"]["images_dir"])

    train_dataset = CowSegmentationDataset(
        coco_json=data_root / cfg["data"]["train_json"],
        images_dir=images_dir,
        image_size=img_size,
        num_points=n_points,
    )
    val_dataset = CowSegmentationDataset(
        coco_json=data_root / cfg["data"]["val_json"],
        images_dir=images_dir,
        image_size=img_size,
        num_points=n_points,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    # ── Model ──────────────────────────────────────────────────────────────────
    model = load_sam2_model(
        cfg["model"]["checkpoint"],
        cfg["model"]["config"],
        str(device),
    )
    model = model.to(device)

    # ── Optimiser & scheduler ─────────────────────────────────────────────────
    # Only optimise mask decoder + prompt encoder initially
    params = [p for n, p in model.named_parameters()
              if "image_encoder" not in n and p.requires_grad]
    optimizer = optim.AdamW(params, lr=lr, weight_decay=wd)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    criterion = SegmentationLoss()
    scaler = torch.cuda.amp.GradScaler() if mixed_prec and device.type == "cuda" else None

    # ── Training loop ──────────────────────────────────────────────────────────
    best_val_iou = 0.0
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        # Freeze / unfreeze image encoder
        if epoch == 1:
            freeze_image_encoder(model)
            print(f"  [Epoch {epoch}] Image encoder FROZEN")
        elif epoch == freeze_enc + 1:
            unfreeze_image_encoder(model)
            # Add image encoder params to optimiser
            optimizer.add_param_group(
                {"params": [p for n, p in model.named_parameters()
                            if "image_encoder" in n and p.requires_grad],
                 "lr": lr * 0.1}
            )
            print(f"  [Epoch {epoch}] Image encoder UNFROZEN (lr={lr * 0.1:.2e})")

        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, device, scaler, accum
        )
        val_metrics = validate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        print(
            f"  Epoch [{epoch:03d}/{epochs}]  "
            f"Train loss={train_metrics['loss']:.4f}  iou={train_metrics['iou']:.4f}  "
            f"| Val loss={val_metrics['loss']:.4f}  iou={val_metrics['iou']:.4f}  "
            f"dice={val_metrics['dice']:.4f}  ({elapsed:.0f}s)"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_iou":  train_metrics["iou"],
            "val_loss":   val_metrics["loss"],
            "val_iou":    val_metrics["iou"],
            "val_dice":   val_metrics["dice"],
        })

        # Save best
        if val_metrics["iou"] > best_val_iou:
            best_val_iou = val_metrics["iou"]
            best_path = save_dir / "best_sam2.pth"
            torch.save(model.state_dict(), best_path)
            print(f"  ✓ New best val IoU={best_val_iou:.4f} → {best_path}")

        # Periodic save
        if epoch % save_every == 0:
            ckpt_path = save_dir / f"checkpoint_epoch{epoch:03d}.pth"
            torch.save(model.state_dict(), ckpt_path)

    # ── Save training history ──────────────────────────────────────────────────
    hist_path = save_dir / "training_history.json"
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n{'═' * 60}")
    print(f"  ✅ SAM 2 Fine-Tuning Complete!")
    print(f"  Best val IoU: {best_val_iou:.4f}")
    print(f"  Weights:      {save_dir / 'best_sam2.pth'}")
    print(f"  History:      {hist_path}")
    print(f"\n  Next step → evaluate:")
    print(f"    python src/segmentation/evaluate_sam2.py --checkpoint {save_dir / 'best_sam2.pth'}")
    print(f"{'═' * 60}\n")


if __name__ == "__main__":
    main()

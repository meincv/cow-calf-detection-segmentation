#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# run_pipeline.sh
# Full training + evaluation pipeline: YOLO detection → SAM 2 segmentation
#
# Prerequisites:
#   1. pip install -r requirements.txt
#   2. Annotated data in data/annotations/
#   3. Dataset split done (data/splits/train.txt etc.)
#
# Usage:
#   chmod +x scripts/run_pipeline.sh
#   ./scripts/run_pipeline.sh [--device 0] [--skip_yolo] [--skip_sam2]
# ─────────────────────────────────────────────────────────────────────────────

set -e

# ── Defaults ──────────────────────────────────────────────────────────────────
DEVICE="0"
SKIP_YOLO=false
SKIP_SAM2=false
YOLO_EPOCHS=100
SAM2_EPOCHS=50
YOLO_MODEL="yolo11m.pt"
IMGSZ=640
BATCH=16

# ── Parse flags ───────────────────────────────────────────────────────────────
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --device)     DEVICE="$2";     shift ;;
        --skip_yolo)  SKIP_YOLO=true          ;;
        --skip_sam2)  SKIP_SAM2=true          ;;
        --epochs)     YOLO_EPOCHS="$2"; shift ;;
        *) echo "Unknown parameter: $1"; exit 1 ;;
    esac
    shift
done

echo ""
echo "══════════════════════════════════════════════════════════"
echo "  🐄 Cow Detection & Segmentation — Full Pipeline"
echo "══════════════════════════════════════════════════════════"
echo "  Device:      ${DEVICE}"
echo "  YOLO epochs: ${YOLO_EPOCHS}"
echo "  SAM2 epochs: ${SAM2_EPOCHS}"
echo "══════════════════════════════════════════════════════════"
echo ""

# ── Step 1: Train YOLOv11 ─────────────────────────────────────────────────────
if [ "$SKIP_YOLO" = false ]; then
    echo "── [1/4] Training YOLOv11 ──────────────────────────────────"
    python src/detection/train_yolo.py \
        --config   configs/yolo_config.yaml \
        --model    "${YOLO_MODEL}"          \
        --epochs   "${YOLO_EPOCHS}"         \
        --imgsz    "${IMGSZ}"               \
        --batch    "${BATCH}"               \
        --device   "${DEVICE}"              \
        --patience 20
    echo ""
else
    echo "  [Skipped] YOLOv11 training"
fi

# ── Step 2: Evaluate YOLOv11 ─────────────────────────────────────────────────
echo "── [2/4] Evaluating YOLOv11 ────────────────────────────────"
YOLO_WEIGHTS=$(find results/detection -name "best.pt" | head -1)
if [ -z "$YOLO_WEIGHTS" ]; then
    echo "  [ERROR] No best.pt found. Did training complete?"
    exit 1
fi
echo "  Using weights: ${YOLO_WEIGHTS}"
python src/detection/evaluate_yolo.py \
    --weights "${YOLO_WEIGHTS}"            \
    --config  configs/yolo_config.yaml     \
    --split   test                         \
    --device  "${DEVICE}"
echo ""

# ── Step 3: Train SAM 2 ───────────────────────────────────────────────────────
if [ "$SKIP_SAM2" = false ]; then
    echo "── [3/4] Training SAM 2 ────────────────────────────────────"
    python src/segmentation/train_sam2.py \
        --config configs/sam2_config.yaml \
        --epochs "${SAM2_EPOCHS}"         \
        --device "cuda:${DEVICE}"
    echo ""
else
    echo "  [Skipped] SAM 2 training"
fi

# ── Step 4: Evaluate SAM 2 ───────────────────────────────────────────────────
echo "── [4/4] Evaluating SAM 2 ──────────────────────────────────"
SAM2_WEIGHTS="results/segmentation/best_sam2.pth"
if [ ! -f "$SAM2_WEIGHTS" ]; then
    echo "  [ERROR] SAM2 checkpoint not found: ${SAM2_WEIGHTS}"
    exit 1
fi
python src/segmentation/evaluate_sam2.py \
    --checkpoint "${SAM2_WEIGHTS}"         \
    --config     configs/sam2_config.yaml  \
    --split      test                      \
    --device     "cuda:${DEVICE}"
echo ""

# ── Summary ───────────────────────────────────────────────────────────────────
echo "══════════════════════════════════════════════════════════"
echo "  ✅ Pipeline complete!"
echo ""
echo "  Results:"
echo "    Detection metrics:    results/detection/eval_test/"
echo "    Segmentation metrics: results/segmentation/eval/"
echo "    YOLO best weights:    ${YOLO_WEIGHTS}"
echo "    SAM2 best checkpoint: ${SAM2_WEIGHTS}"
echo ""
echo "  Deliverables checklist:"
echo "    ☐ Annotated dataset committed to data/annotations/"
echo "    ☐ results/detection/eval_test/metrics_summary.json"
echo "    ☐ results/segmentation/eval/sam2_metrics.json"
echo "    ☐ results/plots/ (training curves, PR curves)"
echo "    ☐ Poster presentation"
echo "══════════════════════════════════════════════════════════"
echo ""

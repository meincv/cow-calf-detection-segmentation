#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# prepare_data.sh
# End-to-end data preparation: extract frames → split dataset
#
# Usage:
#   chmod +x scripts/prepare_data.sh
#   ./scripts/prepare_data.sh
#
# Adjust the variables below before running.
# ─────────────────────────────────────────────────────────────────────────────

set -e  # Exit immediately on error

# ── Configuration ─────────────────────────────────────────────────────────────
VIDEO_DIR="data/raw/videos"
FRAMES_DIR="data/frames"
LABELS_DIR="data/annotations/detection"
SPLITS_DIR="data/splits"

FPS=1            # Frames per second to extract
MAX_FRAMES=500   # Max frames per video (set to 0 for no limit)
TRAIN=0.70
VAL=0.20
TEST=0.10
SEED=42

# ─────────────────────────────────────────────────────────────────────────────
echo ""
echo "══════════════════════════════════════════════════════════"
echo "  🐄 Cow Detection & Segmentation — Data Preparation"
echo "══════════════════════════════════════════════════════════"
echo ""

# ── Step 1: Check videos exist ────────────────────────────────────────────────
echo "── Step 1/3: Checking for videos in ${VIDEO_DIR}/ ──"
VIDEO_COUNT=$(find "${VIDEO_DIR}" -name "*.mp4" -o -name "*.avi" -o -name "*.mov" 2>/dev/null | wc -l)
if [ "$VIDEO_COUNT" -eq 0 ]; then
    echo ""
    echo "  [ERROR] No video files found in ${VIDEO_DIR}/"
    echo "  Please copy your farm videos there first:"
    echo "    data/raw/videos/topview_barn1.mp4"
    echo "    data/raw/videos/sideview_barn1.mp4"
    echo "    ..."
    exit 1
fi
echo "  Found ${VIDEO_COUNT} video file(s)."
echo ""

# ── Step 2: Extract frames ────────────────────────────────────────────────────
echo "── Step 2/3: Extracting frames at ${FPS} FPS ──"
MAX_FRAMES_ARG=""
if [ "$MAX_FRAMES" -gt 0 ]; then
    MAX_FRAMES_ARG="--max_frames ${MAX_FRAMES}"
fi

python src/utils/extract_frames.py \
    --video_dir  "${VIDEO_DIR}"  \
    --output_dir "${FRAMES_DIR}" \
    --fps        "${FPS}"        \
    ${MAX_FRAMES_ARG}

echo ""
echo "  ✓ Frames extracted to ${FRAMES_DIR}/"
echo ""

# ── Step 3: Annotate reminder ─────────────────────────────────────────────────
echo "── Step 3/3: Annotation reminder ──"
echo ""
echo "  ⚠️  IMPORTANT: Before splitting, you must annotate the frames!"
echo ""
echo "  Detection (YOLO format):"
echo "    1. Open CVAT at https://app.cvat.ai"
echo "    2. Create a project with label 'cow'"
echo "    3. Upload images from ${FRAMES_DIR}/"
echo "    4. Annotate bounding boxes"
echo "    5. Export as 'YOLO 1.1' format"
echo "    6. Place .txt label files in ${LABELS_DIR}/"
echo ""
echo "  Segmentation (COCO format):"
echo "    1. In the same CVAT task, use polygon tool"
echo "    2. Export as 'COCO 1.0' format"
echo "    3. Place JSON files in data/annotations/segmentation/"
echo ""
echo "  Once annotated, run the split step:"
echo ""
echo "    python src/utils/dataset_split.py \\"
echo "        --frames_dir  ${FRAMES_DIR} \\"
echo "        --labels_dir  ${LABELS_DIR} \\"
echo "        --output_dir  ${SPLITS_DIR} \\"
echo "        --train ${TRAIN} --val ${VAL} --test ${TEST} \\"
echo "        --seed  ${SEED}"
echo ""
echo "══════════════════════════════════════════════════════════"
echo "  Data preparation complete."
echo "  Next: annotate in CVAT, then run dataset_split.py"
echo "══════════════════════════════════════════════════════════"
echo ""

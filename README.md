# 🐄 Cow Detection & Segmentation — YOLOv11 + SAM 2

A deep learning project for **automated cow detection and instance segmentation** using farm camera footage (top-view and side-view). Built on [Ultralytics YOLOv11](https://github.com/ultralytics/ultralytics) and [SAM 2 (Segment Anything Model 2)](https://github.com/facebookresearch/sam2) with PyTorch.

---

## 📋 Project Overview

| Task | Model | Input |
|------|-------|-------|
| Object Detection | YOLOv11 (fine-tuned) | Bounding boxes from CVAT annotations |
| Instance Segmentation | SAM 2 (fine-tuned) | Polygon masks from CVAT annotations |

### Camera Views
- **Top-view (overhead)**: Bird's-eye perspective, good for counting and tracking
- **Side-view (lateral)**: Profile view, good for body condition and posture

---

## 📁 Project Structure

```
cow-detection-segmentation/
├── configs/
│   ├── yolo_config.yaml          # YOLOv11 dataset config
│   └── sam2_config.yaml          # SAM 2 fine-tuning config
├── data/
│   ├── raw/videos/               # Place your .mp4 / .avi videos here
│   ├── frames/                   # Extracted frames (auto-generated)
│   ├── annotations/
│   │   ├── detection/            # YOLO .txt label files
│   │   └── segmentation/         # SAM 2 / COCO JSON masks
│   └── splits/                   # train / val / test .txt lists
├── src/
│   ├── utils/
│   │   ├── extract_frames.py     # Video → frames extraction
│   │   ├── dataset_split.py      # Train/val/test splitting
│   │   └── visualize.py          # Visualisation helpers
│   ├── detection/
│   │   ├── train_yolo.py         # Fine-tune YOLOv11
│   │   ├── evaluate_yolo.py      # mAP, precision, recall, F1
│   │   └── predict_yolo.py       # Run inference
│   └── segmentation/
│       ├── train_sam2.py         # Fine-tune SAM 2
│       ├── evaluate_sam2.py      # IoU, Dice, mAP-mask
│       └── predict_sam2.py       # Run SAM 2 inference
├── scripts/
│   ├── prepare_data.sh           # End-to-end data prep
│   └── run_pipeline.sh           # Full train + eval pipeline
├── notebooks/
│   └── 01_explore_data.ipynb     # EDA and visualisation notebook
├── tests/
│   ├── test_detection.py
│   └── test_segmentation.py
├── results/                      # Saved plots, metrics, weights paths
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/cow-detection-segmentation.git
cd cow-detection-segmentation
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Place your videos
Copy your farm videos into `data/raw/videos/`:
```
data/raw/videos/
├── topview_barn1.mp4
├── sideview_barn1.mp4
└── ...
```

### 5. Extract frames
```bash
python src/utils/extract_frames.py \
  --video_dir data/raw/videos \
  --output_dir data/frames \
  --fps 1                     # 1 frame per second (adjust as needed)
```

### 6. Annotate with CVAT
See the full annotation guide in `docs/` and the companion docx document.

### 7. Prepare the dataset split
```bash
python src/utils/dataset_split.py \
  --frames_dir data/frames \
  --output_dir data/splits \
  --train 0.7 --val 0.2 --test 0.1
```

### 8. Train YOLOv11
```bash
python src/detection/train_yolo.py \
  --config configs/yolo_config.yaml \
  --model yolo11m.pt \
  --epochs 100 \
  --imgsz 640
```

### 9. Train SAM 2
```bash
python src/segmentation/train_sam2.py \
  --config configs/sam2_config.yaml \
  --epochs 50
```

### 10. Evaluate
```bash
python src/detection/evaluate_yolo.py --weights results/detection/best.pt
python src/segmentation/evaluate_sam2.py --checkpoint results/segmentation/best_sam2.pth
```

---

## 📊 Expected Deliverables (Students)

| # | Deliverable | Location |
|---|-------------|----------|
| 1 | Annotated dataset (CVAT export) | `data/annotations/` |
| 2 | Fine-tuned YOLOv11 weights | `results/detection/` |
| 3 | Fine-tuned SAM 2 checkpoint | `results/segmentation/` |
| 4 | Evaluation metrics & plots | `results/plots/` |
| 5 | Poster presentation | Submit separately |

---

## 🛠️ Requirements

- Python 3.10+
- PyTorch 2.2+
- CUDA 11.8+ (GPU strongly recommended)
- See `requirements.txt` for full list

---

## 📚 References

- [Ultralytics YOLOv11 Docs](https://docs.ultralytics.com/)
- [SAM 2 Paper & Code](https://github.com/facebookresearch/sam2)
- [CVAT Annotation Tool](https://www.cvat.ai/)
- [PyTorch Documentation](https://pytorch.org/docs/)

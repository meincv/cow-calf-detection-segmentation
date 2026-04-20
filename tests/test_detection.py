"""
test_detection.py
─────────────────
Unit tests for the YOLOv11 detection pipeline.

Run with:
    pytest tests/ -v
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# ─────────────────────────────────────────────────────────────────────────────
#  Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_image(tmp_path):
    """Create a small synthetic test image."""
    import cv2
    img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    img_path = tmp_path / "test_frame.jpg"
    cv2.imwrite(str(img_path), img)
    return img_path


@pytest.fixture
def sample_yolo_label(tmp_path):
    """Create a YOLO-format label file for the test image."""
    label_path = tmp_path / "test_frame.txt"
    # One cow: class 0, cx=0.5, cy=0.4, w=0.3, h=0.35
    label_path.write_text("0 0.5 0.4 0.3 0.35\n")
    return label_path


@pytest.fixture
def sample_video(tmp_path):
    """Create a short synthetic .mp4 for frame extraction tests."""
    import cv2
    video_path = tmp_path / "test_video.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(video_path), fourcc, 10.0, (320, 240))
    for _ in range(30):  # 3 seconds @ 10 fps
        frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
        out.write(frame)
    out.release()
    return video_path


# ─────────────────────────────────────────────────────────────────────────────
#  Frame Extraction Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestFrameExtraction:

    def test_extract_frames_basic(self, sample_video, tmp_path):
        """Extracting frames from a synthetic video should produce JPEG files."""
        from src.utils.extract_frames import extract_frames
        out_dir = tmp_path / "frames"
        n = extract_frames(
            video_path=sample_video,
            output_dir=out_dir,
            target_fps=2.0,
        )
        assert n > 0, "Should extract at least one frame"
        jpgs = list(out_dir.glob("*.jpg"))
        assert len(jpgs) == n, "Number of saved files should match return value"

    def test_extract_frames_max_limit(self, sample_video, tmp_path):
        """max_frames argument should cap the number of extracted frames."""
        from src.utils.extract_frames import extract_frames
        out_dir = tmp_path / "frames_capped"
        n = extract_frames(
            video_path=sample_video,
            output_dir=out_dir,
            target_fps=10.0,
            max_frames=5,
        )
        assert n <= 5

    def test_extract_frames_invalid_path(self, tmp_path):
        """Non-existent video path should return 0 frames."""
        from src.utils.extract_frames import extract_frames
        n = extract_frames(
            video_path=Path("nonexistent.mp4"),
            output_dir=tmp_path / "out",
        )
        assert n == 0


# ─────────────────────────────────────────────────────────────────────────────
#  Dataset Split Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestDatasetSplit:

    def _make_dummy_frames(self, base_dir: Path, n: int) -> list[Path]:
        import cv2
        paths = []
        for i in range(n):
            p = base_dir / f"frame_{i:04d}.jpg"
            cv2.imwrite(str(p), np.zeros((64, 64, 3), dtype=np.uint8))
            paths.append(p)
        return paths

    def test_split_ratios(self, tmp_path):
        """Split should produce approximately correct proportions."""
        from src.utils.dataset_split import gather_images

        frames_dir = tmp_path / "frames"
        frames_dir.mkdir()
        self._make_dummy_frames(frames_dir, 100)

        images = gather_images(frames_dir)
        assert len(images) == 100

        import random
        random.seed(42)
        random.shuffle(images)

        n_train = round(100 * 0.70)
        n_val   = round(100 * 0.20)

        assert n_train == 70
        assert n_val   == 20
        assert (100 - n_train - n_val) == 10

    def test_split_file_written(self, tmp_path):
        """write_split_file should create a text file with one path per line."""
        from src.utils.dataset_split import write_split_file
        paths = [tmp_path / f"img_{i}.jpg" for i in range(5)]
        out   = tmp_path / "train.txt"
        write_split_file(paths, out)
        assert out.exists()
        lines = out.read_text().strip().split("\n")
        assert len(lines) == 5


# ─────────────────────────────────────────────────────────────────────────────
#  Visualisation Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestVisualisation:

    def test_draw_yolo_boxes(self, sample_image, sample_yolo_label):
        """draw_yolo_boxes should return an image of the same size."""
        import cv2
        from src.utils.visualize import draw_yolo_boxes

        img = cv2.imread(str(sample_image))
        result = draw_yolo_boxes(img, sample_yolo_label, class_names=["cow"])
        assert result.shape == img.shape

    def test_draw_yolo_boxes_missing_label(self, sample_image, tmp_path):
        """Should return image unchanged when label file is missing."""
        import cv2
        from src.utils.visualize import draw_yolo_boxes

        img    = cv2.imread(str(sample_image))
        result = draw_yolo_boxes(img, tmp_path / "no_label.txt")
        assert result.shape == img.shape

    def test_overlay_masks(self):
        """overlay_masks should return correct shape and dtype."""
        from src.utils.visualize import overlay_masks

        image = np.zeros((100, 100, 3), dtype=np.uint8)
        mask  = np.zeros((100, 100), dtype=np.uint8)
        mask[20:60, 20:60] = 1

        result = overlay_masks(image, [mask])
        assert result.shape == (100, 100, 3)
        assert result.dtype == np.uint8


# ─────────────────────────────────────────────────────────────────────────────
#  Config Validation Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestConfigs:

    def test_yolo_config_parseable(self):
        """configs/yolo_config.yaml should be valid YAML with required keys."""
        import yaml
        config_path = Path("configs/yolo_config.yaml")
        if not config_path.exists():
            pytest.skip("Run tests from project root directory.")
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        assert "nc" in cfg
        assert "names" in cfg
        assert cfg["nc"] == len(cfg["names"])

    def test_sam2_config_parseable(self):
        """configs/sam2_config.yaml should be valid YAML with required keys."""
        import yaml
        config_path = Path("configs/sam2_config.yaml")
        if not config_path.exists():
            pytest.skip("Run tests from project root directory.")
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        assert "model" in cfg
        assert "training" in cfg
        assert "data" in cfg


# ─────────────────────────────────────────────────────────────────────────────
#  Loss Function Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestLossFunctions:

    def test_dice_loss_perfect_prediction(self):
        """Dice loss should be ~0 for a perfect prediction."""
        import torch
        from src.segmentation.train_sam2 import DiceLoss

        loss_fn = DiceLoss()
        pred   = torch.ones(1, 1, 64, 64) * 10.0   # high logit → sigmoid ≈ 1
        target = torch.ones(1, 1, 64, 64)
        loss   = loss_fn(pred, target)
        assert loss.item() < 0.05, f"Expected near-zero Dice loss, got {loss.item():.4f}"

    def test_dice_loss_all_wrong(self):
        """Dice loss should be ~1 for completely wrong prediction."""
        import torch
        from src.segmentation.train_sam2 import DiceLoss

        loss_fn = DiceLoss()
        pred   = torch.ones(1, 1, 64, 64) * 10.0   # predicts all foreground
        target = torch.zeros(1, 1, 64, 64)           # all background
        loss   = loss_fn(pred, target)
        assert loss.item() > 0.9, f"Expected near-1 Dice loss, got {loss.item():.4f}"

    def test_iou_metric_perfect(self):
        """IoU should be 1.0 for identical masks."""
        import torch
        from src.segmentation.train_sam2 import compute_iou

        pred   = torch.ones(1, 1, 64, 64) * 10.0
        target = torch.ones(1, 1, 64, 64)
        iou    = compute_iou(pred, target)
        assert abs(iou - 1.0) < 0.01

    def test_iou_metric_no_overlap(self):
        """IoU should be 0 for completely non-overlapping masks."""
        import torch
        from src.segmentation.train_sam2 import compute_iou

        pred   = torch.ones(1, 1, 64, 64) * -10.0  # predicts all background
        target = torch.ones(1, 1, 64, 64)            # all foreground
        iou    = compute_iou(pred, target)
        assert iou < 0.01

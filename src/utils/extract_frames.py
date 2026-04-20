"""
extract_frames.py
─────────────────
Extract frames from farm videos (top-view and side-view) at a given FPS.

Usage:
    python src/utils/extract_frames.py \\
        --video_dir data/raw/videos \\
        --output_dir data/frames \\
        --fps 1 \\
        --max_frames 500

The script preserves the video filename as a sub-folder so frames from
different cameras / barns stay organised:

    data/frames/
    ├── topview_barn1/
    │   ├── frame_000001.jpg
    │   └── ...
    └── sideview_barn1/
        ├── frame_000001.jpg
        └── ...
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
from tqdm import tqdm


SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}


def extract_frames(
    video_path: Path,
    output_dir: Path,
    target_fps: float = 1.0,
    max_frames: int | None = None,
    image_quality: int = 95,
) -> int:
    """
    Extract frames from a single video file.

    Args:
        video_path:    Path to the input video.
        output_dir:    Directory to save extracted frames (created if missing).
        target_fps:    How many frames per second to extract.
        max_frames:    Stop after this many frames (None = no limit).
        image_quality: JPEG quality (1–100).

    Returns:
        Number of frames saved.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  [ERROR] Cannot open video: {video_path}", file=sys.stderr)
        return 0

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = total_frames / video_fps if video_fps > 0 else 0

    print(f"  Video: {video_path.name}")
    print(f"  Source FPS: {video_fps:.2f} | Duration: {duration_s:.1f}s | Total frames: {total_frames}")

    # Frame-skip interval: take every Nth original frame
    interval = max(1, round(video_fps / target_fps))
    expected_output = min(total_frames // interval, max_frames or 10**9)
    print(f"  Saving ~{expected_output} frames (1 every {interval} source frames)")

    output_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    frame_idx = 0

    with tqdm(total=expected_output, unit="frame", desc=f"  Extracting {video_path.stem}") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % interval == 0:
                out_path = output_dir / f"frame_{saved + 1:06d}.jpg"
                cv2.imwrite(
                    str(out_path),
                    frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), image_quality],
                )
                saved += 1
                pbar.update(1)

                if max_frames and saved >= max_frames:
                    break

            frame_idx += 1

    cap.release()
    print(f"  ✓ Saved {saved} frames → {output_dir}")
    return saved


def main():
    parser = argparse.ArgumentParser(
        description="Extract frames from farm videos for annotation."
    )
    parser.add_argument(
        "--video_dir",
        type=Path,
        default=Path("data/raw/videos"),
        help="Directory containing input videos.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data/frames"),
        help="Root directory to save extracted frames.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help="Target frames per second to extract (default: 1).",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=None,
        help="Maximum frames to extract per video (None = no limit).",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=95,
        help="JPEG quality 1–100 (default: 95).",
    )
    args = parser.parse_args()

    video_dir = args.video_dir
    if not video_dir.exists():
        print(f"[ERROR] Video directory not found: {video_dir}", file=sys.stderr)
        sys.exit(1)

    video_files = sorted(
        [f for f in video_dir.iterdir() if f.suffix.lower() in SUPPORTED_EXTENSIONS]
    )

    if not video_files:
        print(f"[ERROR] No supported video files found in {video_dir}", file=sys.stderr)
        print(f"  Supported formats: {', '.join(SUPPORTED_EXTENSIONS)}", file=sys.stderr)
        sys.exit(1)

    print(f"\n{'─' * 60}")
    print(f"  Found {len(video_files)} video(s) in {video_dir}")
    print(f"  Target FPS:    {args.fps}")
    print(f"  Output root:   {args.output_dir}")
    print(f"{'─' * 60}\n")

    total_saved = 0
    for video_path in video_files:
        # Each video gets its own sub-folder (stem = filename without extension)
        out_subdir = args.output_dir / video_path.stem
        saved = extract_frames(
            video_path=video_path,
            output_dir=out_subdir,
            target_fps=args.fps,
            max_frames=args.max_frames,
            image_quality=args.quality,
        )
        total_saved += saved
        print()

    print(f"{'─' * 60}")
    print(f"  ✅ All done! Total frames saved: {total_saved}")
    print(f"  Next step: annotate frames in CVAT → data/frames/")
    print(f"{'─' * 60}\n")


if __name__ == "__main__":
    main()

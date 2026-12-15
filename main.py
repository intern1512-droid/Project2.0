"""Stage 1 CLI entry point for AI-Based Multi-Object Detection and Movement Tracking."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.config import DEFAULT_CONFIDENCE, DEFAULT_OUTPUT_DIR
from app.engine.pipeline import VideoProcessingError, process_video


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="AI-Based Multi-Object Detection and Movement Tracking System (Stage 1 CLI)"
    )
    parser.add_argument("input_video", type=str, help="Path to input video (.mp4, .avi, .mov)")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory to store annotated MP4 and tracking JSON",
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=1,
        help="Process every Nth frame (default: 1 = process all frames)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help=f"Detection confidence threshold (default: {DEFAULT_CONFIDENCE})",
    )
    return parser.parse_args()


def main() -> int:
    """Run CLI tracking workflow and print summary metrics."""
    args = parse_args()
    last_reported = {"pct": -10.0}

    def on_progress(pct: float, msg: str) -> None:
        if pct - last_reported["pct"] >= 10.0 or pct >= 100.0:
            print(f"[{pct:5.1f}%] {msg}")
            last_reported["pct"] = pct

    try:
        result = process_video(
            input_path=Path(args.input_video),
            output_dir=Path(args.output_dir),
            frame_skip=args.frame_skip,
            conf=args.conf,
            progress_callback=on_progress,
        )
    except VideoProcessingError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"UNEXPECTED ERROR: {exc}", file=sys.stderr)
        return 2

    info = result["video_info"]
    summary = result["summary"]
    cats = summary["category_counts"]

    print("\n=== Processing Summary ===")
    print(f"Input Video        : {info['filename']} ({info['width']}x{info['height']}, {info['duration_seconds']}s)")
    print(f"Processing Time    : {info['processing_time_seconds']:.2f}s")
    print(f"Processing FPS     : {info['processing_fps']:.2f} fps")
    print(f"Unique Object Count: {summary['total_unique_objects']}")
    print(
        f"Category Totals    : Humans={cats['humans']}, "
        f"Vehicles={cats['vehicles']}, Animals={cats['animals']}"
    )
    if summary["detected_classes"]:
        print(f"Per-Class Counts   : {summary['detected_classes']}")
    else:
        print(f"Notice             : {summary['message']}")
    print(f"Annotated Video    : {result['annotated_video_path']}")
    print(f"Tracking JSON      : {result['tracking_json_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

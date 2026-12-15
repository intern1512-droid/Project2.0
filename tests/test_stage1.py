"""Automated tests for Stage 1 AI Engine."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from app.engine.detector import ObjectTracker
from app.engine.pipeline import VideoProcessingError, process_video
from app.engine.tracker_utils import compute_recent_direction, vector_to_compass
from app.engine.video_io import (
    VideoValidationError,
    compute_resized_dimensions,
    validate_video_file,
)


def _create_synthetic_video(
    path: Path, width: int, height: int, fps: float, num_frames: int
) -> None:
    """Create a blank synthetic MP4 video for testing."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), "Failed to create synthetic video writer"
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for _ in range(num_frames):
        writer.write(frame)
    writer.release()


class Stage1Tests(unittest.TestCase):
    """Unit and integration tests for Stage 1 modules."""

    def test_compass_directions_and_stationary(self) -> None:
        self.assertEqual(vector_to_compass(1.0, 1.0, threshold_px=3.0), "Stationary")
        self.assertEqual(vector_to_compass(20.0, 0.0), "E")
        self.assertEqual(vector_to_compass(20.0, -20.0), "NE")
        self.assertEqual(vector_to_compass(0.0, -20.0), "N")
        self.assertEqual(vector_to_compass(-20.0, -20.0), "NW")
        self.assertEqual(vector_to_compass(-20.0, 0.0), "W")
        self.assertEqual(vector_to_compass(-20.0, 20.0), "SW")
        self.assertEqual(vector_to_compass(0.0, 20.0), "S")
        self.assertEqual(vector_to_compass(20.0, 20.0), "SE")

        direction, unit = compute_recent_direction([(10, 10), (11, 10)], threshold_px=3.0)
        self.assertEqual(direction, "Stationary")
        self.assertEqual(unit, (0.0, 0.0))

    def test_resized_dimensions_cap_and_even(self) -> None:
        self.assertEqual(compute_resized_dimensions(1920, 1080, max_width=960), (960, 540))
        self.assertEqual(compute_resized_dimensions(1280, 720, max_width=960), (960, 540))
        # Odd original dimensions should round down to even for H.264 compatibility.
        w, h = compute_resized_dimensions(801, 451, max_width=960)
        self.assertEqual(w % 2, 0)
        self.assertEqual(h % 2, 0)

    def test_reject_bytetrack(self) -> None:
        with self.assertRaises(ValueError):
            ObjectTracker(tracker_cfg="bytetrack.yaml")

    def test_validation_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # Missing file
            with self.assertRaises(VideoValidationError):
                validate_video_file(tmp_dir / "missing.mp4")

            # Unsupported extension
            bad_ext = tmp_dir / "clip.mkv"
            bad_ext.write_bytes(b"dummy")
            with self.assertRaises(VideoValidationError):
                validate_video_file(bad_ext)

            # Corrupt MP4
            corrupt = tmp_dir / "corrupt.mp4"
            corrupt.write_bytes(b"not-a-valid-video-stream")
            with self.assertRaises(VideoValidationError):
                validate_video_file(corrupt)

            # Duration & size limit enforcement
            valid_clip = tmp_dir / "short.mp4"
            _create_synthetic_video(valid_clip, 320, 240, fps=10.0, num_frames=20)
            with self.assertRaises(VideoValidationError):
                validate_video_file(valid_clip, max_duration_seconds=1.0)
            with self.assertRaises(VideoValidationError):
                validate_video_file(valid_clip, max_size_bytes=100)

    def test_no_detections_resize_and_frame_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            input_vid = tmp_dir / "blank_hd.mp4"
            out_dir = tmp_dir / "out"
            _create_synthetic_video(input_vid, 1280, 720, fps=10.0, num_frames=10)

            progress_events = []
            result = process_video(
                input_path=input_vid,
                output_dir=out_dir,
                frame_skip=2,
                progress_callback=lambda pct, msg: progress_events.append((pct, msg)),
            )

            self.assertTrue(len(progress_events) >= 2)
            self.assertEqual(progress_events[-1][0], 100.0)

            info = result["video_info"]
            summary = result["summary"]
            self.assertEqual(info["original_width"], 1280)
            self.assertEqual(info["width"], 960)
            self.assertEqual(info["height"], 540)
            self.assertEqual(info["processed_frames"], 5)
            self.assertEqual(info["output_fps"], 5.0)
            self.assertFalse(summary["has_detections"])
            self.assertEqual(summary["total_unique_objects"], 0)

            out_mp4 = Path(result["annotated_video_path"])
            out_json = Path(result["tracking_json_path"])
            self.assertTrue(out_mp4.exists())
            self.assertTrue(out_json.exists())

            cap = cv2.VideoCapture(str(out_mp4))
            self.assertTrue(cap.isOpened())
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 5)
            cap.release()

            with open(out_json, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self.assertEqual(len(payload["frames"]), 5)
            self.assertEqual(payload["objects"], [])

    def test_cli_corrupt_returns_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corrupt = Path(tmp) / "broken.mp4"
            corrupt.write_bytes(b"corrupt")
            with self.assertRaises(VideoProcessingError):
                process_video(corrupt, output_dir=Path(tmp) / "out")


if __name__ == "__main__":
    unittest.main(verbosity=2)

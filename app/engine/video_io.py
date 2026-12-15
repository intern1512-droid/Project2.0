"""Video validation, frame resizing, and H.264 re-encoding utilities."""

from __future__ import annotations

import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import imageio_ffmpeg
import numpy as np

from app.config import (
    ALLOWED_VIDEO_EXTENSIONS,
    MAX_FRAME_WIDTH,
    MAX_UPLOAD_SIZE_BYTES,
    MAX_VIDEO_DURATION_SECONDS,
)


class VideoValidationError(Exception):
    """Raised when an input video fails format, size, duration, or integrity checks."""


class VideoCancelledError(Exception):
    """Raised when video processing or re-encoding is cancelled by the user."""


@dataclass
class VideoMetadata:
    """Validated metadata for an input video file."""

    path: Path
    file_size_bytes: int
    original_width: int
    original_height: int
    resized_width: int
    resized_height: int
    fps: float
    frame_count: int
    duration_seconds: float


def compute_resized_dimensions(
    width: int, height: int, max_width: int = MAX_FRAME_WIDTH
) -> Tuple[int, int]:
    """Compute resized (width, height) capped at max_width, with even dimensions for H.264."""
    if width <= 0 or height <= 0:
        raise VideoValidationError(f"Invalid frame dimensions: {width}x{height}.")

    if width > max_width:
        scale = max_width / float(width)
        new_w = int(round(width * scale))
        new_h = int(round(height * scale))
    else:
        new_w = width
        new_h = height

    # libx264 with yuv420p requires even width and even height.
    new_w = max(2, new_w - (new_w % 2))
    new_h = max(2, new_h - (new_h % 2))
    return new_w, new_h


def resize_frame_if_needed(
    frame: np.ndarray, target_size: Tuple[int, int]
) -> np.ndarray:
    """Resize BGR frame to target_size (width, height) if dimensions differ."""
    target_w, target_h = target_size
    curr_h, curr_w = frame.shape[:2]
    if curr_w == target_w and curr_h == target_h:
        return frame
    return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)


def validate_video_file(
    video_path: Path | str,
    max_size_bytes: int = MAX_UPLOAD_SIZE_BYTES,
    max_duration_seconds: float = MAX_VIDEO_DURATION_SECONDS,
    max_width: int = MAX_FRAME_WIDTH,
) -> VideoMetadata:
    """Validate format, file size, readability, and duration of an input video."""
    path = Path(video_path)
    if not path.exists() or not path.is_file():
        raise VideoValidationError(f"Video file not found: {path}")

    ext = path.suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_VIDEO_EXTENSIONS))
        raise VideoValidationError(
            f"Unsupported video format '{ext}'. Allowed formats: {allowed}."
        )

    file_size = path.stat().st_size
    if file_size == 0:
        raise VideoValidationError("Video file is empty (0 bytes).")
    if file_size > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        actual_mb = file_size / (1024 * 1024)
        raise VideoValidationError(
            f"Video file size ({actual_mb:.1f} MB) exceeds the {max_mb:.0f} MB limit."
        )

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise VideoValidationError(
            f"Cannot open video '{path.name}'. The file may be corrupt or unsupported."
        )

    try:
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Verify at least the first frame actually decodes cleanly.
        ok, first_frame = cap.read()
        if not ok or first_frame is None or first_frame.size == 0:
            raise VideoValidationError(
                f"Video '{path.name}' is corrupt or contains no readable frames."
            )

        if orig_w <= 0 or orig_h <= 0:
            orig_h, orig_w = first_frame.shape[:2]

        if fps <= 0 or fps > 240:
            fps = 30.0

        # Some containers report frame_count <= 0; count manually as fallback.
        if frame_count <= 0:
            count = 1
            while True:
                ret, _ = cap.read()
                if not ret:
                    break
                count += 1
            frame_count = count
    finally:
        cap.release()

    duration_seconds = frame_count / fps if fps > 0 else 0.0
    if duration_seconds > max_duration_seconds:
        raise VideoValidationError(
            f"Video duration ({duration_seconds:.1f}s) exceeds the "
            f"{max_duration_seconds:.0f}s (2 minute) limit."
        )

    resized_w, resized_h = compute_resized_dimensions(
        orig_w, orig_h, max_width=max_width
    )

    return VideoMetadata(
        path=path,
        file_size_bytes=file_size,
        original_width=orig_w,
        original_height=orig_h,
        resized_width=resized_w,
        resized_height=resized_h,
        fps=fps,
        frame_count=frame_count,
        duration_seconds=duration_seconds,
    )


def reencode_to_h264(
    raw_video_path: Path,
    final_video_path: Path,
    cancel_event: Optional[threading.Event] = None,
    timeout_seconds: float = 600.0,
) -> Path:
    """Re-encode a raw MP4 to browser-playable H.264 (libx264, yuv420p, faststart)."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    final_video_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(raw_video_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "ultrafast",
        "-tune",
        "zerolatency",
        "-threads",
        "1",
        "-crf",
        "24",
        "-movflags",
        "+faststart",
        "-an",
        str(final_video_path),
    ]

    started = time.monotonic()
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") as stderr_file:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=stderr_file,
        )
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                final_video_path.unlink(missing_ok=True)
                raise VideoCancelledError("Processing cancelled during H.264 re-encoding.")

            if time.monotonic() - started > timeout_seconds:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                final_video_path.unlink(missing_ok=True)
                raise RuntimeError("FFmpeg H.264 re-encoding timed out.")

            time.sleep(0.2)

        stderr_file.seek(0)
        stderr_tail = stderr_file.read()[-500:].strip()
        if proc.returncode != 0 or not final_video_path.exists():
            raise RuntimeError(
                f"FFmpeg H.264 re-encoding failed (code {proc.returncode}): {stderr_tail}"
            )
    return final_video_path

"""Local, sampled video quality measurements used to recommend plate-crop recovery."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

from app.config import (
    QUALITY_BLUR_THRESHOLD,
    QUALITY_LOW_LIGHT_THRESHOLD,
    QUALITY_MOTION_DIRECTION_THRESHOLD,
    QUALITY_NOISE_THRESHOLD,
    QUALITY_OVEREXPOSURE_THRESHOLD,
    VIDEO_QUALITY_SAMPLE_FPS,
)

logger = logging.getLogger(__name__)


def measure_frame_quality(frame: np.ndarray) -> Dict[str, float]:
    """Measure blur, brightness, clipping, noise and directional gradient energy."""
    if frame is None or frame.size == 0:
        raise ValueError("Cannot measure quality for an empty frame.")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    gray_f = gray.astype(np.float32)
    brightness = float(np.mean(gray_f))
    clipped = float(np.mean(gray_f >= 250.0))
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    residual = gray_f - cv2.GaussianBlur(gray_f, (3, 3), 0)
    residual_median = float(np.median(residual))
    noise = float(1.4826 * np.median(np.abs(residual - residual_median)))
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    x_energy = float(np.mean(np.abs(gx)))
    y_energy = float(np.mean(np.abs(gy)))
    directional_ratio = max(x_energy, y_energy) / max(1e-6, min(x_energy, y_energy))
    return {
        "blur_laplacian_variance": round(blur, 3),
        "brightness_mean": round(brightness, 3),
        "overexposed_fraction": round(clipped, 5),
        "noise_mad": round(noise, 3),
        "motion_directional_ratio": round(directional_ratio, 3),
        "width": int(frame.shape[1]),
        "height": int(frame.shape[0]),
    }


def analyze_video_quality(
    video_path: str | Path,
    sample_fps: float = VIDEO_QUALITY_SAMPLE_FPS,
) -> Dict[str, Any]:
    """Sample a local video and return an aggregate quality report."""
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video for quality analysis: {path.name}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0:
        fps = 30.0
    interval = max(1, int(round(fps / max(0.5, float(sample_fps)))))
    frames: List[Dict[str, float]] = []
    frame_index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame_index % interval == 0:
                try:
                    frames.append(measure_frame_quality(frame))
                except (cv2.error, ValueError):
                    logger.exception(
                        "Could not measure quality for sampled frame %s in %s.",
                        frame_index,
                        path.name,
                    )
            frame_index += 1
    finally:
        cap.release()

    if not frames:
        raise ValueError(f"No readable frames found during quality analysis: {path.name}")

    def problem_rate(predicate) -> float:
        return round(
            100.0 * sum(1 for frame in frames if predicate(frame)) / len(frames),
            1,
        )

    rates = {
        "blur": problem_rate(lambda f: f["blur_laplacian_variance"] < QUALITY_BLUR_THRESHOLD),
        "low_light": problem_rate(lambda f: f["brightness_mean"] < QUALITY_LOW_LIGHT_THRESHOLD),
        "overexposure": problem_rate(
            lambda f: f["overexposed_fraction"] > QUALITY_OVEREXPOSURE_THRESHOLD
        ),
        "noise": problem_rate(lambda f: f["noise_mad"] > QUALITY_NOISE_THRESHOLD),
        "motion_blur": problem_rate(
            lambda f: f["motion_directional_ratio"] > QUALITY_MOTION_DIRECTION_THRESHOLD
            and f["blur_laplacian_variance"] < QUALITY_BLUR_THRESHOLD * 2.0
        ),
    }
    weighted_problem = (
        rates["blur"] * 0.30
        + rates["low_light"] * 0.20
        + rates["overexposure"] * 0.15
        + rates["noise"] * 0.15
        + rates["motion_blur"] * 0.20
    )
    score = round(max(0.0, 100.0 - weighted_problem), 1)

    issues = [name.replace("_", " ") for name, rate in rates.items() if rate >= 20.0]
    if not issues:
        recommendation = "Video quality looks adequate; keep original crops for OCR."
    elif rates["low_light"] >= 40.0:
        recommendation = "Low-light video; adaptive crop enhancement recommended."
    elif rates["blur"] >= 40.0 or rates["motion_blur"] >= 40.0:
        recommendation = "Blurry video; enhancement may help, but verify original crops."
    else:
        recommendation = "Quality issues detected; adaptive crop enhancement recommended."

    return {
        "sample_count": len(frames),
        "sample_fps": round(float(sample_fps), 2),
        "resolution": {"width": frames[0]["width"], "height": frames[0]["height"]},
        "overall_score": score,
        "problem_frame_percentages": rates,
        "issues": issues,
        "recommendation": recommendation,
        "thresholds": {
            "blur_laplacian_variance": QUALITY_BLUR_THRESHOLD,
            "brightness_mean": QUALITY_LOW_LIGHT_THRESHOLD,
            "overexposed_fraction": QUALITY_OVEREXPOSURE_THRESHOLD,
            "noise_mad": QUALITY_NOISE_THRESHOLD,
            "motion_directional_ratio": QUALITY_MOTION_DIRECTION_THRESHOLD,
        },
    }

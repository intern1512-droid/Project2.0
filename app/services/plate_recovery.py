"""Conservative local enhancement candidates and temporal OCR voting."""

from __future__ import annotations

import hashlib
import time
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import cv2
import numpy as np

from app.config import (
    PLATE_ENHANCEMENT_CACHE_DIR,
    PLATE_FORMAT_PATTERNS,
    PLATE_RETENTION_DAYS,
    QUALITY_BLUR_THRESHOLD,
    QUALITY_LOW_LIGHT_THRESHOLD,
    QUALITY_NOISE_THRESHOLD,
)


def plate_quality_metrics(crop: np.ndarray) -> Dict[str, float]:
    if crop is None or crop.size == 0:
        return {"sharpness": 0.0, "brightness": 0.0, "noise": 0.0, "width": 0.0, "height": 0.0}
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    gray_f = gray.astype(np.float32)
    residual = gray_f - cv2.GaussianBlur(gray_f, (3, 3), 0)
    med = float(np.median(residual))
    return {
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "brightness": float(np.mean(gray_f)),
        "noise": float(1.4826 * np.median(np.abs(residual - med))),
        "width": float(crop.shape[1]),
        "height": float(crop.shape[0]),
    }


def _cache_image(image: np.ndarray, digest: str, variant: str) -> str:
    cache_dir = Path(PLATE_ENHANCEMENT_CACHE_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{digest}_{variant}.png"
    if not path.exists():
        ok, encoded = cv2.imencode(".png", image)
        if not ok or not cv2.imwrite(str(path), image):
            raise OSError(f"Could not cache enhanced plate crop '{path.name}'.")
    return str(path)


def purge_expired_enhancement_cache() -> int:
    """Remove only cached PNG files older than the configured retention period."""
    cache_dir = Path(PLATE_ENHANCEMENT_CACHE_DIR)
    if not cache_dir.is_dir():
        return 0
    expires_before = time.time() - PLATE_RETENTION_DAYS * 86400
    removed = 0
    for path in cache_dir.glob("*.png"):
        try:
            if path.is_file() and path.stat().st_mtime < expires_before:
                path.unlink()
                removed += 1
        except OSError:
            continue
    return removed


def enhancement_candidates(
    original: np.ndarray,
    *,
    enabled: bool,
    original_path: str | None = None,
) -> List[Dict[str, Any]]:
    """Return original and deterministic local variants; never replace the source."""
    metrics = plate_quality_metrics(original)
    candidates: List[Dict[str, Any]] = [
        {
            "variant": "original",
            "image": original,
            "path": original_path,
            "operations": [],
            "metrics": metrics,
        }
    ]
    if not enabled or original is None or original.size == 0:
        return candidates

    image = original.copy()
    operations: List[str] = []
    if (
        metrics["brightness"] < QUALITY_LOW_LIGHT_THRESHOLD
        or float(np.std(image)) < 36.0
    ):
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        l_channel = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(l_channel)
        image = cv2.cvtColor(cv2.merge((l_channel, a_channel, b_channel)), cv2.COLOR_LAB2BGR)
        operations.append("clahe")
    if metrics["noise"] > QUALITY_NOISE_THRESHOLD:
        image = cv2.fastNlMeansDenoisingColored(image, None, 4, 4, 7, 21)
        operations.append("denoise")
    if metrics["sharpness"] < QUALITY_BLUR_THRESHOLD * 1.5:
        blurred = cv2.GaussianBlur(image, (0, 0), 1.0)
        image = cv2.addWeighted(image, 1.25, blurred, -0.25, 0)
        operations.append("mild_unsharp")
    if metrics["brightness"] > 210.0:
        lookup = np.array([min(255, round(255 * ((i / 255.0) ** 1.15))) for i in range(256)], dtype=np.uint8)
        image = cv2.LUT(image, lookup)
        operations.append("gamma")

    cache_settings = (
        "opencv-local-v1"
        f"|blur={QUALITY_BLUR_THRESHOLD}"
        f"|light={QUALITY_LOW_LIGHT_THRESHOLD}"
        f"|noise={QUALITY_NOISE_THRESHOLD}"
        "|clahe=2.0,4x4|nlm=4,4,7,21|unsharp=1.25,-0.25|gamma=1.15"
    )
    raw_hash = hashlib.sha256(original.tobytes() + cache_settings.encode("ascii")).hexdigest()
    if operations:
        variant_name = "+".join(operations)
        cached_path = _cache_image(image, raw_hash, variant_name)
        candidates.append(
            {
                "variant": variant_name,
                "image": image,
                "path": cached_path,
                "operations": operations,
                "metrics": metrics,
            }
        )

    if metrics["width"] < 120.0:
        scale = max(2.0, min(4.0, 120.0 / max(1.0, metrics["width"])))
        upscaled = cv2.resize(
            original,
            (int(round(original.shape[1] * scale)), int(round(original.shape[0] * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
        candidates.append(
            {
                "variant": "upscaled_cubic",
                "image": upscaled,
                "path": _cache_image(upscaled, raw_hash, "upscaled_cubic"),
                "operations": ["cubic_upscale"],
                "metrics": metrics,
            }
        )
    return candidates


def validate_plate_format(text: str, patterns: Sequence[str] = PLATE_FORMAT_PATTERNS) -> bool:
    normalized = re.sub(r"[^A-Z0-9]", "", (text or "").upper())
    try:
        return any(re.fullmatch(pattern, normalized) is not None for pattern in patterns)
    except re.error as exc:
        raise ValueError(f"Invalid configured plate format regex: {exc}") from exc


def temporal_vote(
    readings: Iterable[Dict[str, Any]],
    min_agreeing_frames: int,
) -> Dict[str, Any]:
    """Vote per character, weighting original crops at least as strongly as variants."""
    rows = [dict(r) for r in readings if r.get("text")]
    if not rows:
        return {
            "final_text": None,
            "status": "Unable to recognize",
            "confidence": 0.0,
            "candidates": [],
            "agreeing_frames": 0,
        }

    lengths: Dict[int, float] = {}
    for row in rows:
        text = re.sub(r"[^A-Z0-9]", "", str(row["text"]).upper())
        weight = max(0.01, float(row.get("confidence") or 0.0))
        weight *= max(0.1, float(row.get("quality_weight") or 1.0))
        if row.get("variant") == "original":
            weight = max(weight, float(row.get("confidence") or 0.0))
        lengths[len(text)] = lengths.get(len(text), 0.0) + weight
        row["_vote_text"] = text
        row["_vote_weight"] = weight
    best_length = max(lengths, key=lengths.get)
    length_rows = [r for r in rows if len(r["_vote_text"]) == best_length]
    voted: List[str] = []
    tied = False
    for index in range(best_length):
        weights: Dict[str, float] = {}
        for row in length_rows:
            char = row["_vote_text"][index]
            weights[char] = weights.get(char, 0.0) + row["_vote_weight"]
        ranked = sorted(weights.items(), key=lambda item: (-item[1], item[0]))
        if len(ranked) > 1 and abs(ranked[0][1] - ranked[1][1]) < 1e-8:
            tied = True
        voted.append(ranked[0][0])
    final_text = "".join(voted)
    observed_candidate = any(row["_vote_text"] == final_text for row in length_rows)
    agreeing = {
        int(row.get("frame", -1))
        for row in length_rows
        if row["_vote_text"] == final_text
    }
    confidence = round(
        sum(float(r.get("confidence") or 0.0) for r in length_rows) / max(1, len(length_rows)),
        4,
    )
    candidate_counts: Dict[str, float] = {}
    for row in rows:
        candidate_counts[row["_vote_text"]] = candidate_counts.get(row["_vote_text"], 0.0) + row["_vote_weight"]
    if not observed_candidate:
        final_text = max(candidate_counts.items(), key=lambda item: item[1])[0]
        agreeing = {
            int(row.get("frame", -1))
            for row in rows
            if row["_vote_text"] == final_text
        }
    valid = observed_candidate and validate_plate_format(final_text)
    status = (
        "High confidence"
        if valid and not tied and len(agreeing) >= max(1, int(min_agreeing_frames))
        else "Needs review"
    )
    top_candidates = [
        {"text": text, "weight": round(weight, 4)}
        for text, weight in sorted(candidate_counts.items(), key=lambda item: -item[1])[:5]
    ]
    for row in rows:
        row.pop("_vote_text", None)
        row.pop("_vote_weight", None)
    return {
        "final_text": final_text,
        "status": status,
        "confidence": confidence,
        "candidates": top_candidates,
        "agreeing_frames": len(agreeing),
    }

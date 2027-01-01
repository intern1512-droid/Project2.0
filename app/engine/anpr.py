"""Automatic Number Plate Recognition (ANPR) detector, preprocessor, validator, and voter."""

from __future__ import annotations

import logging
import hashlib
import re
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Protocol, Sequence, Tuple

import cv2
import numpy as np

from app.config import (
    ANPR_BLUR_THRESHOLD,
    ANPR_FRAME_INTERVAL,
    ANPR_LOW_CONFIDENCE_THRESHOLD,
    ANPR_MIN_CROP_AREA,
    ANPR_MIN_CROP_HEIGHT,
    ANPR_MIN_CROP_WIDTH,
    ANPR_OCR_ENGINE,
    ANPR_PLATE_CONFIDENCE,
    ANPR_VEHICLE_CLASSES,
    PLATE_AUTO_ENHANCE_DEFAULT,
    PLATE_MIN_AGREEING_FRAMES,
    PLATE_FORMAT_PATTERNS,
    PLATE_TOP_CROPS_PER_TRACK,
    PLATE_MODEL_PATH,
)
from app.engine.ocr_engine import BaseOcrEngine, OcrResult, create_ocr_engine
from app.services.plate_recovery import enhancement_candidates, plate_quality_metrics, temporal_vote

logger = logging.getLogger(__name__)

# Limits on Gemini API usage.
GEMINI_MAX_READS = 6  # per tracked vehicle
GEMINI_MIN_PLATE_WIDTH = 40  # pixels

# Second pass for speeding vehicles.
REREAD_VIEWS = 10  # vehicle frames kept per track
REREAD_FRAMES = 5  # plate readings (API lookups) per speeding vehicle

# Indian license plate patterns:
# 1. Standard state format: e.g., MH12AB1234, DL01C1234, KA05MXA9999
INDIAN_STANDARD_PLATE_RE = re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}$")
# 2. Bharat (BH) series: e.g., 22BH1234AA, 23BH5678A
INDIAN_BH_PLATE_RE = re.compile(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$")

_DIGIT_TO_LETTER = {"0": "O", "1": "I", "8": "B", "5": "S"}
_LETTER_TO_DIGIT = {"O": "0", "I": "1", "B": "8", "S": "5"}
try:
    PLATE_FORMAT_REGEXES = tuple(re.compile(pattern) for pattern in PLATE_FORMAT_PATTERNS)
except re.error as exc:
    raise ValueError(f"Invalid PLATE_FORMAT_PATTERNS configuration: {exc}") from exc


@dataclass
class PlateDetection:
    """Single detected license plate bounding box within a vehicle crop."""

    bbox: List[int]  # [x1, y1, x2, y2] relative to the vehicle crop
    confidence: float
    label: str = "plate"


@dataclass
class PlateReadingRecord:
    """Individual frame-level plate OCR reading for persistence and voting."""

    track_id: int
    frame: int
    raw_text: str
    cleaned_text: str
    confidence: float
    crop_path: Optional[str]
    is_valid_format: bool
    timestamp_sec: float = 0.0
    plate_view: str = "unknown"  # 'front', 'rear', or 'unknown'
    det_confidence: float = 0.0
    sharpness: float = 0.0
    crop_width: int = 0
    crop_height: int = 0
    clarity_score: float = 0.0
    variant: str = "original"
    normalized: bool = False
    crop_id: Optional[str] = None
    original_crop_path: Optional[str] = None
    enhanced_crop_path: Optional[str] = None


@dataclass
class _PlateTrack:
    plate_id: int
    vehicle_track_id: int
    bbox: List[int]
    last_frame: int


class PlateDetectorProtocol(Protocol):
    """Protocol allowing custom or mock plate detectors in tests."""

    @property
    def is_available(self) -> bool: ...

    def detect_plates(self, vehicle_crop: np.ndarray) -> List[PlateDetection]: ...


class YoloPlateDetector:
    """Second YOLO model dedicated to license plate localization."""

    def __init__(
        self,
        model_path: str = PLATE_MODEL_PATH,
        conf: float = ANPR_PLATE_CONFIDENCE,
        imgsz: int = 320,
    ) -> None:
        self.model_path = (model_path or "").strip()
        self.conf = conf
        self.imgsz = imgsz
        self._model = None
        self._load_attempted = False
        self._load_error: Optional[str] = None
        self.device: int | str = "cpu"

    @property
    def is_available(self) -> bool:
        if self._model is not None:
            return True
        if self._load_attempted:
            return False
        if not self.model_path:
            return False
        path = Path(self.model_path)
        return path.exists() and path.is_file()

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        if self._load_attempted:
            return False
        self._load_attempted = True

        if not self.model_path:
            return False
        path = Path(self.model_path)
        if not path.exists() or not path.is_file():
            self._load_error = f"Plate model weights not found at '{self.model_path}'."
            logger.warning("%s Skipping ANPR plate detection.", self._load_error)
            return False

        try:
            import torch
            from ultralytics import YOLO

            self.device = 0 if torch.cuda.is_available() else "cpu"
            logger.info(
                "License plate detector using %s.",
                "CUDA GPU" if self.device == 0 else "CPU",
            )
            self._model = YOLO(str(path))
            return True
        except Exception as exc:
            self._load_error = f"Failed to load plate YOLO model '{self.model_path}': {exc}"
            logger.warning("%s Skipping ANPR plate detection.", self._load_error)
            return False

    def release(self) -> None:
        """Release model memory after a video job completes."""
        self._model = None
        self._load_attempted = False
        self._load_error = None

    def detect_plates(self, vehicle_crop: np.ndarray) -> List[PlateDetection]:
        """Run license-plate YOLO detection inside a cropped vehicle image."""
        if vehicle_crop is None or vehicle_crop.size == 0:
            return []
        if not self._ensure_loaded():
            return []

        results = self._model.predict(
            source=vehicle_crop,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            max_det=5,
            verbose=False,
        )
        if not results:
            return []
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy_list = boxes.xyxy.cpu().numpy().tolist()
        conf_list = boxes.conf.cpu().numpy().tolist()
        cls_list = (
            boxes.cls.cpu().numpy().astype(int).tolist()
            if getattr(boxes, "cls", None) is not None
            else [0] * len(xyxy_list)
        )
        names = getattr(self._model, "names", {}) or {}
        h, w = vehicle_crop.shape[:2]

        detections: List[PlateDetection] = []
        for xyxy, c, cls_id in zip(xyxy_list, conf_list, cls_list):
            x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
            x1 = max(0, min(w - 1, x1))
            y1 = max(0, min(h - 1, y1))
            x2 = max(0, min(w, x2))
            y2 = max(0, min(h, y2))
            if x2 <= x1 or y2 <= y1:
                continue
            label = str(names.get(cls_id, "plate")) if isinstance(names, dict) else "plate"
            detections.append(
                PlateDetection(
                    bbox=[x1, y1, x2, y2],
                    confidence=round(float(c), 4),
                    label=label,
                )
            )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections


def clean_plate_text(raw_text: str) -> str:
    """Uppercase and strip spaces and non-alphanumeric symbols."""
    return re.sub(r"[^A-Z0-9]", "", (raw_text or "").upper())


def _apply_char_map(segment: str, mapping: Dict[str, str]) -> str:
    return "".join(mapping.get(ch, ch) for ch in segment)


def is_valid_indian_plate(text: str) -> bool:
    """Return True if text matches one of the configured plate formats."""
    if not text:
        return False
    return any(pattern.fullmatch(text) is not None for pattern in PLATE_FORMAT_REGEXES)


_STATE_CODES = frozenset(
    "AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ "
    "NL OD OR PB PY RJ SK TG TN TR TS UA UK UP WB".split()
)
# Letters the reader often mistakes, keyed by (position, letter read).
_STATE_FIXES = {(0, "W"): "M", (0, "N"): "M", (0, "H"): "M", (1, "M"): "H", (1, "N"): "H"}


def _fix_state_code(plate: str) -> str:
    """Repair an impossible state code only when exactly one known code fits."""
    code = plate[:2]
    if code in _STATE_CODES:
        return plate
    options = set()
    for (position, seen), actual in _STATE_FIXES.items():
        if code[position] == seen:
            candidate = code[:position] + actual + code[position + 1:]
            if candidate in _STATE_CODES:
                options.add(candidate)
    return options.pop() + plate[2:] if len(options) == 1 else plate


def correct_indian_plate_ocr(cleaned_text: str) -> str:
    """Apply position-aware OCR confusion correction (0/O, 1/I, 8/B, 5/S) for Indian plates."""
    s = clean_plate_text(cleaned_text)
    if not s:
        return ""

    # Check BH series (9 or 10 chars: YY BH NNNN X[X])
    if len(s) in (9, 10):
        bh_mid = _apply_char_map(s[2:4], _DIGIT_TO_LETTER)
        if bh_mid == "BH":
            bh_candidate = (
                _apply_char_map(s[0:2], _LETTER_TO_DIGIT)
                + "BH"
                + _apply_char_map(s[4:8], _LETTER_TO_DIGIT)
                + _apply_char_map(s[8:], _DIGIT_TO_LETTER)
            )
            if INDIAN_BH_PLATE_RE.match(bh_candidate):
                return bh_candidate

    # Check Standard Indian format (9..11 chars: LL NN L{1,3} NNNN)
    if 9 <= len(s) <= 11:
        std_candidate = (
            _apply_char_map(s[0:2], _DIGIT_TO_LETTER)
            + _apply_char_map(s[2:4], _LETTER_TO_DIGIT)
            + _apply_char_map(s[4:-4], _DIGIT_TO_LETTER)
            + _apply_char_map(s[-4:], _LETTER_TO_DIGIT)
        )
        if INDIAN_STANDARD_PLATE_RE.match(std_candidate):
            return _fix_state_code(std_candidate)

    return s


def postprocess_plate_text(raw_text: str) -> Tuple[str, bool]:
    """Normalize OCR text, correct Indian plate confusions, and validate format."""
    cleaned = clean_plate_text(raw_text)
    if not cleaned:
        return "", False
    corrected = correct_indian_plate_ocr(cleaned)
    return corrected, is_valid_indian_plate(corrected)


def compute_sharpness_laplacian(image: np.ndarray) -> float:
    """Compute Laplacian variance as a sharpness metric (higher = sharper)."""
    if image is None or image.size == 0:
        return 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_crop_clarity_score(
    crop: np.ndarray,
    det_confidence: float = 1.0,
    sharpness: Optional[float] = None,
) -> Dict[str, float]:
    """Score frame/crop clarity from plate size, Laplacian blur sharpness, and detector confidence."""
    if crop is None or crop.size == 0:
        return {
            "clarity_score": 0.0,
            "sharpness": 0.0,
            "crop_width": 0.0,
            "crop_height": 0.0,
            "crop_area": 0.0,
        }
    h, w = crop.shape[:2]
    area = float(w * h)
    sharp = compute_sharpness_laplacian(crop) if sharpness is None else float(sharpness)

    size_score = min(1.0, area / 4000.0)
    blur_score = min(1.0, max(0.0, sharp) / 250.0)
    conf_score = max(0.0, min(1.0, float(det_confidence)))
    clarity = round(0.35 * size_score + 0.35 * blur_score + 0.30 * conf_score, 4)
    return {
        "clarity_score": clarity,
        "sharpness": round(sharp, 2),
        "crop_width": float(w),
        "crop_height": float(h),
        "crop_area": area,
    }


def is_crop_acceptable(
    crop: np.ndarray,
    min_width: int = ANPR_MIN_CROP_WIDTH,
    min_height: int = ANPR_MIN_CROP_HEIGHT,
    min_area: int = ANPR_MIN_CROP_AREA,
    blur_threshold: float = ANPR_BLUR_THRESHOLD,
    det_confidence: float = 1.0,
    min_det_confidence: float = 0.0,
) -> Tuple[bool, str]:
    """Skip tiny, blurry, or low-confidence plate crops before running OCR."""
    if crop is None or crop.size == 0:
        return False, "empty"
    if float(det_confidence) < float(min_det_confidence):
        return False, f"low_conf ({det_confidence:.2f})"
    h, w = crop.shape[:2]
    if w < min_width or h < min_height or (w * h) < min_area:
        return False, f"tiny ({w}x{h})"
    sharpness = compute_sharpness_laplacian(crop)
    if sharpness < blur_threshold:
        return False, f"blurry (var={sharpness:.1f})"
    return True, "ok"


def classify_plate_view(
    centroids: Sequence[Tuple[float, float]],
    areas: Sequence[float],
    plate_label: Optional[str] = None,
) -> str:
    """Infer whether the visible plate is 'front', 'rear', or 'unknown'.

    Uses explicit detector labels when available (e.g. 'front_plate'/'rear_plate'),
    otherwise uses recent camera-relative vehicle motion (approaching vs receding)
    and bounding-box scale trend.
    """
    lbl = (plate_label or "").strip().lower()
    if "front" in lbl:
        return "front"
    if "rear" in lbl or "back" in lbl:
        return "rear"

    if len(centroids) < 2 or len(areas) < 2:
        return "unknown"

    dy = float(centroids[-1][1]) - float(centroids[0][1])
    prev_area = max(1.0, float(areas[0]))
    area_ratio = (float(areas[-1]) - prev_area) / prev_area

    # Approaching camera -> moving downward (+y) and/or bbox growing -> front plate visible
    if dy >= 6.0 or (area_ratio >= 0.08 and dy >= -2.0):
        return "front"
    # Receding from camera -> moving upward (-y) and/or bbox shrinking -> rear plate visible
    if dy <= -6.0 or (area_ratio <= -0.08 and dy <= 2.0):
        return "rear"
    return "unknown"


def preprocess_plate_crop(crop: np.ndarray, target_min_width: int = 240) -> np.ndarray:
    """Preprocess cropped plate image: upscale, grayscale, denoise, adaptive threshold."""
    if crop is None or crop.size == 0:
        return crop

    h, w = crop.shape[:2]
    upscaled = crop
    if w < target_min_width and w > 0:
        scale = min(4.0, float(target_min_width) / float(w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        upscaled = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY) if upscaled.ndim == 3 else upscaled
    denoised = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
    thresh = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )
    return thresh


def enlarge_plate_gray(crop: np.ndarray, target_min_width: int = 320) -> np.ndarray:
    """Enlarged grayscale plate that keeps the soft letter edges."""
    if crop is None or crop.size == 0:
        return crop
    h, w = crop.shape[:2]
    if 0 < w < target_min_width:
        scale = min(4.0, float(target_min_width) / float(w))
        crop = cv2.resize(crop, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop


class PlateVoteAggregator:
    """Collects per-frame OCR readings for each track ID and votes by frequency x confidence."""

    def __init__(
        self,
        low_confidence_threshold: float = ANPR_LOW_CONFIDENCE_THRESHOLD,
    ) -> None:
        self.low_confidence_threshold = low_confidence_threshold
        self._readings: Dict[int, List[PlateReadingRecord]] = defaultdict(list)

    def add_reading(self, record: PlateReadingRecord) -> None:
        self._readings[record.track_id].append(record)

    def remove_crop(self, track_id: int, crop_id: str) -> None:
        self._readings[track_id] = [
            record
            for record in self._readings.get(track_id, [])
            if record.crop_id != crop_id
        ]

    def get_readings(self, track_id: int) -> List[PlateReadingRecord]:
        return list(self._readings.get(track_id, []))

    def get_all_readings(self) -> Dict[int, List[PlateReadingRecord]]:
        return {tid: list(recs) for tid, recs in self._readings.items()}

    def get_best_plate(
        self, track_id: int, view: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Vote across readings for track_id (optionally filtered by view) by frequency x confidence."""
        records = [
            r
            for r in self._readings.get(track_id, [])
            if r.cleaned_text and (view is None or r.plate_view == view)
        ]
        if not records:
            return None

        grouped: Dict[str, List[PlateReadingRecord]] = defaultdict(list)
        for rec in records:
            grouped[rec.cleaned_text].append(rec)

        best_text = ""
        best_key: Tuple[float, int, float] = (-1.0, -1, -1.0)
        best_avg_conf = 0.0
        best_valid = False
        best_crop_path: Optional[str] = None
        best_timestamp_sec: Optional[float] = None
        best_clarity = 0.0
        best_freq = 0

        for text, group in grouped.items():
            freq = len(group)
            avg_conf = sum(r.confidence for r in group) / float(freq)
            # Frequency x confidence (= sum of confidences for this candidate)
            vote_score = float(freq) * avg_conf
            valid = any(r.is_valid_format for r in group)
            key = (round(vote_score, 6), 1 if valid else 0, avg_conf)
            if key > best_key:
                best_key = key
                best_text = text
                best_avg_conf = avg_conf
                best_valid = valid
                best_freq = freq
                # Select the clearest frame (size, blur, confidence) among matching readings
                with_crop = [r for r in group if r.crop_path]
                clearest_pool = with_crop if with_crop else group
                clearest = max(clearest_pool, key=lambda r: (r.clarity_score, r.confidence))
                best_crop_path = clearest.crop_path
                best_timestamp_sec = round(float(clearest.timestamp_sec), 3)
                best_clarity = round(float(clearest.clarity_score), 4)

        voted = temporal_vote(
            [
                {
                    "frame": record.frame,
                    "text": record.cleaned_text,
                    "confidence": record.confidence,
                    "variant": record.variant,
                    "quality_weight": max(0.1, record.clarity_score),
                }
                for record in records
            ],
            min_agreeing_frames=PLATE_MIN_AGREEING_FRAMES,
        )
        if voted["final_text"]:
            best_text = voted["final_text"]
            best_valid = is_valid_indian_plate(best_text)
        conf_rounded = round(
            max(0.0, min(1.0, min(best_avg_conf, float(voted["confidence"])))), 4
        )
        if conf_rounded < self.low_confidence_threshold and voted["status"] == "High confidence":
            voted["status"] = "Needs review"
        uncertain = voted["status"] != "High confidence"

        views_present = {r.plate_view for r in records if r.plate_view in ("front", "rear")}
        if "front" in views_present and "rear" in views_present:
            detected_view = "front+rear"
        elif "front" in views_present:
            detected_view = "front"
        elif "rear" in views_present:
            detected_view = "rear"
        else:
            detected_view = "unknown"

        result: Dict[str, Any] = {
            "plate_text": best_text,
            "plate_confidence": conf_rounded,
            "plate_image_path": best_crop_path,
            "plate_uncertain": uncertain,
            "is_valid_format": best_valid,
            "reading_count": best_freq,
            "total_readings": len(records),
            "vote_score": round(best_key[0], 4),
            "plate_view": detected_view,
            "plate_timestamp_sec": best_timestamp_sec,
            "plate_clarity_score": best_clarity,
            "status": voted["status"],
            "candidates": voted["candidates"],
            "agreeing_frames": voted["agreeing_frames"],
            "normalized": any(
                record.normalized and record.cleaned_text == best_text for record in records
            ),
        }

        if view is None:
            front = self.get_best_plate(track_id, view="front")
            rear = self.get_best_plate(track_id, view="rear")
            result["front_plate"] = (
                {
                    "plate_text": front["plate_text"],
                    "plate_confidence": front["plate_confidence"],
                    "plate_image_path": front["plate_image_path"],
                    "plate_uncertain": front["plate_uncertain"],
                    "timestamp_sec": front["plate_timestamp_sec"],
                    "clarity_score": front["plate_clarity_score"],
                }
                if front
                else None
            )
            result["rear_plate"] = (
                {
                    "plate_text": rear["plate_text"],
                    "plate_confidence": rear["plate_confidence"],
                    "plate_image_path": rear["plate_image_path"],
                    "plate_uncertain": rear["plate_uncertain"],
                    "timestamp_sec": rear["plate_timestamp_sec"],
                    "clarity_score": rear["plate_clarity_score"],
                }
                if rear
                else None
            )
        return result


def crop_region(frame: np.ndarray, bbox: List[int], pad: int = 2) -> np.ndarray:
    """Safely crop [x1, y1, x2, y2] from frame with optional padding."""
    if frame is None or frame.size == 0:
        return np.empty((0, 0, 3), dtype=np.uint8)
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)
    if x2 <= x1 or y2 <= y1:
        return np.empty((0, 0, 3), dtype=np.uint8)
    return frame[y1:y2, x1:x2]


class PlateDetectionTracker:
    """Detect, associate, and save plate crops without reading plate text."""

    def __init__(
        self,
        plates_dir: Optional[Path] = None,
        plate_detector: Optional[PlateDetectorProtocol] = None,
        frame_interval: int = ANPR_FRAME_INTERVAL,
        max_age_frames: int = 30,
        match_iou_threshold: float = 0.1,
    ) -> None:
        self.plates_dir = Path(plates_dir) if plates_dir is not None else None
        self.plate_detector: PlateDetectorProtocol = plate_detector or YoloPlateDetector()
        self.frame_interval = max(1, int(frame_interval))
        self.max_age_frames = max(1, int(max_age_frames))
        self.match_iou_threshold = max(0.0, min(1.0, float(match_iou_threshold)))
        self._vehicle_seen_counts: Dict[int, int] = defaultdict(int)
        self._tracks: Dict[int, _PlateTrack] = {}
        self._next_plate_id = 1
        self.detections: List[Dict[str, Any]] = []

    @property
    def enabled(self) -> bool:
        return bool(self.plate_detector and self.plate_detector.is_available)

    @property
    def unique_plate_count(self) -> int:
        return self._next_plate_id - 1

    def release_model(self) -> None:
        release = getattr(self.plate_detector, "release", None)
        if callable(release):
            release()

    @staticmethod
    def _iou(first: List[int], second: List[int]) -> float:
        x1 = max(first[0], second[0])
        y1 = max(first[1], second[1])
        x2 = min(first[2], second[2])
        y2 = min(first[3], second[3])
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        if intersection == 0:
            return 0.0
        first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
        second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
        union = first_area + second_area - intersection
        return intersection / union if union else 0.0

    def process_vehicle(
        self,
        frame: np.ndarray,
        frame_index: int,
        vehicle_track_id: int,
        class_name: str,
        vehicle_bbox: List[int],
        timestamp_sec: float,
    ) -> List[Dict[str, Any]]:
        """Return frame-level plate detections with stable IDs for a tracked vehicle."""
        if class_name not in {"car", "motorcycle"} or not self.enabled:
            return []

        seen_idx = self._vehicle_seen_counts[vehicle_track_id]
        self._vehicle_seen_counts[vehicle_track_id] += 1
        if seen_idx % self.frame_interval != 0:
            return []

        vehicle_crop = crop_region(frame, vehicle_bbox, pad=0)
        if vehicle_crop.size == 0:
            return []

        vehicle_x, vehicle_y = vehicle_bbox[:2]
        detections = []
        for detection in self.plate_detector.detect_plates(vehicle_crop):
            x1, y1, x2, y2 = detection.bbox
            bbox = [
                vehicle_x + x1,
                vehicle_y + y1,
                vehicle_x + x2,
                vehicle_y + y2,
            ]
            crop = crop_region(frame, bbox, pad=2)
            if crop.size == 0:
                continue
            detections.append((bbox, crop, detection.confidence))

        if not detections:
            return []

        active_tracks = [
            track
            for track in self._tracks.values()
            if track.vehicle_track_id == vehicle_track_id
            and frame_index - track.last_frame <= self.max_age_frames
        ]
        candidate_matches = sorted(
            (
                (self._iou(track.bbox, detection[0]), track.plate_id, index)
                for track in active_tracks
                for index, detection in enumerate(detections)
            ),
            reverse=True,
        )
        matched_tracks: Dict[int, int] = {}
        used_plate_ids = set()
        used_detection_indices = set()
        for overlap, plate_id, detection_index in candidate_matches:
            if (
                overlap < self.match_iou_threshold
                or plate_id in used_plate_ids
                or detection_index in used_detection_indices
            ):
                continue
            matched_tracks[detection_index] = plate_id
            used_plate_ids.add(plate_id)
            used_detection_indices.add(detection_index)

        observations: List[Dict[str, Any]] = []
        for index, (bbox, crop, confidence) in enumerate(detections):
            plate_id = matched_tracks.get(index)
            if plate_id is None:
                plate_id = self._next_plate_id
                self._next_plate_id += 1
                self._tracks[plate_id] = _PlateTrack(
                    plate_id=plate_id,
                    vehicle_track_id=vehicle_track_id,
                    bbox=bbox,
                    last_frame=frame_index,
                )
            else:
                track = self._tracks[plate_id]
                track.bbox = bbox
                track.last_frame = frame_index

            crop_path: Optional[str] = None
            if self.plates_dir is not None:
                self.plates_dir.mkdir(parents=True, exist_ok=True)
                crop_file = self.plates_dir / f"plate_{plate_id}_f{frame_index}.jpg"
                if not cv2.imwrite(str(crop_file), crop):
                    raise OSError(f"Could not save plate crop to '{crop_file}'.")
                crop_path = str(crop_file)

            observations.append(
                {
                    "plate_id": plate_id,
                    "vehicle_track_id": vehicle_track_id,
                    "vehicle_class": class_name,
                    "frame": int(frame_index),
                    "timestamp_sec": round(float(timestamp_sec), 3),
                    "confidence": round(float(confidence), 4),
                    "bbox": bbox,
                    "crop_path": crop_path,
                }
            )
        self.detections.extend(observations)
        return observations


class AnprProcessor:
    """Coordinates vehicle plate detection, preprocessing, OCR, crop saving, and voting."""

    def __init__(
        self,
        plates_dir: Optional[Path] = None,
        plate_detector: Optional[PlateDetectorProtocol] = None,
        ocr_engine: Optional[BaseOcrEngine] = None,
        frame_interval: int = ANPR_FRAME_INTERVAL,
        min_crop_width: int = ANPR_MIN_CROP_WIDTH,
        min_crop_height: int = ANPR_MIN_CROP_HEIGHT,
        min_crop_area: int = ANPR_MIN_CROP_AREA,
        blur_threshold: float = ANPR_BLUR_THRESHOLD,
        min_plate_confidence: float = ANPR_PLATE_CONFIDENCE,
        low_confidence_threshold: float = ANPR_LOW_CONFIDENCE_THRESHOLD,
        automatic_enhancement: bool = PLATE_AUTO_ENHANCE_DEFAULT,
        top_crops_per_track: int = PLATE_TOP_CROPS_PER_TRACK,
    ) -> None:
        self.plates_dir = Path(plates_dir) if plates_dir is not None else None
        self.plate_detector: PlateDetectorProtocol = plate_detector or YoloPlateDetector()
        self._ocr_engine = ocr_engine
        self.frame_interval = max(1, int(frame_interval))
        self.min_crop_width = min_crop_width
        self.min_crop_height = min_crop_height
        self.min_crop_area = min_crop_area
        self.blur_threshold = blur_threshold
        self.min_plate_confidence = min_plate_confidence
        self.automatic_enhancement = bool(automatic_enhancement)
        self.top_crops_per_track = max(1, int(top_crops_per_track))
        self.aggregator = PlateVoteAggregator(low_confidence_threshold=low_confidence_threshold)
        self.readings: List[PlateReadingRecord] = []
        self.crop_records: List[Dict[str, Any]] = []
        self.cache_paths: set[str] = set()
        self._selected_crops: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        self._crop_hashes: Dict[int, List[Tuple[str, str]]] = defaultdict(list)
        self._vehicle_seen_counts: Dict[int, int] = defaultdict(int)
        self._gemini_calls: Dict[int, int] = defaultdict(int)
        self._best_views: Dict[int, list] = {}
        self._track_centroids: Dict[int, Deque[Tuple[float, float]]] = defaultdict(lambda: deque(maxlen=10))
        self._track_areas: Dict[int, Deque[float]] = defaultdict(lambda: deque(maxlen=10))

    @property
    def enabled(self) -> bool:
        return bool(self.plate_detector and self.plate_detector.is_available)

    def _get_ocr(self) -> BaseOcrEngine:
        if self._ocr_engine is None:
            self._ocr_engine = create_ocr_engine(ANPR_OCR_ENGINE)
        return self._ocr_engine

    def release_model(self) -> None:
        """Release the plate detector model after processing."""
        release = getattr(self.plate_detector, "release", None)
        if callable(release):
            release()

    @staticmethod
    def _perceptual_hash(image: np.ndarray) -> str:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        small = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
        mean = float(np.mean(small))
        return "".join("1" if value >= mean else "0" for value in small.flatten())

    @staticmethod
    def _hash_distance(first: str, second: str) -> int:
        return sum(a != b for a, b in zip(first, second))

    def remember_vehicle(self, frame: np.ndarray, resized_shape, track_id: int, class_name: str,
                         bbox: List[int], frame_index: int, timestamp_sec: float) -> None:
        """Keep the sharpest, largest full-resolution views of each vehicle for a second pass."""
        if not self.enabled or class_name not in ANPR_VEHICLE_CLASSES:
            return
        sx = frame.shape[1] / float(resized_shape[1])
        sy = frame.shape[0] / float(resized_shape[0])
        x1, y1, x2, y2 = bbox
        crop = crop_region(frame, [int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)], pad=0)
        if crop.size == 0:
            return
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        score = float(cv2.Laplacian(gray, cv2.CV_64F).var()) * gray.size
        views = self._best_views.setdefault(track_id, [])
        if len(views) >= REREAD_VIEWS and score <= views[-1][0]:
            return
        ok, encoded = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if ok:
            views.append((score, frame_index, timestamp_sec, encoded))
            views.sort(key=lambda item: item[0], reverse=True)
            del views[REREAD_VIEWS:]

    def reread_vehicle(self, track_id: int) -> List[PlateReadingRecord]:
        """Read the plate again from the best stored views of one vehicle."""
        best = self.aggregator.get_best_plate(track_id)
        if best and best.get("is_valid_format") and not best.get("plate_uncertain"):
            return []
        already_read = {r.frame for r in self.aggregator.get_readings(track_id)}
        found = []
        for _score, frame_index, ts, encoded in self._best_views.get(track_id, []):
            if frame_index in already_read:
                continue
            vehicle = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            try:
                detections = self.plate_detector.detect_plates(vehicle)
            except Exception:
                logger.exception("Second-pass plate detection failed for track #%s.", track_id)
                continue
            if not detections:
                continue
            det = max(detections, key=lambda d: d.confidence)
            plate = crop_region(vehicle, det.bbox, pad=3)
            if plate.size == 0 or plate.shape[1] < GEMINI_MIN_PLATE_WIDTH:
                continue
            sharpness = float(cv2.Laplacian(cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            found.append((sharpness * plate.shape[1], sharpness, frame_index, ts, det, plate))

        records: List[PlateReadingRecord] = []
        for _rank, sharpness, frame_index, ts, det, plate in sorted(found, key=lambda f: f[0], reverse=True)[:REREAD_FRAMES]:
            try:
                result = self._read_plate(plate)
            except Exception:
                logger.exception("Second-pass OCR failed for track #%s.", track_id)
                continue
            text, valid = postprocess_plate_text(result.text)
            if not text:
                continue
            path = None
            if self.plates_dir is not None:
                self.plates_dir.mkdir(parents=True, exist_ok=True)
                file = self.plates_dir / f"reread_{track_id}_f{frame_index}.jpg"
                if cv2.imwrite(str(file), plate):
                    path = str(file)
            record = PlateReadingRecord(
                track_id=track_id, frame=frame_index, raw_text=result.text, cleaned_text=text,
                confidence=round(max(0.0, min(1.0, result.confidence * 0.8 + det.confidence * 0.2)), 4),
                crop_path=path, is_valid_format=valid, timestamp_sec=ts,
                det_confidence=float(det.confidence), sharpness=sharpness,
                crop_width=plate.shape[1], crop_height=plate.shape[0],
                clarity_score=min(1.0, plate.shape[1] / 200.0),
                normalized=clean_plate_text(result.text) != text, original_crop_path=path,
            )
            self.aggregator.add_reading(record)
            self.readings.append(record)
            records.append(record)
        return records

    def _read_plate(self, image: np.ndarray) -> OcrResult:
        """Read grayscale and black-and-white versions and keep the better result."""
        engine = self._get_ocr()
        if getattr(engine, "name", "") in ("gemini", "platerecognizer"):
            # One call, with the colour image, to limit API usage.
            return engine.recognize(image)
        results = [
            engine.recognize(enlarge_plate_gray(image)),
            engine.recognize(preprocess_plate_crop(image)),
        ]
        return max(results, key=lambda r: (postprocess_plate_text(r.text)[1], r.confidence))

    def process_vehicle(
        self,
        frame: np.ndarray,
        frame_index: int,
        track_id: int,
        class_name: str,
        vehicle_bbox: List[int],
        timestamp_sec: float = 0.0,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[PlateReadingRecord]]:
        """Select useful plate crops and OCR original plus optional local variants."""
        if class_name not in ANPR_VEHICLE_CLASSES:
            return None, None

        vx1, vy1, vx2, vy2 = vehicle_bbox
        self._track_centroids[track_id].append(((vx1 + vx2) / 2.0, (vy1 + vy2) / 2.0))
        self._track_areas[track_id].append(float(max(1, (vx2 - vx1) * (vy2 - vy1))))

        best_so_far = self.aggregator.get_best_plate(track_id)
        if not self.enabled:
            return best_so_far, None

        seen_idx = self._vehicle_seen_counts[track_id]
        self._vehicle_seen_counts[track_id] += 1
        if seen_idx % self.frame_interval != 0:
            return best_so_far, None

        use_gemini = getattr(self._get_ocr(), "name", "") in ("gemini", "platerecognizer")
        if use_gemini and self._gemini_calls[track_id] >= GEMINI_MAX_READS:
            return best_so_far, None

        veh_crop = crop_region(frame, vehicle_bbox, pad=0)
        if veh_crop.size == 0:
            return best_so_far, None

        try:
            plate_dets = self.plate_detector.detect_plates(veh_crop)
        except Exception:
            logger.exception(
                "Plate detector failed for vehicle track #%s frame %s.",
                track_id,
                frame_index,
            )
            return best_so_far, None
        if not plate_dets:
            return best_so_far, None

        candidates: List[Tuple[PlateDetection, np.ndarray, Dict[str, float]]] = []
        for det in plate_dets:
            crop = crop_region(veh_crop, det.bbox, pad=3)
            if (
                crop.size == 0
                or crop.shape[1] < 8
                or crop.shape[0] < 6
                or float(det.confidence) < self.min_plate_confidence
            ):
                continue
            metrics = compute_crop_clarity_score(crop, det_confidence=det.confidence)
            candidates.append((det, crop, metrics))

        if not candidates:
            return best_so_far, None

        candidates.sort(key=lambda item: item[2]["clarity_score"], reverse=True)
        top_plate, plate_crop, clarity_metrics = candidates[0]
        if use_gemini and plate_crop.shape[1] < GEMINI_MIN_PLATE_WIDTH:
            return best_so_far, None
        crop_hash = self._perceptual_hash(plate_crop)
        if any(
            self._hash_distance(crop_hash, prior_hash) <= 5
            for prior_hash, _prior_id in self._crop_hashes[track_id]
        ):
            return best_so_far, None

        crop_id = hashlib.sha256(
            f"{track_id}:{frame_index}".encode("ascii") + plate_crop.tobytes()
        ).hexdigest()[:24]
        selected = self._selected_crops[track_id]
        if len(selected) >= self.top_crops_per_track:
            weakest = min(selected, key=lambda row: row["quality_score"])
            if float(clarity_metrics["clarity_score"]) <= float(weakest["quality_score"]):
                return best_so_far, None
            selected.remove(weakest)
            self.aggregator.remove_crop(track_id, weakest["crop_id"])
            self.readings = [r for r in self.readings if r.crop_id != weakest["crop_id"]]
            self.crop_records = [r for r in self.crop_records if r.get("crop_id") != weakest["crop_id"]]
            Path(weakest["original_path"]).unlink(missing_ok=True)
            self._crop_hashes[track_id] = [
                (value, cid) for value, cid in self._crop_hashes[track_id]
                if cid != weakest["crop_id"]
            ]

        plate_view = classify_plate_view(
            self._track_centroids[track_id],
            self._track_areas[track_id],
            plate_label=getattr(top_plate, "label", None),
        )
        ts_val = round(float(timestamp_sec), 3)

        if self.plates_dir is None:
            return best_so_far, None
        original_dir = self.plates_dir / "original"
        original_dir.mkdir(parents=True, exist_ok=True)
        original_path = original_dir / f"track_{track_id}_f{frame_index}.jpg"
        if not cv2.imwrite(str(original_path), plate_crop):
            logger.error("Could not save original plate crop for track #%s frame %s.", track_id, frame_index)
            return best_so_far, None

        selected.append(
            {
                "crop_id": crop_id,
                "frame": frame_index,
                "quality_score": float(clarity_metrics["clarity_score"]),
                "original_path": str(original_path),
            }
        )
        self._crop_hashes[track_id].append((crop_hash, crop_id))
        crop_metrics = plate_quality_metrics(plate_crop)
        try:
            variants = enhancement_candidates(
                plate_crop,
                enabled=self.automatic_enhancement,
                original_path=str(original_path),
            )
        except Exception:
            logger.exception("Enhancement failed for plate crop %s; using original only.", crop_id)
            variants = [
                {
                    "variant": "original",
                    "image": plate_crop,
                    "path": str(original_path),
                    "operations": [],
                    "metrics": crop_metrics,
                }
            ]

        if use_gemini:
            self._gemini_calls[track_id] += 1
            variants = [v for v in variants if v["variant"] == "original"] or variants[:1]

        enhanced_paths: Dict[str, str] = {}
        self.crop_records.append(
            {
                "crop_id": crop_id,
                "track_id": track_id,
                "frame": frame_index,
                "timestamp_sec": ts_val,
                "original_path": str(original_path),
                "enhanced_paths": enhanced_paths,
                "quality_metrics": crop_metrics,
                "detector_confidence": float(top_plate.confidence),
                "crop_hash": crop_hash,
            }
        )
        first_record: Optional[PlateReadingRecord] = None
        for variant in variants:
            variant_name = str(variant["variant"])
            enhanced_path = variant.get("path") if variant_name != "original" else None
            if enhanced_path:
                enhanced_paths[variant_name] = str(enhanced_path)
                self.cache_paths.add(str(enhanced_path))
            try:
                ocr_res: OcrResult = self._read_plate(variant["image"])
            except Exception:
                logger.exception(
                    "OCR failed for track #%s frame %s variant %s.",
                    track_id,
                    frame_index,
                    variant_name,
                )
                continue
            cleaned_text, is_valid = postprocess_plate_text(ocr_res.text)
            if not cleaned_text:
                continue
            raw_cleaned = clean_plate_text(ocr_res.text)
            combined_conf = round(
                max(0.0, min(1.0, float(ocr_res.confidence) * 0.8 + float(top_plate.confidence) * 0.2)),
                4,
            )
            record = PlateReadingRecord(
                track_id=track_id,
                frame=frame_index,
                raw_text=ocr_res.text,
                cleaned_text=cleaned_text,
                confidence=combined_conf,
                crop_path=str(original_path),
                is_valid_format=is_valid,
                timestamp_sec=ts_val,
                plate_view=plate_view,
                det_confidence=float(top_plate.confidence),
                sharpness=float(clarity_metrics["sharpness"]),
                crop_width=int(clarity_metrics["crop_width"]),
                crop_height=int(clarity_metrics["crop_height"]),
                clarity_score=float(clarity_metrics["clarity_score"]),
                variant=variant_name,
                normalized=(raw_cleaned != cleaned_text),
                crop_id=crop_id,
                original_crop_path=str(original_path),
                enhanced_crop_path=str(enhanced_path) if enhanced_path else None,
            )
            self.aggregator.add_reading(record)
            self.readings.append(record)
            if first_record is None:
                first_record = record

        return self.aggregator.get_best_plate(track_id), first_record
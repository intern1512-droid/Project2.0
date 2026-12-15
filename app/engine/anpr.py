"""Automatic Number Plate Recognition (ANPR) detector, preprocessor, validator, and voter."""

from __future__ import annotations

import logging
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
    PLATE_MODEL_PATH,
)
from app.engine.ocr_engine import BaseOcrEngine, OcrResult, create_ocr_engine

logger = logging.getLogger(__name__)

# Indian license plate patterns:
# 1. Standard state format: e.g., MH12AB1234, DL01C1234, KA05MXA9999
INDIAN_STANDARD_PLATE_RE = re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}$")
# 2. Bharat (BH) series: e.g., 22BH1234AA, 23BH5678A
INDIAN_BH_PLATE_RE = re.compile(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$")

_DIGIT_TO_LETTER = {"0": "O", "1": "I", "8": "B", "5": "S"}
_LETTER_TO_DIGIT = {"O": "0", "I": "1", "B": "8", "S": "5"}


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

    @property
    def is_available(self) -> bool:
        if self._model is not None:
            return True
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
            from ultralytics import YOLO

            self._model = YOLO(str(path))
            return True
        except Exception as exc:
            self._load_error = f"Failed to load plate YOLO model '{self.model_path}': {exc}"
            logger.warning("%s Skipping ANPR plate detection.", self._load_error)
            return False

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
    """Return True if text matches standard Indian or BH series plate format."""
    if not text:
        return False
    return bool(INDIAN_STANDARD_PLATE_RE.match(text) or INDIAN_BH_PLATE_RE.match(text))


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
            return std_candidate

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

        conf_rounded = round(max(0.0, min(1.0, best_avg_conf)), 4)
        uncertain = (conf_rounded < self.low_confidence_threshold) or (not best_valid)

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
        self.aggregator = PlateVoteAggregator(low_confidence_threshold=low_confidence_threshold)
        self._vehicle_seen_counts: Dict[int, int] = defaultdict(int)
        self._track_centroids: Dict[int, Deque[Tuple[float, float]]] = defaultdict(lambda: deque(maxlen=10))
        self._track_areas: Dict[int, Deque[float]] = defaultdict(lambda: deque(maxlen=10))

    @property
    def enabled(self) -> bool:
        return bool(self.plate_detector and self.plate_detector.is_available)

    def _get_ocr(self) -> BaseOcrEngine:
        if self._ocr_engine is None:
            self._ocr_engine = create_ocr_engine(ANPR_OCR_ENGINE)
        return self._ocr_engine

    def process_vehicle(
        self,
        frame: np.ndarray,
        frame_index: int,
        track_id: int,
        class_name: str,
        vehicle_bbox: List[int],
        timestamp_sec: float = 0.0,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[PlateReadingRecord]]:
        """Attempt plate detection + OCR on a tracked vehicle every Nth appearance."""
        if class_name not in ANPR_VEHICLE_CLASSES:
            return None, None

        # Always update motion/scale history so front/rear view classification is accurate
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

        veh_crop = crop_region(frame, vehicle_bbox, pad=0)
        if veh_crop.size == 0:
            return best_so_far, None

        plate_dets = self.plate_detector.detect_plates(veh_crop)
        if not plate_dets:
            return best_so_far, None

        # Rank detected plate candidates by clarity (size + blur + confidence) and skip unclear ones
        candidates: List[Tuple[PlateDetection, np.ndarray, Dict[str, float]]] = []
        for det in plate_dets:
            crop = crop_region(veh_crop, det.bbox, pad=3)
            ok, _reason = is_crop_acceptable(
                crop,
                min_width=self.min_crop_width,
                min_height=self.min_crop_height,
                min_area=self.min_crop_area,
                blur_threshold=self.blur_threshold,
                det_confidence=det.confidence,
                min_det_confidence=self.min_plate_confidence,
            )
            if not ok:
                continue
            metrics = compute_crop_clarity_score(crop, det_confidence=det.confidence)
            candidates.append((det, crop, metrics))

        if not candidates:
            return best_so_far, None

        candidates.sort(key=lambda item: item[2]["clarity_score"], reverse=True)
        top_plate, plate_crop, clarity_metrics = candidates[0]

        preprocessed = preprocess_plate_crop(plate_crop)
        try:
            ocr_res: OcrResult = self._get_ocr().recognize(preprocessed)
        except Exception as exc:
            logger.warning("OCR failed for track #%s frame %s: %s", track_id, frame_index, exc)
            return best_so_far, None

        cleaned_text, is_valid = postprocess_plate_text(ocr_res.text)
        if not cleaned_text:
            return best_so_far, None

        combined_conf = round(
            max(0.0, min(1.0, float(ocr_res.confidence) * 0.8 + float(top_plate.confidence) * 0.2)),
            4,
        )
        plate_view = classify_plate_view(
            self._track_centroids[track_id],
            self._track_areas[track_id],
            plate_label=getattr(top_plate, "label", None),
        )
        ts_val = round(float(timestamp_sec), 3)

        saved_crop_path: Optional[str] = None
        if self.plates_dir is not None:
            self.plates_dir.mkdir(parents=True, exist_ok=True)
            crop_file = self.plates_dir / (
                f"track_{track_id}_{plate_view}_t{ts_val:07.3f}s_f{frame_index}.jpg"
            )
            cv2.imwrite(str(crop_file), plate_crop)
            saved_crop_path = str(crop_file)

        record = PlateReadingRecord(
            track_id=track_id,
            frame=frame_index,
            raw_text=ocr_res.text,
            cleaned_text=cleaned_text,
            confidence=combined_conf,
            crop_path=saved_crop_path,
            is_valid_format=is_valid,
            timestamp_sec=ts_val,
            plate_view=plate_view,
            det_confidence=float(top_plate.confidence),
            sharpness=float(clarity_metrics["sharpness"]),
            crop_width=int(clarity_metrics["crop_width"]),
            crop_height=int(clarity_metrics["crop_height"]),
            clarity_score=float(clarity_metrics["clarity_score"]),
        )
        self.aggregator.add_reading(record)
        return self.aggregator.get_best_plate(track_id), record

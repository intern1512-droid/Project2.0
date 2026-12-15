"""Swappable OCR engine abstraction for Automatic Number Plate Recognition (ANPR)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from app.config import ANPR_OCR_ENGINE


@dataclass
class OcrResult:
    """Normalized OCR output for a single cropped plate image."""

    text: str
    confidence: float


class BaseOcrEngine(ABC):
    """Abstract OCR interface so EasyOCR, PaddleOCR, or mock engines can be swapped."""

    name: str = "base"

    @abstractmethod
    def recognize(self, image: np.ndarray) -> OcrResult:
        """Read text from a preprocessed plate image and return (text, confidence)."""


class EasyOcrEngine(BaseOcrEngine):
    """EasyOCR implementation with lazy model initialization."""

    name = "easyocr"
    ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

    def __init__(self, languages: Optional[List[str]] = None, gpu: Optional[bool] = None) -> None:
        self.languages = languages or ["en"]
        self._gpu = gpu
        self._reader = None

    def _get_reader(self):
        if self._reader is None:
            import easyocr
            import torch

            use_gpu = torch.cuda.is_available() if self._gpu is None else bool(self._gpu)
            self._reader = easyocr.Reader(self.languages, gpu=use_gpu, verbose=False)
        return self._reader

    def recognize(self, image: np.ndarray) -> OcrResult:
        if image is None or image.size == 0:
            return OcrResult(text="", confidence=0.0)

        reader = self._get_reader()
        detections = reader.readtext(
            image,
            detail=1,
            paragraph=False,
            allowlist=self.ALLOWLIST,
        )
        if not detections:
            return OcrResult(text="", confidence=0.0)

        # Sort left-to-right (with top-to-bottom tie-break for 2-line plates)
        def _sort_key(det) -> Tuple[int, float]:
            box = det[0]
            min_x = float(min(pt[0] for pt in box))
            min_y = float(min(pt[1] for pt in box))
            row_band = int(min_y // max(12.0, image.shape[0] * 0.35))
            return (row_band, min_x)

        ordered = sorted(detections, key=_sort_key)
        parts: List[str] = []
        weighted_conf = 0.0
        total_chars = 0
        for _box, txt, conf in ordered:
            cleaned = "".join(ch for ch in str(txt).upper() if ch.isalnum())
            if not cleaned:
                continue
            parts.append(cleaned)
            c_val = max(0.0, min(1.0, float(conf)))
            weighted_conf += c_val * len(cleaned)
            total_chars += len(cleaned)

        if not parts or total_chars == 0:
            return OcrResult(text="", confidence=0.0)

        return OcrResult(
            text="".join(parts),
            confidence=round(weighted_conf / total_chars, 4),
        )


class PaddleOcrEngine(BaseOcrEngine):
    """Swappable PaddleOCR adapter (requires optional `paddleocr` package)."""

    name = "paddleocr"

    def __init__(self, lang: str = "en") -> None:
        self.lang = lang
        self._ocr = None

    def _get_ocr(self):
        if self._ocr is None:
            try:
                from paddleocr import PaddleOCR
            except ImportError as exc:
                raise ImportError(
                    "PaddleOCR is not installed. Install `paddleocr` and `paddlepaddle` "
                    "or set ANPR_OCR_ENGINE=easyocr in .env."
                ) from exc
            self._ocr = PaddleOCR(use_angle_cls=True, lang=self.lang, show_log=False)
        return self._ocr

    def recognize(self, image: np.ndarray) -> OcrResult:
        if image is None or image.size == 0:
            return OcrResult(text="", confidence=0.0)

        ocr = self._get_ocr()
        raw = ocr.ocr(image, cls=True)
        if not raw or not raw[0]:
            return OcrResult(text="", confidence=0.0)

        parts: List[str] = []
        weighted_conf = 0.0
        total_chars = 0
        for line in raw[0]:
            if not line or len(line) < 2:
                continue
            txt, conf = line[1]
            cleaned = "".join(ch for ch in str(txt).upper() if ch.isalnum())
            if not cleaned:
                continue
            parts.append(cleaned)
            c_val = max(0.0, min(1.0, float(conf)))
            weighted_conf += c_val * len(cleaned)
            total_chars += len(cleaned)

        if not parts or total_chars == 0:
            return OcrResult(text="", confidence=0.0)

        return OcrResult(
            text="".join(parts),
            confidence=round(weighted_conf / total_chars, 4),
        )


def create_ocr_engine(engine_name: str = ANPR_OCR_ENGINE) -> BaseOcrEngine:
    """Instantiate the configured OCR engine by name ('easyocr' or 'paddleocr')."""
    normalized = (engine_name or "easyocr").strip().lower()
    if normalized == "easyocr":
        return EasyOcrEngine()
    if normalized == "paddleocr":
        return PaddleOcrEngine()
    raise ValueError(
        f"Unsupported ANPR_OCR_ENGINE '{engine_name}'. Expected 'easyocr' or 'paddleocr'."
    )

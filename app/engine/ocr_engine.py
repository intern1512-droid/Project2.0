"""Swappable OCR engine abstraction for Automatic Number Plate Recognition (ANPR)."""

from __future__ import annotations

import base64
import json
import logging
import os
import time
import urllib.request
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from app.config import ANPR_OCR_ENGINE

logger = logging.getLogger(__name__)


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


class GeminiOcrEngine(BaseOcrEngine):
    """Read a plate image with the Gemini API, falling back to EasyOCR if the call fails."""

    name = "gemini"
    PROMPT = (
        "This is a cropped vehicle number plate, probably Indian, possibly on two lines. "
        "Reply with only the characters on the registration, using A-Z and 0-9 without spaces. "
        "Ignore the IND mark and stickers. Do not guess or complete characters. "
        "If any registration character is unclear, reply UNREADABLE."
    )

    def __init__(self) -> None:
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.model = os.getenv("GEMINI_MODEL", "").strip() or "gemini-3.8-flash"
        self._fallback = EasyOcrEngine()

    def recognize(self, image: np.ndarray) -> OcrResult:
        if image is None or image.size == 0:
            return OcrResult(text="", confidence=0.0)
        if not self.api_key:
            logger.warning("GEMINI_API_KEY is not set; using EasyOCR.")
            return self._fallback.recognize(image)
        try:
            ok, encoded = cv2.imencode(".png", image)
            if not ok:
                raise ValueError("Could not encode the plate image.")
            body = {"contents": [{"parts": [
                {"inline_data": {"mime_type": "image/png",
                                 "data": base64.b64encode(encoded.tobytes()).decode("ascii")}},
                {"text": self.PROMPT},
            ]}]}
            request = urllib.request.Request(
                f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
            )
            with urllib.request.urlopen(request, timeout=20) as response:
                payload = json.load(response)
            parts = payload["candidates"][0]["content"]["parts"]
            answer = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        except Exception as exc:
            logger.warning("Gemini plate reading failed (%s); using EasyOCR.", exc)
            return self._fallback.recognize(image)

        text = "".join(ch for ch in answer.upper() if ch.isalnum())
        if "UNREADABLE" in text or not 6 <= len(text) <= 11:
            return OcrResult(text="", confidence=0.0)
        # Gemini gives no measured probability; this is a fixed score used for voting.
        return OcrResult(text=text, confidence=0.85)


class PlateRecognizerOcrEngine(BaseOcrEngine):
    """Read a plate image with Plate Recognizer, falling back to EasyOCR if the call fails."""

    name = "platerecognizer"
    URL = "https://api.platerecognizer.com/v1/plate-reader/"

    def __init__(self) -> None:
        self.token = os.getenv("PLATE_RECOGNIZER_TOKEN", "").strip()
        self._fallback = EasyOcrEngine()
        self._last_call = 0.0

    def _send(self, image_bytes: bytes) -> dict:
        boundary = uuid.uuid4().hex
        body = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="regions"\r\n\r\nin\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="upload"; filename="plate.jpg"\r\n'
            "Content-Type: image/jpeg\r\n\r\n"
        ).encode() + image_bytes + f"\r\n--{boundary}--\r\n".encode()
        request = urllib.request.Request(self.URL, data=body, headers={
            "Authorization": f"Token {self.token}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        })
        # Leave a gap between calls because the free plan is rate limited.
        time.sleep(max(0.0, 1.1 - (time.monotonic() - self._last_call)))
        self._last_call = time.monotonic()
        with urllib.request.urlopen(request, timeout=20) as response:
            return json.load(response)

    def recognize(self, image: np.ndarray) -> OcrResult:
        if image is None or image.size == 0:
            return OcrResult(text="", confidence=0.0)
        if not self.token:
            logger.warning("PLATE_RECOGNIZER_TOKEN is not set; using EasyOCR.")
            return self._fallback.recognize(image)
        try:
            # A margin around a tight crop helps the service locate the plate.
            pad = max(20, image.shape[1] // 4)
            padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            ok, encoded = cv2.imencode(".jpg", padded, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise ValueError("Could not encode the plate image.")
            results = self._send(encoded.tobytes()).get("results") or []
        except Exception as exc:
            logger.warning("Plate Recognizer failed (%s); using EasyOCR.", exc)
            return self._fallback.recognize(image)
        if not results:
            return OcrResult(text="", confidence=0.0)
        best = max(results, key=lambda r: r.get("score", 0.0))
        return OcrResult(text=str(best.get("plate", "")).upper(), confidence=float(best.get("score", 0.0)))


def create_ocr_engine(engine_name: str = ANPR_OCR_ENGINE) -> BaseOcrEngine:
    """Instantiate the configured OCR engine by name ('easyocr' or 'paddleocr')."""
    normalized = (engine_name or "easyocr").strip().lower()
    if normalized == "easyocr":
        return EasyOcrEngine()
    if normalized == "paddleocr":
        return PaddleOcrEngine()
    if normalized == "gemini":
        return GeminiOcrEngine()
    if normalized == "platerecognizer":
        return PlateRecognizerOcrEngine()
    raise ValueError(
        f"Unsupported ANPR_OCR_ENGINE '{engine_name}'. Expected 'easyocr', 'paddleocr', 'gemini' or 'platerecognizer'."
    )
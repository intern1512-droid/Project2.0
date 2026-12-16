"""YOLOv8n + BoT-SORT detection and tracking wrapper."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from typing import List

import numpy as np
import torch
from ultralytics import YOLO

from app.config import (
    DEFAULT_CONFIDENCE,
    DEFAULT_IMGSZ,
    DEFAULT_MODEL_NAME,
    DEFAULT_TRACKER,
    TARGET_CLASSES,
    TARGET_CLASS_IDS,
)

logger = logging.getLogger(__name__)


@dataclass
class TrackedDetection:
    """Single tracked object detection on a video frame."""

    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: List[int]        # [x1, y1, x2, y2]
    centroid: List[int]    # [cx, cy]


class ObjectTracker:
    """Wraps Ultralytics YOLOv8n with persistent BoT-SORT tracking."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        tracker_cfg: str = DEFAULT_TRACKER,
        conf: float = DEFAULT_CONFIDENCE,
        imgsz: int = DEFAULT_IMGSZ,
    ) -> None:
        if "bytetrack" in tracker_cfg.lower():
            raise ValueError("ByteTrack is disabled; BoT-SORT (botsort.yaml) must be used.")
        self.device = 0 if torch.cuda.is_available() else "cpu"
        logger.info("YOLO object detector using %s.", "CUDA GPU" if self.device == 0 else "CPU")
        if self.device == "cpu":
            torch.set_num_threads(min(2, os.cpu_count() or 2))
        self.model = YOLO(model_name)
        self.tracker_cfg = tracker_cfg
        self.conf = conf
        self.imgsz = imgsz

    def track_frame(self, frame: np.ndarray) -> List[TrackedDetection]:
        """Run detection + BoT-SORT tracking on a single BGR frame."""
        results = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_cfg,
            classes=TARGET_CLASS_IDS,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0 or boxes.id is None:
            return []

        xyxy_list = boxes.xyxy.cpu().numpy().tolist()
        cls_list = boxes.cls.cpu().numpy().astype(int).tolist()
        conf_list = boxes.conf.cpu().numpy().tolist()
        id_list = boxes.id.cpu().numpy().astype(int).tolist()

        detections: List[TrackedDetection] = []
        for xyxy, cls_id, conf, track_id in zip(xyxy_list, cls_list, conf_list, id_list):
            if cls_id not in TARGET_CLASSES:
                continue

            x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
            cx = int(round((x1 + x2) / 2.0))
            cy = int(round((y1 + y2) / 2.0))

            detections.append(
                TrackedDetection(
                    track_id=int(track_id),
                    class_id=int(cls_id),
                    class_name=TARGET_CLASSES[cls_id],
                    confidence=round(float(conf), 4),
                    bbox=[x1, y1, x2, y2],
                    centroid=[cx, cy],
                )
            )

        return detections

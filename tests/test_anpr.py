"""Automated tests for Automatic Number Plate Recognition (ANPR) pipeline, DB, API, and UI."""

from __future__ import annotations

import csv
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.config import JOB_OUTPUT_DIR, UPLOAD_DIR
from app.db.postgres import JobRepository
from app.engine.anpr import (
    AnprProcessor,
    PlateDetection,
    PlateDetectionTracker,
    PlateReadingRecord,
    PlateVoteAggregator,
    classify_plate_view,
    compute_crop_clarity_score,
    is_crop_acceptable,
    is_valid_indian_plate,
    postprocess_plate_text,
    preprocess_plate_crop,
)
from app.engine.detector import TrackedDetection
from app.engine.ocr_engine import BaseOcrEngine, EasyOcrEngine, OcrResult, PaddleOcrEngine, create_ocr_engine
from app.engine.pipeline import process_video
from app.web.app import create_app
from app.web.job_manager import JobManager
from tests.test_stage2 import FakePgStore, _broken_pg_factory, _create_mp4_bytes


class _MockPlateDetector:
    """Deterministic plate detector returning a fixed plate box inside any vehicle crop."""

    def __init__(self, available: bool = True) -> None:
        self._available = available

    @property
    def is_available(self) -> bool:
        return self._available

    def detect_plates(self, vehicle_crop: np.ndarray) -> List[PlateDetection]:
        h, w = vehicle_crop.shape[:2]
        if w < 40 or h < 20:
            return []
        return [
            PlateDetection(
                bbox=[int(w * 0.2), int(h * 0.55), int(w * 0.8), int(h * 0.85)],
                confidence=0.92,
            )
        ]


class _SequenceOcrEngine(BaseOcrEngine):
    """Returns a scripted sequence of OCR results for testing voting & throttling."""

    name = "mock"

    def __init__(self, outputs: List[OcrResult]) -> None:
        self._outputs = list(outputs)
        self.calls = 0

    def recognize(self, image: np.ndarray) -> OcrResult:
        idx = min(self.calls, len(self._outputs) - 1)
        self.calls += 1
        return self._outputs[idx]


class _MockObjectTracker:
    """Deterministic tracker yielding a car and a person across frames."""

    def __init__(self) -> None:
        self.frame_calls = 0

    def track_frame(self, frame: np.ndarray) -> List[TrackedDetection]:
        dx = self.frame_calls * 4
        self.frame_calls += 1
        return [
            TrackedDetection(
                track_id=1,
                class_id=2,
                class_name="car",
                confidence=0.91,
                bbox=[40 + dx, 60, 240 + dx, 200],
                centroid=[140 + dx, 130],
            ),
            TrackedDetection(
                track_id=2,
                class_id=0,
                class_name="person",
                confidence=0.87,
                bbox=[260, 50, 300, 180],
                centroid=[280, 115],
            ),
        ]


class _AnprPgCursor:
    """Lightweight SQL cursor simulator supporting tracked objects and plate records."""

    def __init__(self, store: Dict[str, Any]) -> None:
        self._store = store
        self._result: List[Dict[str, Any]] = []
        self.rowcount = 0

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def execute(self, sql: str, params: Any = None) -> None:
        norm = " ".join(sql.strip().split()).upper()
        self.rowcount = 0
        self._result = []
        if norm.startswith("CREATE TABLE") or norm.startswith("ALTER TABLE") or norm.startswith("CREATE INDEX"):
            self._store["ddl"] = True
        elif norm.startswith("SELECT 1"):
            self._result = [{"?column?": 1}]
        elif norm.startswith("DELETE FROM PLATE_READINGS WHERE JOB_ID"):
            jid = params[0]
            self._store["readings"] = [r for r in self._store["readings"] if r["job_id"] != jid]
        elif norm.startswith("DELETE FROM PLATE_DETECTIONS WHERE JOB_ID"):
            jid = params[0]
            self._store["detections"] = [r for r in self._store["detections"] if r["job_id"] != jid]
        elif norm.startswith("DELETE FROM TRACKED_OBJECTS WHERE JOB_ID"):
            jid = params[0]
            self._store["objects"] = [o for o in self._store["objects"] if o["job_id"] != jid]
        elif norm.startswith("INSERT INTO TRACKED_OBJECTS"):
            self._store["obj_seq"] += 1
            oid = self._store["obj_seq"]
            row = {
                "id": oid,
                "job_id": params[0],
                "track_id": params[1],
                "class_name": params[2],
                "category": params[3],
                "first_frame": params[4],
                "last_frame": params[5],
                "frame_count": params[6],
                "first_seen_sec": params[7],
                "last_seen_sec": params[8],
                "time_on_screen_sec": params[9],
                "avg_confidence": params[10],
                "displacement_px": params[11],
                "path_length_px": params[12],
                "dominant_direction": params[13],
                "plate_text": params[14],
                "plate_confidence": params[15],
                "plate_image_path": params[16],
                "plate_uncertain": params[17],
                "plate_view": params[18],
                "plate_timestamp_sec": params[19],
                "plate_clarity_score": params[20],
                "front_plate": params[21],
                "rear_plate": params[22],
            }
            self._store["objects"].append(row)
            self._result = [{"id": oid}]
        elif norm.startswith("INSERT INTO PLATE_READINGS"):
            self._store["read_seq"] += 1
            self._store["readings"].append(
                {
                    "id": self._store["read_seq"],
                    "tracked_object_id": params[0],
                    "job_id": params[1],
                    "frame": params[2],
                    "timestamp_sec": params[3],
                    "plate_view": params[4],
                    "raw_text": params[5],
                    "cleaned_text": params[6],
                    "confidence": params[7],
                    "clarity_score": params[8],
                    "sharpness": params[9],
                    "crop_path": params[10],
                }
            )
        elif norm.startswith("INSERT INTO PLATE_DETECTIONS"):
            self._store["detections"].append(
                {
                    "job_id": params[0],
                    "plate_id": params[1],
                    "vehicle_track_id": params[2],
                    "vehicle_class": params[3],
                    "frame": params[4],
                    "timestamp_sec": params[5],
                    "confidence": params[6],
                    "bbox": params[7],
                    "crop_path": params[8],
                }
            )
        elif "FROM TRACKED_OBJECTS" in norm:
            jid = params[0]
            self._result = [dict(o) for o in self._store["objects"] if o["job_id"] == jid]
        elif "FROM PLATE_READINGS" in norm:
            jid = params[0]
            tid = params[1] if len(params) > 1 else None
            id_to_tid = {o["id"]: o["track_id"] for o in self._store["objects"]}
            rows = []
            for r in self._store["readings"]:
                if r["job_id"] != jid:
                    continue
                row_tid = id_to_tid.get(r["tracked_object_id"])
                if tid is not None and row_tid != tid:
                    continue
                item = dict(r)
                item["track_id"] = row_tid
                rows.append(item)
            self._result = rows
        elif "FROM PLATE_DETECTIONS" in norm:
            jid = params[0]
            plate_id = params[1] if len(params) > 1 else None
            self._result = [
                dict(row)
                for row in self._store["detections"]
                if row["job_id"] == jid
                and (plate_id is None or row["plate_id"] == plate_id)
            ]

    def fetchone(self) -> Optional[Dict[str, Any]]:
        return self._result[0] if self._result else None

    def fetchall(self) -> List[Dict[str, Any]]:
        return list(self._result)


class _AnprPgConnection:
    def __init__(self, store: Dict[str, Any]) -> None:
        self._store = store

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def cursor(self):
        return _AnprPgCursor(self._store)

    def commit(self) -> None:
        pass


class AnprTests(unittest.TestCase):
    """Tests for ANPR validation, preprocessing, voting, pipeline, DB, and API/UI."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="anpr_test_"))
        self.created_job_ids: List[str] = []

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)
        for jid in self.created_job_ids:
            for p in UPLOAD_DIR.glob(f"{jid}_*"):
                p.unlink(missing_ok=True)
            shutil.rmtree(JOB_OUTPUT_DIR / jid, ignore_errors=True)

    def test_indian_plate_validation_and_ocr_correction(self) -> None:
        # Standard format with spaces/symbols
        text, valid = postprocess_plate_text("mh 12-ab 1234")
        self.assertEqual(text, "MH12AB1234")
        self.assertTrue(valid)

        # Positional OCR confusions: O->0 in digits, 0->O / 8->B / 5->S / 1->I in letters
        text2, valid2 = postprocess_plate_text("MHO1AB123S")
        self.assertEqual(text2, "MH01AB1235")
        self.assertTrue(valid2)

        text3, valid3 = postprocess_plate_text("0L018B1234")
        self.assertEqual(text3, "OL01BB1234")
        self.assertTrue(valid3)

        # 3-letter series
        self.assertTrue(is_valid_indian_plate("KA05MXA9999"))

        # BH series format + confusion correction
        bh_text, bh_valid = postprocess_plate_text("228H12341A")
        self.assertEqual(bh_text, "22BH1234IA")
        self.assertTrue(bh_valid)
        self.assertTrue(is_valid_indian_plate("23BH5678A"))

        # Invalid short fragment remains invalid
        bad_text, bad_valid = postprocess_plate_text("AB12")
        self.assertEqual(bad_text, "AB12")
        self.assertFalse(bad_valid)

    def test_crop_quality_and_preprocessing(self) -> None:
        tiny = np.zeros((10, 20, 3), dtype=np.uint8)
        ok_tiny, reason_tiny = is_crop_acceptable(tiny)
        self.assertFalse(ok_tiny)
        self.assertIn("tiny", reason_tiny)

        blurry = np.full((30, 80, 3), 128, dtype=np.uint8)
        ok_blur, reason_blur = is_crop_acceptable(blurry)
        self.assertFalse(ok_blur)
        self.assertIn("blurry", reason_blur)

        sharp = np.full((32, 96, 3), 240, dtype=np.uint8)
        cv2.putText(sharp, "MH12AB1234", (4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (10, 10, 10), 2)
        ok_sharp, _ = is_crop_acceptable(sharp, blur_threshold=10.0)
        self.assertTrue(ok_sharp)

        pre = preprocess_plate_crop(sharp, target_min_width=240)
        self.assertEqual(pre.ndim, 2)
        self.assertGreaterEqual(pre.shape[1], 240)
        self.assertEqual(pre.dtype, np.uint8)

    def test_swappable_ocr_factory(self) -> None:
        self.assertIsInstance(create_ocr_engine("easyocr"), EasyOcrEngine)
        self.assertIsInstance(create_ocr_engine("paddleocr"), PaddleOcrEngine)
        with self.assertRaises(ValueError):
            create_ocr_engine("tesseract")

    def test_anpr_processor_releases_plate_detector(self) -> None:
        detector = _MockPlateDetector()
        released = []
        detector.release = lambda: released.append(True)
        processor = AnprProcessor(plate_detector=detector)

        processor.release_model()

        self.assertEqual(released, [True])

    def test_multiframe_voting_and_uncertain_flag(self) -> None:
        agg = PlateVoteAggregator(low_confidence_threshold=0.60)
        agg.add_reading(PlateReadingRecord(1, 0, "MH12AB1235", "MH12AB1235", 0.95, "c0.jpg", True))
        agg.add_reading(PlateReadingRecord(1, 3, "MH12AB1234", "MH12AB1234", 0.85, "c3.jpg", True))
        agg.add_reading(PlateReadingRecord(1, 6, "MH12AB1234", "MH12AB1234", 0.88, "c6.jpg", True))

        best = agg.get_best_plate(1)
        self.assertIsNotNone(best)
        # 2 * 0.865 = 1.73 > 1 * 0.95 = 0.95
        self.assertEqual(best["plate_text"], "MH12AB1234")
        self.assertEqual(best["plate_image_path"], "c6.jpg")
        self.assertFalse(best["plate_uncertain"])

        # Low-confidence track marked uncertain
        agg.add_reading(PlateReadingRecord(2, 0, "DL01CA1111", "DL01CA1111", 0.42, "d0.jpg", True))
        low_best = agg.get_best_plate(2)
        self.assertIsNotNone(low_best)
        self.assertTrue(low_best["plate_uncertain"])

    def test_pipeline_anpr_end_to_end_and_throttling(self) -> None:
        vid_path = self.temp_dir / "vehicles.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(vid_path), fourcc, 10.0, (400, 260))
        assert writer.isOpened()
        for fidx in range(6):
            frame = np.full((260, 400, 3), 210, dtype=np.uint8)
            dx = fidx * 4
            # Draw sharp vehicle + plate region with crisp text
            cv2.rectangle(frame, (40 + dx, 60), (240 + dx, 200), (30, 30, 30), 2)
            cv2.rectangle(frame, (80 + dx, 138), (200 + dx, 180), (250, 250, 250), -1)
            for char_index in range(6):
                left = 87 + dx + char_index * 16
                cv2.rectangle(frame, (left, 148), (left + 6, 169), (0, 0, 0), -1)
            writer.write(frame)
        writer.release()

        plate_tracker = PlateDetectionTracker(
            plates_dir=self.temp_dir / "plates",
            plate_detector=_MockPlateDetector(available=True),
            frame_interval=3,
        )
        out_dir = self.temp_dir / "out"
        result = process_video(
            input_path=vid_path,
            output_dir=out_dir,
            output_prefix="veh_test",
            frame_skip=1,
            plate_processor=plate_tracker,
            tracker=_MockObjectTracker(),
        )

        # Plate inference uses the existing frames and is throttled to every third vehicle frame.
        self.assertTrue(Path(result["annotated_video_path"]).exists())
        self.assertTrue(Path(result["tracking_json_path"]).exists())

        objs = {o["track_id"]: o for o in result["objects"]}
        self.assertNotIn("plate_text", objs[1])
        self.assertNotIn("plate_text", objs[2])
        self.assertEqual(result["plate_readings"], [])
        self.assertEqual(result["summary"]["plates_detected_count"], 1)
        self.assertEqual(len(result["plate_detections"]), 2)
        self.assertEqual(
            [row["frame"] for row in result["plate_detections"]],
            [0, 3],
        )
        self.assertEqual(
            {row["plate_id"] for row in result["plate_detections"]},
            {1},
        )
        self.assertEqual(
            {row["vehicle_track_id"] for row in result["plate_detections"]},
            {1},
        )
        for row in result["plate_detections"]:
            self.assertTrue(Path(row["crop_path"]).is_file())
            self.assertGreater(row["confidence"], 0.0)

    def test_pipeline_completes_with_anpr_processor(self) -> None:
        vid_path = self.temp_dir / "anpr_release.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(vid_path), fourcc, 10.0, (400, 260))
        assert writer.isOpened()
        for _ in range(3):
            writer.write(np.full((260, 400, 3), 180, dtype=np.uint8))
        writer.release()

        result = process_video(
            input_path=vid_path,
            output_dir=self.temp_dir / "anpr_release_out",
            output_prefix="anpr_release",
            plate_processor=AnprProcessor(
                plates_dir=self.temp_dir / "anpr_release_plates",
                plate_detector=_MockPlateDetector(available=False),
            ),
            tracker=_MockObjectTracker(),
        )

        self.assertTrue(Path(result["annotated_video_path"]).is_file())
        self.assertTrue(Path(result["tracking_json_path"]).is_file())

    def test_plate_ids_are_independent_for_car_and_motorcycle_tracks(self) -> None:
        processor = PlateDetectionTracker(
            plate_detector=_MockPlateDetector(available=True),
            frame_interval=1,
        )
        frame = np.full((120, 180, 3), 180, dtype=np.uint8)
        bbox = [10, 10, 150, 100]

        car = processor.process_vehicle(frame, 0, 1, "car", bbox, 0.0)
        motorcycle = processor.process_vehicle(frame, 0, 2, "motorcycle", bbox, 0.0)
        person = processor.process_vehicle(frame, 0, 3, "person", bbox, 0.0)

        self.assertEqual(car[0]["plate_id"], 1)
        self.assertEqual(motorcycle[0]["plate_id"], 2)
        self.assertEqual(person, [])
        self.assertEqual(processor.unique_plate_count, 2)

    def test_clarity_selection_timestamps_and_front_rear_views(self) -> None:
        # 1. Clarity score favors larger, sharper, higher-confidence crops
        small_blurry = np.full((14, 34, 3), 120, dtype=np.uint8)
        large_sharp = np.full((50, 140, 3), 240, dtype=np.uint8)
        cv2.putText(large_sharp, "MH12AB1234", (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (10, 10, 10), 2)

        m_small = compute_crop_clarity_score(small_blurry, det_confidence=0.4)
        m_large = compute_crop_clarity_score(large_sharp, det_confidence=0.9)
        self.assertGreater(m_large["clarity_score"], m_small["clarity_score"])

        ok_low_conf, reason = is_crop_acceptable(
            large_sharp,
            blur_threshold=5.0,
            det_confidence=0.15,
            min_det_confidence=0.25,
        )
        self.assertFalse(ok_low_conf)
        self.assertIn("low_conf", reason)

        # 2. Front / rear view classification (motion + explicit label)
        self.assertEqual(classify_plate_view([(100, 100), (100, 120)], [2000, 2600]), "front")
        self.assertEqual(classify_plate_view([(100, 120), (100, 100)], [2600, 2000]), "rear")
        self.assertEqual(classify_plate_view([], [], plate_label="rear_plate"), "rear")
        self.assertEqual(classify_plate_view([], [], plate_label="front_plate"), "front")

        # 3. Multi-frame aggregator keeps clearest crop per view (front+rear) with timestamps
        agg = PlateVoteAggregator(low_confidence_threshold=0.60)
        agg.add_reading(
            PlateReadingRecord(
                track_id=5,
                frame=10,
                raw_text="MH12AB1234",
                cleaned_text="MH12AB1234",
                confidence=0.82,
                crop_path="front_blurry.jpg",
                is_valid_format=True,
                timestamp_sec=1.0,
                plate_view="front",
                clarity_score=0.45,
            )
        )
        agg.add_reading(
            PlateReadingRecord(
                track_id=5,
                frame=18,
                raw_text="MH12AB1234",
                cleaned_text="MH12AB1234",
                confidence=0.80,
                crop_path="front_clear.jpg",
                is_valid_format=True,
                timestamp_sec=1.8,
                plate_view="front",
                clarity_score=0.91,
            )
        )
        agg.add_reading(
            PlateReadingRecord(
                track_id=5,
                frame=45,
                raw_text="MH12AB1234",
                cleaned_text="MH12AB1234",
                confidence=0.86,
                crop_path="rear_clear.jpg",
                is_valid_format=True,
                timestamp_sec=4.5,
                plate_view="rear",
                clarity_score=0.88,
            )
        )
        best = agg.get_best_plate(5)
        self.assertIsNotNone(best)
        self.assertEqual(best["plate_view"], "front+rear")
        self.assertEqual(best["plate_image_path"], "front_clear.jpg")
        self.assertAlmostEqual(best["plate_timestamp_sec"], 1.8)
        self.assertIsNotNone(best["front_plate"])
        self.assertIsNotNone(best["rear_plate"])
        self.assertEqual(best["front_plate"]["plate_image_path"], "front_clear.jpg")
        self.assertEqual(best["rear_plate"]["plate_image_path"], "rear_clear.jpg")
        self.assertAlmostEqual(best["rear_plate"]["timestamp_sec"], 4.5)

    def test_postgres_anpr_tables_and_api_exports_ui(self) -> None:
        pg_state: Dict[str, Any] = {
            "objects": [],
            "readings": [],
            "detections": [],
            "obj_seq": 0,
            "read_seq": 0,
            "ddl": False,
        }
        repo = JobRepository(conn_factory=lambda: _AnprPgConnection(pg_state))

        job_id = "anprjob00001"
        self.created_job_ids.append(job_id)
        job_dir = JOB_OUTPUT_DIR / job_id
        plates_dir = job_dir / "plates"
        plates_dir.mkdir(parents=True, exist_ok=True)
        crop_path = plates_dir / "track_1_f0.jpg"
        cv2.imwrite(str(crop_path), np.full((30, 90, 3), 220, dtype=np.uint8))

        annotated_path = job_dir / f"{job_id}_annotated.mp4"
        _create_mp4_bytes(annotated_path, width=320, height=240, num_frames=5)
        tracking_json = job_dir / f"{job_id}_tracking.json"

        objects = [
            {
                "track_id": 1,
                "class_name": "car",
                "category": "vehicles",
                "first_frame": 0,
                "last_frame": 4,
                "frame_count": 5,
                "first_seen_sec": 0.0,
                "last_seen_sec": 0.4,
                "time_on_screen_sec": 0.4,
                "avg_confidence": 0.91,
                "displacement_px": 40.0,
                "path_length_px": 42.0,
                "dominant_direction": "E",
                "trajectory": [[50, 120], [90, 120]],
                "plate_text": "MH12AB1234",
                "plate_confidence": 0.89,
                "plate_image_path": str(crop_path),
                "plate_uncertain": False,
                "plate_valid_format": True,
                "plate_reading_count": 2,
                "plate_view": "front+rear",
                "plate_timestamp_sec": 0.0,
                "plate_clarity_score": 0.88,
                "front_plate": {
                    "plate_text": "MH12AB1234",
                    "plate_confidence": 0.89,
                    "plate_image_path": str(crop_path),
                    "plate_uncertain": False,
                    "timestamp_sec": 0.0,
                    "clarity_score": 0.88,
                },
                "rear_plate": {
                    "plate_text": "MH12AB1234",
                    "plate_confidence": 0.85,
                    "plate_image_path": str(crop_path),
                    "plate_uncertain": False,
                    "timestamp_sec": 0.4,
                    "clarity_score": 0.81,
                },
            },
            {
                "track_id": 2,
                "class_name": "truck",
                "category": "vehicles",
                "first_frame": 1,
                "last_frame": 4,
                "frame_count": 4,
                "first_seen_sec": 0.1,
                "last_seen_sec": 0.4,
                "time_on_screen_sec": 0.3,
                "avg_confidence": 0.84,
                "displacement_px": 25.0,
                "path_length_px": 25.0,
                "dominant_direction": "W",
                "trajectory": [[200, 140], [175, 140]],
                "plate_text": "22BH1234AA",
                "plate_confidence": 0.45,
                "plate_image_path": None,
                "plate_uncertain": True,
                "plate_valid_format": True,
                "plate_reading_count": 1,
            },
        ]
        plate_readings = [
            {
                "track_id": 1,
                "frame": 0,
                "raw_text": "MH 12 AB 1234",
                "cleaned_text": "MH12AB1234",
                "confidence": 0.89,
                "crop_path": str(crop_path),
            },
            {
                "track_id": 2,
                "frame": 1,
                "raw_text": "22 BH 1234 AA",
                "cleaned_text": "22BH1234AA",
                "confidence": 0.45,
                "crop_path": None,
            },
        ]
        plate_detections = [
            {
                "plate_id": 1,
                "vehicle_track_id": 1,
                "vehicle_class": "car",
                "frame": 0,
                "timestamp_sec": 0.0,
                "confidence": 0.92,
                "bbox": [80, 138, 200, 180],
                "crop_path": str(crop_path),
            },
            {
                "plate_id": 1,
                "vehicle_track_id": 1,
                "vehicle_class": "car",
                "frame": 3,
                "timestamp_sec": 0.3,
                "confidence": 0.88,
                "bbox": [84, 138, 204, 180],
                "crop_path": str(crop_path),
            },
        ]
        tracking_payload = {
            "video_info": {
                "filename": "anpr_demo.mp4",
                "fps": 10.0,
                "width": 320,
                "height": 240,
                "duration_seconds": 0.5,
                "frame_count": 5,
                "processed_frames": 5,
                "frame_skip": 1,
                "processing_time_seconds": 0.3,
                "processing_fps": 16.0,
            },
            "summary": {
                "total_unique_objects": 2,
                "category_counts": {"humans": 0, "vehicles": 2, "animals": 0},
                "class_counts": {"car": 1, "truck": 1},
                "detected_classes": {"car": 1, "truck": 1},
                "track_ids_by_class": {"car": [1], "truck": [2]},
                "has_detections": True,
                "anpr_enabled": True,
                "plates_detected_count": 2,
            },
            "objects": objects,
            "plate_readings": plate_readings,
            "plate_detections": plate_detections,
            "frames": [{"frame_index": 0, "timestamp_sec": 0.0, "objects": []}],
        }
        tracking_json.write_text(json.dumps(tracking_payload), encoding="utf-8")

        # Verify DB persistence for tracked_objects and plate_readings
        saved_ok, db_err = repo.save_tracking_anpr_data(
            job_id,
            objects,
            plate_readings,
            plate_detections=plate_detections,
        )
        self.assertTrue(saved_ok)
        self.assertIsNone(db_err)
        self.assertTrue(pg_state["ddl"])
        self.assertEqual(len(pg_state["objects"]), 2)
        self.assertEqual(len(pg_state["readings"]), 2)
        self.assertEqual(len(pg_state["detections"]), 2)

        db_objs, _ = repo.list_tracked_objects(job_id)
        self.assertEqual(db_objs[0]["plate_text"], "MH12AB1234")
        db_reads, _ = repo.list_plate_readings(job_id, track_id=1)
        self.assertEqual(len(db_reads), 1)
        self.assertEqual(db_reads[0]["cleaned_text"], "MH12AB1234")
        db_detections, _ = repo.list_plate_detections(job_id, plate_id=1)
        self.assertEqual([row["frame"] for row in db_detections], [0, 3])
        self.assertEqual({row["vehicle_track_id"] for row in db_detections}, {1})

        # Offline fallback test
        offline_repo = JobRepository(conn_factory=_broken_pg_factory)
        offline_objs, offline_err = offline_repo.list_tracked_objects(job_id)
        self.assertIsNotNone(offline_err)
        self.assertEqual(len(offline_objs), 2)

        # Wire API client with completed job using FakePgStore for jobs table
        fake_pg = FakePgStore()
        api_repo = JobRepository(conn_factory=fake_pg.conn_factory)
        api_repo.create_job(
            {
                "job_id": job_id,
                "filename": "anpr_demo.mp4",
                "file_size_bytes": 1000,
                "duration_seconds": 0.5,
                "fps": 10.0,
                "frame_count": 5,
                "width": 320,
                "height": 240,
                "status": "completed",
                "progress": 100.0,
                "video_info": tracking_payload["video_info"],
                "summary": tracking_payload["summary"],
                "file_paths": {
                    "input_video": str(annotated_path),
                    "annotated_video": str(annotated_path),
                    "tracking_json": str(tracking_json),
                },
            }
        )
        app = create_app(manager=JobManager(repository=api_repo))
        client = TestClient(app)

        # Result endpoint includes plate_text, confidence, and plate crop URL
        res = client.get(f"/api/results/{job_id}")
        self.assertEqual(res.status_code, 200)
        rdata = res.json()
        self.assertEqual(len(rdata["vehicles"]), 2)
        self.assertEqual(rdata["vehicles"][0]["plate_text"], "MH12AB1234")
        self.assertAlmostEqual(rdata["vehicles"][0]["plate_confidence"], 0.89)
        self.assertEqual(
            rdata["vehicles"][0]["plate_image_url"],
            f"/api/results/{job_id}/plate-image/1",
        )
        self.assertTrue(rdata["vehicles"][1]["plate_uncertain"])

        # Plate crop image endpoint (overall + front/rear views)
        crop_res = client.get(f"/api/results/{job_id}/plate-image/1")
        self.assertEqual(crop_res.status_code, 200)
        self.assertEqual(crop_res.headers["content-type"], "image/jpeg")
        front_res = client.get(f"/api/results/{job_id}/plate-image/1?view=front")
        self.assertEqual(front_res.status_code, 200)
        rear_res = client.get(f"/api/results/{job_id}/plate-image/1?view=rear")
        self.assertEqual(rear_res.status_code, 200)
        detector_crop = client.get(
            f"/api/results/{job_id}/plate-detections/1/crop"
        )
        self.assertEqual(detector_crop.status_code, 200)
        self.assertEqual(detector_crop.headers["content-type"], "image/jpeg")
        self.assertEqual(
            rdata["vehicles"][0]["front_plate"]["plate_image_url"],
            f"/api/results/{job_id}/plate-image/1?view=front",
        )
        self.assertEqual(
            rdata["vehicles"][0]["rear_plate"]["plate_image_url"],
            f"/api/results/{job_id}/plate-image/1?view=rear",
        )

        # Analytics & Plates endpoints
        an_res = client.get(f"/api/analytics/{job_id}")
        self.assertEqual(an_res.status_code, 200)
        self.assertEqual(an_res.json()["csv_url"], f"/api/analytics/{job_id}/report.csv")
        self.assertEqual(an_res.json()["json_url"], f"/api/analytics/{job_id}/report.json")

        pl_res = client.get(f"/api/analytics/{job_id}/plates")
        self.assertEqual(pl_res.status_code, 200)
        self.assertEqual(len(pl_res.json()["vehicles"]), 2)
        self.assertEqual(len(pl_res.json()["plate_readings"]), 2)
        self.assertEqual(len(pl_res.json()["plate_detections"]), 2)
        self.assertTrue(pl_res.json()["plate_detections"][0]["crop_url"].endswith("/crop"))
        analytics_res = client.get(f"/api/analytics/{job_id}")
        self.assertEqual(len(analytics_res.json()["plate_detections"]), 2)

        # CSV report includes plate column & values
        csv_res = client.get(f"/api/analytics/{job_id}/report.csv")
        self.assertEqual(csv_res.status_code, 200)
        rows = list(csv.DictReader(io.StringIO(csv_res.text)))
        self.assertIn("plate", rows[0])
        self.assertEqual(rows[0]["plate"], "MH12AB1234")
        self.assertEqual(rows[0]["plate_status"], "verified")
        self.assertEqual(rows[1]["plate"], "22BH1234AA")
        self.assertEqual(rows[1]["plate_status"], "uncertain")

        # JSON report includes plate fields & readings
        json_res = client.get(f"/api/analytics/{job_id}/report.json")
        self.assertEqual(json_res.status_code, 200)
        jdata = json_res.json()
        self.assertEqual(jdata["vehicles"][0]["plate"], "MH12AB1234")
        self.assertEqual(len(jdata["plate_readings"]), 2)

        # PDF report generates cleanly
        pdf_res = client.get(f"/api/analytics/{job_id}/report.pdf")
        self.assertEqual(pdf_res.status_code, 200)
        self.assertTrue(pdf_res.content.startswith(b"%PDF"))

        # UI contains Vehicles & Plates table, plate search, CSV/JSON links, uncertain badge
        html = client.get("/").text
        self.assertIn("Vehicles &amp; Plates", html)
        self.assertIn("Number Plate Detection", html)
        self.assertIn("plateSearchInput", html)
        self.assertIn("plateDetectionSearchInput", html)
        self.assertIn("downloadCsvBtn", html)
        self.assertIn("downloadJsonBtn", html)
        app_js = client.get("/static/app.js").text
        self.assertIn("badge-uncertain", app_js)
        self.assertIn("renderVehiclesPlatesTable", app_js)
        self.assertIn("renderPlateDetectionTable", app_js)
        self.assertIn("front_plate", app_js)
        self.assertIn("rear_plate", app_js)

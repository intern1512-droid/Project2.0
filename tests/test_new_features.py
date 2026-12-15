"""Automated tests for Trajectory Prediction, Click-to-Seek, and Interactive Zone Editor."""

from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.analytics.processor import compute_line_crossings
from app.config import JOB_OUTPUT_DIR
from app.db.postgres import JobRepository
from app.services.prediction import PredictionError, predict_track_trajectory
from app.services.zones import (
    ZoneValidationError,
    compute_all_zones_stats,
    scale_zone_to_processed,
    validate_zone_payload,
)
from app.web.app import create_app
from app.web.job_manager import JobManager
from tests.test_stage2 import FakePgStore


def _make_synthetic_tracking_data() -> dict:
    """Build synthetic tracking JSON with constant-velocity, short, gapped, and jitter tracks."""
    fps = 10.0
    frames = []
    # Track 1 (person): constant velocity dx=10 px/frame (100 px/s), dy=0, frames 0..19
    # Track 2 (car): short track with only 3 frames (0..2)
    # Track 3 (person): has an occlusion gap between frame 3 and frame 7
    # Track 4 (person): hovers/jitters along x=200 boundary of zone [200..300, 100..200]
    for fidx in range(20):
        objs = [
            {
                "track_id": 1,
                "class_name": "person",
                "confidence": 0.92,
                "bbox": [40 + fidx * 10 - 10, 130, 40 + fidx * 10 + 10, 170],
                "centroid": [40 + fidx * 10, 150],
                "direction": "E",
            }
        ]
        if fidx < 3:
            objs.append(
                {
                    "track_id": 2,
                    "class_name": "car",
                    "confidence": 0.85,
                    "bbox": [10 + fidx * 15, 200, 50 + fidx * 15, 240],
                    "centroid": [30 + fidx * 15, 220],
                    "direction": "E",
                }
            )
        if fidx <= 3 or (7 <= fidx <= 12):
            objs.append(
                {
                    "track_id": 3,
                    "class_name": "person",
                    "confidence": 0.88,
                    "bbox": [50 + fidx * 8 - 10, 260, 50 + fidx * 8 + 10, 300],
                    "centroid": [50 + fidx * 8, 280],
                    "direction": "E",
                }
            )
        if fidx < 8:
            # Jitter +-1px around x=200 border (inside 2.5px hysteresis margin)
            jx = 199 if fidx % 2 == 0 else 201
            objs.append(
                {
                    "track_id": 4,
                    "class_name": "person",
                    "confidence": 0.80,
                    "bbox": [jx - 10, 130, jx + 10, 170],
                    "centroid": [jx, 150],
                    "direction": "Stationary",
                }
            )
        frames.append(
            {
                "frame_index": fidx,
                "timestamp_sec": round(fidx / fps, 3),
                "objects": objs,
            }
        )

    return {
        "video_info": {
            "filename": "synth_features.mp4",
            "fps": fps,
            "width": 640,
            "height": 360,
            "original_width": 1280,
            "original_height": 720,
            "duration_seconds": 2.0,
            "frame_count": 20,
            "processed_frames": 20,
            "frame_skip": 1,
            "processing_time_seconds": 0.5,
            "processing_fps": 40.0,
        },
        "summary": {
            "total_unique_objects": 4,
            "category_counts": {"humans": 3, "vehicles": 1, "animals": 0},
            "class_counts": {"person": 3, "car": 1},
            "detected_classes": {"car": 1, "person": 3},
            "track_ids_by_class": {"car": [2], "person": [1, 3, 4]},
            "has_detections": True,
            "message": "Tracking completed successfully.",
        },
        "objects": [
            {
                "track_id": 1,
                "class_name": "person",
                "category": "humans",
                "first_frame": 0,
                "last_frame": 19,
                "frame_count": 20,
                "avg_confidence": 0.92,
                "displacement_px": 190.0,
                "path_length_px": 190.0,
                "displacement_unit": "pixels",
                "dominant_direction": "E",
                "trajectory": [[40 + i * 10, 150] for i in range(20)],
            },
            {
                "track_id": 2,
                "class_name": "car",
                "category": "vehicles",
                "first_frame": 0,
                "last_frame": 2,
                "frame_count": 3,
                "avg_confidence": 0.85,
                "displacement_px": 30.0,
                "path_length_px": 30.0,
                "displacement_unit": "pixels",
                "dominant_direction": "E",
                "trajectory": [[30 + i * 15, 220] for i in range(3)],
            },
            {
                "track_id": 3,
                "class_name": "person",
                "category": "humans",
                "first_frame": 0,
                "last_frame": 12,
                "frame_count": 10,
                "avg_confidence": 0.88,
                "displacement_px": 96.0,
                "path_length_px": 96.0,
                "displacement_unit": "pixels",
                "dominant_direction": "E",
                "trajectory": [[50 + i * 8, 280] for i in list(range(4)) + list(range(7, 13))],
            },
            {
                "track_id": 4,
                "class_name": "person",
                "category": "humans",
                "first_frame": 0,
                "last_frame": 7,
                "frame_count": 8,
                "avg_confidence": 0.80,
                "displacement_px": 2.0,
                "path_length_px": 14.0,
                "displacement_unit": "pixels",
                "dominant_direction": "Stationary",
                "trajectory": [[199 if i % 2 == 0 else 201, 150] for i in range(8)],
            },
        ],
        "frames": frames,
    }


class NewFeaturesTests(unittest.TestCase):
    """Tests for Trajectory Prediction, Click-to-Seek sync, and Advanced Zone Editor."""

    def setUp(self) -> None:
        self.created_job_ids = []

    def tearDown(self) -> None:
        for jid in self.created_job_ids:
            shutil.rmtree(JOB_OUTPUT_DIR / jid, ignore_errors=True)

    def test_prediction_constant_velocity_short_and_gap(self) -> None:
        data = _make_synthetic_tracking_data()

        # 1. Constant-velocity Kalman prediction from t=1.0s (frame 10) for 0.9s
        pred = predict_track_trajectory(data, track_id=1, current_time=1.0, horizon_sec=0.9)
        self.assertTrue(pred["has_prediction"])
        self.assertEqual(pred["method"], "kalman_cv")
        self.assertEqual(pred["label"], "Predicted (estimate)")
        self.assertTrue(pred["accuracy"]["available"])
        self.assertLess(pred["accuracy"]["avg_error_px"], 3.0)
        radii = [p["uncertainty_radius_px"] for p in pred["predicted_points"]]
        self.assertTrue(all(radii[i] < radii[i + 1] for i in range(len(radii) - 1)))

        # 2. Short track (3 points) falls back cleanly to linear fit
        short_pred = predict_track_trajectory(data, track_id=2, current_time=0.2, horizon_sec=1.0)
        self.assertTrue(short_pred["has_prediction"])
        self.assertEqual(short_pred["method"], "linear_fallback")
        self.assertGreater(len(short_pred["predicted_points"]), 0)

        # 3. Track with an occlusion gap (frames 4..6 missing) handled cleanly
        gap_pred = predict_track_trajectory(data, track_id=3, current_time=1.2, horizon_sec=1.0)
        self.assertTrue(gap_pred["has_prediction"])
        self.assertEqual(gap_pred["method"], "kalman_cv")
        self.assertAlmostEqual(gap_pred["velocity_px_per_sec"], 80.0, delta=12.0)

        # 4. Predicted zone entry detection
        # Track 1 at t=0.6s is at x=100 (vx=100 px/s). Zone [150..250, 120..180] entered in ~0.6s
        zone_scaled = {
            "zone_id": "z1",
            "name": "Target Zone",
            "type": "area",
            "points": [[150, 120], [250, 120], [250, 180], [150, 180]],
            "class_filter": ["person"],
        }
        z_pred = predict_track_trajectory(
            data, track_id=1, current_time=0.6, horizon_sec=2.0, zones_scaled=[zone_scaled]
        )
        self.assertEqual(len(z_pred["predicted_zone_entries"]), 1)
        self.assertIn("likely to enter Target Zone", z_pred["predicted_zone_entries"][0]["message"])

        # 5. Missing track raises PredictionError
        with self.assertRaises(PredictionError):
            predict_track_trajectory(data, track_id=999)

    def test_zones_polygon_dwell_jitter_and_line_parity(self) -> None:
        data = _make_synthetic_tracking_data()
        # Note: original resolution is 1280x720, processed is 640x360 (2x scale).
        # Processed zone [120..200, 120..180] in original coords is [240..400, 240..360].
        # Wait: Track 1 moves x = 40, 50, ..., 230 at y = 150 -> enters at x=120 (f=8, t=0.8s), exits at x=210 (f=17, t=1.7s)!
        # Track 4 jitters at x=199,201 which matches boundary x=200 -> should NOT trigger entry/exit!
        area_zone = validate_zone_payload(
            {
                "name": "Corridor Box",
                "type": "area",
                "shape": "rectangle",
                "color": "#22c55e",
                "points": [[240, 240], [400, 240], [400, 360], [240, 360]],
                "class_filter": [],
            },
            original_width=1280,
            original_height=720,
        )

        # Also test line zone parity with compute_line_crossings
        # Line at processed x=100 (original x=200), y=0..720
        line_zone = validate_zone_payload(
            {
                "name": "Gate Line",
                "type": "line",
                "color": "#3b82f6",
                "points": [[200, 0], [200, 720]],
                "class_filter": [],
            },
            original_width=1280,
            original_height=720,
        )

        res = compute_all_zones_stats([area_zone, line_zone], data)
        area_stats = res["zones"][0]
        line_stats = res["zones"][1]

        # Track 1 entered once and exited once; Track 4 (jitter at x=199/201) did NOT trigger!
        self.assertEqual(area_stats["entry_count"], 1)
        self.assertEqual(area_stats["exit_count"], 1)
        self.assertEqual(area_stats["unique_objects_visited"], 1)
        self.assertEqual(area_stats["visited_track_ids"], [1])
        # Entered at f=8 (0.8s), exited at f=17 (1.7s) -> dwell = 0.9s
        self.assertAlmostEqual(area_stats["avg_dwell_time_sec"], 0.9, delta=0.15)
        self.assertAlmostEqual(area_stats["max_dwell_time_sec"], 0.9, delta=0.15)

        # Line zone must match legacy compute_line_crossings on scaled coordinates
        scaled_line = scale_zone_to_processed(line_zone, data["video_info"])
        p1, p2 = scaled_line["points"]
        legacy_line = compute_line_crossings(data, p1[0], p1[1], p2[0], p2[1])
        self.assertEqual(line_stats["entry_count"], legacy_line["total_in"])
        self.assertEqual(line_stats["exit_count"], legacy_line["total_out"])

        # Polygon < 3 points raises ZoneValidationError
        with self.assertRaises(ZoneValidationError):
            validate_zone_payload({"name": "Bad", "type": "area", "points": [[0, 0], [10, 10]]})

    def test_new_api_endpoints_and_pdf_integration(self) -> None:
        job_id = "newfeat01"
        self.created_job_ids.append(job_id)
        job_dir = JOB_OUTPUT_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        data = _make_synthetic_tracking_data()
        json_path = job_dir / f"{job_id}_tracking.json"
        json_path.write_text(json.dumps(data), encoding="utf-8")

        video_path = job_dir / f"{job_id}_annotated.mp4"
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 360))
        for _ in range(5):
            writer.write(np.zeros((360, 640, 3), dtype=np.uint8))
        writer.release()

        pg_store = FakePgStore()
        repo = JobRepository(conn_factory=pg_store.conn_factory)
        repo.create_job(
            {
                "job_id": job_id,
                "filename": "synth_features.mp4",
                "status": "completed",
                "progress": 100.0,
                "width": 640,
                "height": 360,
                "original_width": 1280,
                "original_height": 720,
                "video_info": data["video_info"],
                "summary": data["summary"],
                "file_paths": {
                    "input_video": None,
                    "annotated_video": str(video_path),
                    "tracking_json": str(json_path),
                },
            }
        )

        # Ensure detection is never re-run
        def guarded(**_kwargs):
            raise AssertionError("Detection must not run during Stage 4 analytics!")

        client = TestClient(create_app(manager=JobManager(repository=repo, processor_fn=guarded)))

        # Static new JS assets served cleanly
        self.assertEqual(client.get("/static/js/seek.js").status_code, 200)
        self.assertEqual(client.get("/static/js/zone_editor.js").status_code, 200)

        # Sync frames endpoint
        fr = client.get(f"/api/analysis/{job_id}/frames")
        self.assertEqual(fr.status_code, 200)
        self.assertEqual(len(fr.json()["frames"]), 20)

        # Prediction endpoint: valid + invalid track ID + invalid horizon
        pred_ok = client.get(f"/api/analysis/{job_id}/prediction?track_id=1&time=1.0&horizon=2.0")
        self.assertEqual(pred_ok.status_code, 200)
        self.assertTrue(pred_ok.json()["has_prediction"])

        pred_404 = client.get(f"/api/analysis/{job_id}/prediction?track_id=999")
        self.assertEqual(pred_404.status_code, 404)

        pred_bad_h = client.get(f"/api/analysis/{job_id}/prediction?track_id=1&horizon=12.0")
        self.assertEqual(pred_bad_h.status_code, 422)

        # Zone CRUD: invalid polygon (< 3 points) -> 400
        z_bad = client.post(
            f"/api/analysis/{job_id}/zones",
            json={"name": "BadPoly", "type": "area", "points": [[10, 10], [50, 50]]},
        )
        self.assertEqual(z_bad.status_code, 400)

        # Create polygon zone -> 201
        z_create = client.post(
            f"/api/analysis/{job_id}/zones",
            json={
                "name": "Zone A",
                "type": "area",
                "shape": "polygon",
                "color": "#22c55e",
                "points": [[240, 240], [400, 240], [400, 360], [240, 360]],
                "class_filter": ["person"],
            },
        )
        self.assertEqual(z_create.status_code, 201)
        zone_id = z_create.json()["zone"]["zone_id"]

        # Persisted in PostgreSQL store
        self.assertIn(zone_id, pg_store.zone_rows[job_id])

        # List zones
        z_list = client.get(f"/api/analysis/{job_id}/zones")
        self.assertEqual(z_list.status_code, 200)
        self.assertEqual(len(z_list.json()["zones"]), 1)

        # Update zone
        z_upd = client.put(
            f"/api/analysis/{job_id}/zones/{zone_id}",
            json={
                "name": "Zone A Renamed",
                "type": "area",
                "shape": "polygon",
                "color": "#f59e0b",
                "points": [[240, 240], [400, 240], [400, 360], [240, 360]],
                "class_filter": ["person"],
            },
        )
        self.assertEqual(z_upd.status_code, 200)
        self.assertEqual(z_upd.json()["zone"]["name"], "Zone A Renamed")

        # Compute & Get zone stats
        z_comp = client.post(f"/api/analysis/{job_id}/zones/compute")
        self.assertEqual(z_comp.status_code, 200)
        self.assertEqual(z_comp.json()["zones"][0]["entry_count"], 1)

        z_stats = client.get(f"/api/analysis/{job_id}/zones/stats")
        self.assertEqual(z_stats.status_code, 200)
        self.assertEqual(z_stats.json()["zones"][0]["name"], "Zone A Renamed")

        # PDF report includes Zone stats, Zone map, and Prediction example
        pdf = client.get(f"/api/analytics/{job_id}/report.pdf?predict_track_id=1&horizon=2.0")
        self.assertEqual(pdf.status_code, 200)
        self.assertTrue(pdf.content.startswith(b"%PDF-"))
        self.assertGreater(len(pdf.content), 8000)

        # Delete zone & clear all
        z_del = client.delete(f"/api/analysis/{job_id}/zones/{zone_id}")
        self.assertEqual(z_del.status_code, 200)
        self.assertEqual(len(client.get(f"/api/analysis/{job_id}/zones").json()["zones"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Automated tests for Stage 3 Analytics Dashboard, Entry/Exit, Heatmap, and PDF Report."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.analytics.pdf_report import generate_pdf_report
from app.analytics.processor import (
    AnalyticsError,
    compute_analytics_summary,
    compute_line_crossings,
    extract_frame_snapshot,
    generate_heatmap,
    load_tracking_json,
)
from app.config import JOB_OUTPUT_DIR
from app.db.postgres import JobRepository
from app.web.app import create_app
from app.web.job_manager import JobManager
from tests.test_stage2 import FakePgStore


def _sample_tracking_payload(with_detections: bool = True):
    if not with_detections:
        return {
            "video_info": {
                "filename": "empty.mp4",
                "fps": 10.0,
                "width": 320,
                "height": 240,
                "duration_seconds": 1.0,
                "frame_count": 10,
                "processed_frames": 10,
                "frame_skip": 1,
                "processing_time_seconds": 0.4,
                "processing_fps": 25.0,
            },
            "summary": {
                "total_unique_objects": 0,
                "category_counts": {"humans": 0, "vehicles": 0, "animals": 0},
                "class_counts": {"person": 0, "car": 0},
                "detected_classes": {},
                "track_ids_by_class": {},
                "has_detections": False,
                "message": "No target objects detected.",
            },
            "objects": [],
            "frames": [{"frame_index": i, "timestamp_sec": i / 10.0, "objects": []} for i in range(10)],
        }

    # Vertical line x = 100 (from (100, 0) to (100, 240)):
    # dx_line = 0, dy_line = 240 -> signed_dist = (px - 100).
    # Track 1 (person): moves left -> right across x=100 (IN), with near-line jitter inside deadband.
    # Track 2 (car): moves right -> left across x=100 (OUT).
    # Track 3 (bicycle): stays on left side (no crossing).
    t1_xs = [60, 80, 99, 101, 99, 120, 140]  # 99 & 101 are inside 3px deadband
    t2_xs = [160, 140, 115, 85, 65]
    t3_xs = [30, 35, 40, 45, 50]

    frames = []
    for fidx in range(7):
        objs = []
        if fidx < len(t1_xs):
            objs.append(
                {
                    "track_id": 1,
                    "class_name": "person",
                    "confidence": 0.9,
                    "bbox": [t1_xs[fidx] - 10, 80, t1_xs[fidx] + 10, 140],
                    "centroid": [t1_xs[fidx], 110],
                    "direction": "E",
                }
            )
        if fidx < len(t2_xs):
            objs.append(
                {
                    "track_id": 2,
                    "class_name": "car",
                    "confidence": 0.88,
                    "bbox": [t2_xs[fidx] - 20, 140, t2_xs[fidx] + 20, 190],
                    "centroid": [t2_xs[fidx], 165],
                    "direction": "W",
                }
            )
        if fidx < len(t3_xs):
            objs.append(
                {
                    "track_id": 3,
                    "class_name": "bicycle",
                    "confidence": 0.75,
                    "bbox": [t3_xs[fidx] - 12, 40, t3_xs[fidx] + 12, 70],
                    "centroid": [t3_xs[fidx], 55],
                    "direction": "E",
                }
            )
        frames.append({"frame_index": fidx, "timestamp_sec": round(fidx / 10.0, 2), "objects": objs})

    return {
        "video_info": {
            "filename": "synthetic_flow.mp4",
            "fps": 10.0,
            "width": 320,
            "height": 240,
            "duration_seconds": 0.7,
            "frame_count": 7,
            "processed_frames": 7,
            "frame_skip": 1,
            "processing_time_seconds": 0.5,
            "processing_fps": 14.0,
        },
        "summary": {
            "total_unique_objects": 3,
            "category_counts": {"humans": 1, "vehicles": 2, "animals": 0},
            "class_counts": {"person": 1, "car": 1, "bicycle": 1, "motorcycle": 0, "bus": 0, "truck": 0},
            "detected_classes": {"bicycle": 1, "car": 1, "person": 1},
            "track_ids_by_class": {"bicycle": [3], "car": [2], "person": [1]},
            "has_detections": True,
            "message": "Tracking completed successfully.",
        },
        "objects": [
            {
                "track_id": 1,
                "class_name": "person",
                "category": "humans",
                "first_frame": 0,
                "last_frame": 6,
                "frame_count": 7,
                "avg_confidence": 0.9,
                "displacement_px": 80.0,
                "path_length_px": 84.0,
                "displacement_unit": "pixels",
                "dominant_direction": "E",
                "trajectory": [[x, 110] for x in t1_xs],
            },
            {
                "track_id": 2,
                "class_name": "car",
                "category": "vehicles",
                "first_frame": 0,
                "last_frame": 4,
                "frame_count": 5,
                "avg_confidence": 0.88,
                "displacement_px": 95.0,
                "path_length_px": 95.0,
                "displacement_unit": "pixels",
                "dominant_direction": "W",
                "trajectory": [[x, 165] for x in t2_xs],
            },
            {
                "track_id": 3,
                "class_name": "bicycle",
                "category": "vehicles",
                "first_frame": 0,
                "last_frame": 4,
                "frame_count": 5,
                "avg_confidence": 0.75,
                "displacement_px": 20.0,
                "path_length_px": 20.0,
                "displacement_unit": "pixels",
                "dominant_direction": "E",
                "trajectory": [[x, 55] for x in t3_xs],
            },
        ],
        "frames": frames,
    }


class Stage3Tests(unittest.TestCase):
    """Tests for vectorized analytics, entry/exit crossing, heatmap, PDF, and API routes."""

    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="stage3_test_"))
        self.created_job_ids = []

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        for jid in self.created_job_ids:
            shutil.rmtree(JOB_OUTPUT_DIR / jid, ignore_errors=True)

    def test_real_stage1_json_analytics(self) -> None:
        real_json = Path("outputs/person-bicycle-car-detection_tracking.json")
        if not real_json.exists():
            self.skipTest("Stage 1 sample tracking JSON not present.")

        data = load_tracking_json(real_json)
        analytics = compute_analytics_summary(data)
        stats = analytics["statistics"]
        self.assertEqual(stats["total_unique_objects"], 11)
        self.assertEqual(stats["humans"], 6)
        self.assertEqual(stats["cars"], 3)
        self.assertEqual(stats["bicycles"], 2)
        self.assertEqual(stats["vehicles"], 5)
        self.assertEqual(stats["displacement_unit"], "pixels")
        self.assertEqual(len(stats["track_ids"]), 11)
        self.assertTrue(len(analytics["objects_over_time"]["counts"]) > 0)

    def test_entry_exit_crossing_and_debouncing(self) -> None:
        payload = _sample_tracking_payload(with_detections=True)
        res = compute_line_crossings(payload, x1=100, y1=0, x2=100, y2=240)
        self.assertEqual(res["total_in"], 1)
        self.assertEqual(res["total_out"], 1)
        self.assertEqual(res["net"], 0)
        self.assertEqual(res["by_class"]["person"], {"in": 1, "out": 0})
        self.assertEqual(res["by_class"]["car"], {"in": 0, "out": 1})
        self.assertNotIn("bicycle", res["by_class"])

        with self.assertRaises(AnalyticsError):
            compute_line_crossings(payload, x1=50, y1=50, x2=51, y2=51)

    def test_heatmap_and_pdf_with_and_without_detections(self) -> None:
        for with_det, tag in [(True, "det"), (False, "nodet")]:
            payload = _sample_tracking_payload(with_detections=with_det)
            analytics = compute_analytics_summary(payload)
            snap = extract_frame_snapshot(self.tmp_dir / f"snap_{tag}.jpg", 320, 240)
            hm = generate_heatmap(payload, snap, self.tmp_dir / f"hm_{tag}.png")
            self.assertTrue(hm.exists())
            img = cv2.imread(str(hm))
            self.assertIsNotNone(img)
            self.assertEqual(img.shape[:2], (240, 320))

            crossings = (
                compute_line_crossings(payload, 100, 0, 100, 240) if with_det else None
            )
            pdf = generate_pdf_report(
                self.tmp_dir / f"report_{tag}.pdf",
                analytics=analytics,
                heatmap_path=hm,
                line_crossings=crossings,
            )
            self.assertTrue(pdf.exists())
            raw = pdf.read_bytes()
            self.assertTrue(raw.startswith(b"%PDF-"))
            self.assertGreater(len(raw), 5000)

    def test_stage3_api_routes_do_not_rerun_detection(self) -> None:
        import json

        detector_calls = {"count": 0}

        def guarded_processor(**_kwargs):
            detector_calls["count"] += 1
            raise AssertionError("Detection must not be re-run in Stage 3!")

        job_id = "stage3test01"
        self.created_job_ids.append(job_id)
        job_dir = JOB_OUTPUT_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        json_path = job_dir / f"{job_id}_tracking.json"
        payload = _sample_tracking_payload(with_detections=True)
        json_path.write_text(json.dumps(payload), encoding="utf-8")

        video_path = job_dir / f"{job_id}_annotated.mp4"
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
        for _ in range(5):
            writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
        writer.release()

        pg_store = FakePgStore()
        repo = JobRepository(conn_factory=pg_store.conn_factory)
        repo.create_job(
            {
                "job_id": job_id,
                "filename": "synthetic_flow.mp4",
                "status": "completed",
                "progress": 100.0,
                "width": 320,
                "height": 240,
                "video_info": payload["video_info"],
                "summary": payload["summary"],
                "file_paths": {
                    "input_video": None,
                    "annotated_video": str(video_path),
                    "tracking_json": str(json_path),
                },
            }
        )
        manager = JobManager(repository=repo, processor_fn=guarded_processor)
        client = TestClient(create_app(manager=manager))

        # Chart.js local bundle served cleanly
        chart_js = client.get("/static/vendor/chart.umd.min.js")
        self.assertEqual(chart_js.status_code, 200)

        # Analytics summary
        an = client.get(f"/api/analytics/{job_id}")
        self.assertEqual(an.status_code, 200)
        an_data = an.json()
        self.assertEqual(an_data["statistics"]["total_unique_objects"], 3)
        self.assertEqual(an_data["statistics"]["cars"], 1)
        self.assertEqual(len(an_data["objects"]), 3)

        # Snapshot & Heatmap
        snap = client.get(f"/api/analytics/{job_id}/snapshot")
        self.assertEqual(snap.status_code, 200)
        self.assertEqual(snap.headers["content-type"], "image/jpeg")

        hm = client.get(f"/api/analytics/{job_id}/heatmap")
        self.assertEqual(hm.status_code, 200)
        self.assertEqual(hm.headers["content-type"], "image/png")

        hm_dl = client.get(f"/api/analytics/{job_id}/heatmap?download=1")
        self.assertEqual(hm_dl.status_code, 200)
        self.assertIn("attachment", hm_dl.headers.get("content-disposition", ""))

        # Entry/exit draw + redraw + clear
        io1 = client.post(
            f"/api/analytics/{job_id}/entry-exit",
            json={"x1": 100, "y1": 0, "x2": 100, "y2": 240},
        )
        self.assertEqual(io1.status_code, 200)
        self.assertEqual(io1.json()["total_in"], 1)
        self.assertEqual(io1.json()["total_out"], 1)

        # Redraw line far right -> 0 crossings
        io2 = client.post(
            f"/api/analytics/{job_id}/entry-exit",
            json={"x1": 300, "y1": 0, "x2": 300, "y2": 240},
        )
        self.assertEqual(io2.status_code, 200)
        self.assertEqual(io2.json()["total_in"], 0)
        self.assertEqual(io2.json()["total_out"], 0)

        # Redraw back to x=100 then generate PDF
        client.post(
            f"/api/analytics/{job_id}/entry-exit",
            json={"x1": 100, "y1": 0, "x2": 100, "y2": 240},
        )
        pdf = client.get(f"/api/analytics/{job_id}/report.pdf")
        self.assertEqual(pdf.status_code, 200)
        self.assertEqual(pdf.headers["content-type"], "application/pdf")
        self.assertTrue(pdf.content.startswith(b"%PDF-"))

        # Clear line
        clr = client.delete(f"/api/analytics/{job_id}/entry-exit")
        self.assertEqual(clr.status_code, 200)
        self.assertEqual(detector_calls["count"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

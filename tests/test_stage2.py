"""Automated tests for Stage 2 FastAPI Web App, Background Jobs, and PostgreSQL handling."""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import psycopg
from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb

from app.config import JOB_OUTPUT_DIR, UPLOAD_DIR
from app.db.postgres import JobRepository
from app.engine.pipeline import VideoProcessingError
from app.web.app import create_app
from app.web.job_manager import JobManager


def _create_mp4_bytes(path: Path, width: int = 320, height: int = 240, num_frames: int = 6) -> bytes:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (width, height))
    assert writer.isOpened()
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for i in range(num_frames):
        f = frame.copy()
        cv2.rectangle(f, (20 + i * 5, 20), (80 + i * 5, 100), (255, 255, 255), -1)
        writer.write(f)
    writer.release()
    return path.read_bytes()


def _unwrap_jsonb(val: Any) -> Any:
    if isinstance(val, Jsonb):
        return val.obj
    return val


class FakePgStore:
    """In-memory PostgreSQL table & cursor simulator for unit/endpoint testing."""

    def __init__(self) -> None:
        self.rows: Dict[str, Dict[str, Any]] = {}
        self.zone_rows: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.quality_reports: Dict[str, Dict[str, Any]] = {}
        self.ddl_executed: bool = False

    def conn_factory(self):
        return _FakePgConnection(self)


class _FakePgCursor:
    def __init__(self, store: FakePgStore) -> None:
        self._store = store
        self._result: Any = None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def execute(self, sql: str, params: Any = None) -> None:
        norm = " ".join(sql.strip().split()).upper()
        self.rowcount = 0
        if norm.startswith("CREATE TABLE"):
            self._store.ddl_executed = True
            self._result = None
        elif norm.startswith("SELECT 1"):
            self._result = [{"?column?": 1}]
        elif norm.startswith("INSERT INTO ZONES"):
            zone_id, job_id, zone_json, _c, _u = params
            self._store.zone_rows.setdefault(job_id, {})[zone_id] = dict(_unwrap_jsonb(zone_json))
            self.rowcount = 1
            self._result = None
        elif norm.startswith("INSERT INTO VIDEO_QUALITY_REPORTS"):
            p = dict(params)
            self._store.quality_reports[p["job_id"]] = _unwrap_jsonb(p["report"])
            self._result = None
        elif norm.startswith("SELECT ZONE_JSON FROM ZONES"):
            job_id = params[0]
            zmap = self._store.zone_rows.get(job_id, {})
            self._result = [{"zone_json": dict(z)} for z in zmap.values()]
        elif norm.startswith("SELECT * FROM PLATE_CROPS"):
            self._result = []
        elif norm.startswith("SELECT * FROM VEHICLE_PLATES"):
            self._result = []
        elif norm.startswith("DELETE FROM ZONES WHERE JOB_ID = %S AND ZONE_ID = %S"):
            job_id, zone_id = params
            zmap = self._store.zone_rows.get(job_id, {})
            if zone_id in zmap:
                del zmap[zone_id]
                self.rowcount = 1
            self._result = None
        elif norm.startswith("DELETE FROM ZONES WHERE JOB_ID = %S"):
            job_id = params[0]
            self._store.zone_rows[job_id] = {}
            self._result = None
        elif norm.startswith("DELETE FROM JOBS WHERE JOB_ID = %S"):
            job_id = params[0]
            if job_id in self._store.rows:
                del self._store.rows[job_id]
                self.rowcount = 1
            self._result = None
        elif norm.startswith("INSERT INTO"):
            p = dict(params)
            row = {
                k: _unwrap_jsonb(v)
                for k, v in p.items()
            }
            existing = self._store.rows.get(row["job_id"])
            if existing is not None:
                row["created_at"] = existing["created_at"]
            self._store.rows[row["job_id"]] = row
            self._result = None
        elif "WHERE JOB_ID = %S" in norm:
            jid = params[0]
            row = self._store.rows.get(jid)
            self._result = [dict(row)] if row is not None else []
        elif "ORDER BY CREATED_AT DESC" in norm:
            limit = int(params[0])
            items = sorted(
                (dict(r) for r in self._store.rows.values()),
                key=lambda r: r.get("created_at") or "",
                reverse=True,
            )
            self._result = items[:limit]
        else:
            self._result = []

    def fetchone(self) -> Optional[Dict[str, Any]]:
        if not self._result:
            return None
        return self._result[0]

    def fetchall(self) -> List[Dict[str, Any]]:
        return list(self._result or [])


class _FakePgConnection:
    def __init__(self, store: FakePgStore) -> None:
        self._store = store

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def cursor(self) -> _FakePgCursor:
        return _FakePgCursor(self._store)

    def commit(self) -> None:
        pass


def _broken_pg_factory():
    raise psycopg.OperationalError("connection to server at 'localhost', port 5432 failed")


class Stage2Tests(unittest.TestCase):
    """End-to-end API, background worker, validation, and PostgreSQL resilience tests."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="stage2_test_"))
        self.created_job_ids: List[str] = []

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)
        for jid in self.created_job_ids:
            for p in UPLOAD_DIR.glob(f"{jid}_*"):
                p.unlink(missing_ok=True)
            shutil.rmtree(JOB_OUTPUT_DIR / jid, ignore_errors=True)

    def _build_client(self, conn_factory, processor_fn):
        repo = JobRepository(conn_factory=conn_factory)
        manager = JobManager(repository=repo, processor_fn=processor_fn)
        app = create_app(manager=manager)
        return TestClient(app), repo

    def test_frontend_routes_and_postgres_down_graceful(self) -> None:
        client, _ = self._build_client(_broken_pg_factory, lambda **kw: {})

        home = client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("Multi-Object Detection &amp; Movement Tracking System", home.text)
        self.assertNotIn("VisionTrack AI", home.text)
        self.assertIn("PostgreSQL", home.text)
        self.assertIn("themeToggleBtn", home.text)

        css = client.get("/static/styles.css")
        self.assertEqual(css.status_code, 200)
        js = client.get("/static/app.js")
        self.assertEqual(js.status_code, 200)

        health = client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        h_data = health.json()
        self.assertEqual(h_data["status"], "ok")
        self.assertEqual(h_data["database"], "postgresql")
        self.assertFalse(h_data["db_connected"])
        self.assertIn("PostgreSQL is unavailable", h_data["db_error"])

        history = client.get("/api/history")
        self.assertEqual(history.status_code, 200)
        hist_data = history.json()
        self.assertFalse(hist_data["db_connected"])
        self.assertIn("PostgreSQL is unavailable", hist_data["db_error"])

    def test_upload_validation_errors(self) -> None:
        pg_store = FakePgStore()
        client, _ = self._build_client(pg_store.conn_factory, lambda **kw: {})

        r_ext = client.post(
            "/api/upload",
            files={"file": ("clip.mkv", b"dummy", "video/x-matroska")},
        )
        self.assertEqual(r_ext.status_code, 400)
        self.assertIn("Unsupported file type", r_ext.json()["detail"])

        r_corrupt = client.post(
            "/api/upload",
            files={"file": ("broken.mp4", b"not-a-real-mp4", "video/mp4")},
        )
        self.assertEqual(r_corrupt.status_code, 400)
        self.assertIn("corrupt", r_corrupt.json()["detail"].lower())

    def test_full_pipeline_endpoints_duplicate_block_and_streaming(self) -> None:
        pg_store = FakePgStore()
        gate = threading.Event()

        def fake_processor(input_path, output_dir, output_prefix, frame_skip, conf, progress_callback):
            progress_callback(15.0, "Tracking frame 2/6")
            gate.wait(timeout=5.0)
            progress_callback(92.0, "Re-encoding H.264")
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_mp4 = out_dir / f"{output_prefix}_annotated.mp4"
            out_json = out_dir / f"{output_prefix}_tracking.json"
            _create_mp4_bytes(out_mp4, width=320, height=240, num_frames=4)
            out_json.write_text(
                '{"video_info": {}, "summary": {}, "objects": [], "frames": [], '
                '"plate_readings": [], "plate_crops": []}',
                encoding="utf-8",
            )
            progress_callback(100.0, "Done")
            return {
                "annotated_video_path": str(out_mp4),
                "tracking_json_path": str(out_json),
                "video_info": {
                    "filename": Path(input_path).name,
                    "width": 320,
                    "height": 240,
                    "duration_seconds": 0.6,
                    "frame_count": 6,
                    "processed_frames": 6,
                    "frame_skip": frame_skip,
                    "processing_time_seconds": 0.25,
                    "processing_fps": 24.0,
                },
                "summary": {
                    "total_unique_objects": 2,
                    "category_counts": {"humans": 1, "vehicles": 1, "animals": 0},
                    "class_counts": {"person": 1, "car": 1},
                    "detected_classes": {"car": 1, "person": 1},
                    "has_detections": True,
                    "message": "Tracking completed successfully.",
                },
            }

        client, _ = self._build_client(pg_store.conn_factory, fake_processor)

        sample_bytes = _create_mp4_bytes(self.temp_dir / "valid.mp4")
        up_res = client.post(
            "/api/upload",
            files={"file": ("valid.mp4", sample_bytes, "video/mp4")},
        )
        self.assertEqual(up_res.status_code, 200)
        up = up_res.json()
        job_id = up["job_id"]
        self.created_job_ids.append(job_id)
        self.assertEqual(up["filename"], "valid.mp4")
        self.assertEqual(up["width"], 320)
        self.assertEqual(up["height"], 240)
        self.assertTrue(up["db_connected"])
        self.assertGreater(up["quality_report"]["sample_count"], 0)
        self.assertIn("overall_score", up["quality_report"])
        self.assertTrue(pg_store.ddl_executed)
        self.assertEqual(pg_store.quality_reports[job_id], up["quality_report"])

        pre_res = client.get(f"/api/results/{job_id}")
        self.assertEqual(pre_res.status_code, 409)

        start_res = client.post(
            f"/api/start/{job_id}",
            json={"frame_skip": 1, "conf": 0.25},
        )
        self.assertEqual(start_res.status_code, 202)

        dup_res = client.post(f"/api/start/{job_id}")
        self.assertEqual(dup_res.status_code, 409)

        gate.set()
        final_status = None
        for _ in range(30):
            st = client.get(f"/api/status/{job_id}")
            self.assertEqual(st.status_code, 200)
            final_status = st.json()
            if final_status["status"] == "completed":
                break
            time.sleep(0.05)

        self.assertIsNotNone(final_status)
        self.assertEqual(final_status["status"], "completed")
        self.assertEqual(final_status["progress"], 100.0)

        dup_after = client.post(f"/api/start/{job_id}")
        self.assertEqual(dup_after.status_code, 409)

        res = client.get(f"/api/results/{job_id}")
        self.assertEqual(res.status_code, 200)
        r_data = res.json()
        self.assertEqual(r_data["summary"]["total_unique_objects"], 2)
        self.assertEqual(r_data["summary"]["category_counts"]["humans"], 1)
        self.assertEqual(r_data["summary"]["category_counts"]["vehicles"], 1)

        recovery = client.get(f"/api/results/{job_id}/recovery")
        self.assertEqual(recovery.status_code, 200)
        self.assertEqual(recovery.json()["quality_report"], up["quality_report"])
        self.assertEqual(recovery.json()["vehicles"], [])
        self.assertEqual(client.get(f"/api/source-video/{job_id}").status_code, 200)

        vid_full = client.get(f"/api/video/{job_id}")
        self.assertEqual(vid_full.status_code, 200)
        self.assertEqual(vid_full.headers["content-type"], "video/mp4")

        vid_range = client.get(f"/api/video/{job_id}", headers={"Range": "bytes=0-127"})
        self.assertEqual(vid_range.status_code, 206)
        self.assertEqual(len(vid_range.content), 128)
        self.assertIn("bytes 0-127/", vid_range.headers["content-range"])

        vid_dl = client.get(f"/api/video/{job_id}?download=1")
        self.assertEqual(vid_dl.status_code, 200)
        self.assertIn("attachment", vid_dl.headers.get("content-disposition", ""))

        # History endpoint + verify PostgreSQL row stores compact metadata/paths only
        hist = client.get("/api/history")
        self.assertEqual(hist.status_code, 200)
        h_data = hist.json()
        self.assertTrue(h_data["db_connected"])
        self.assertEqual(h_data["count"], 1)
        stored_row = pg_store.rows[job_id]
        self.assertNotIn("frames", stored_row)
        self.assertNotIn("objects", stored_row)
        self.assertIn("file_paths", stored_row)

    def test_failed_job_stores_error(self) -> None:
        pg_store = FakePgStore()

        def failing_processor(**_kwargs):
            raise VideoProcessingError("Simulated decode failure")

        client, _ = self._build_client(pg_store.conn_factory, failing_processor)
        sample_bytes = _create_mp4_bytes(self.temp_dir / "fail.mp4")
        up = client.post(
            "/api/upload",
            files={"file": ("fail.mp4", sample_bytes, "video/mp4")},
        ).json()
        job_id = up["job_id"]
        self.created_job_ids.append(job_id)

        client.post(f"/api/start/{job_id}")
        final_status = None
        for _ in range(30):
            final_status = client.get(f"/api/status/{job_id}").json()
            if final_status["status"] == "failed":
                break
            time.sleep(0.05)

        self.assertEqual(final_status["status"], "failed")
        self.assertEqual(final_status["error"], "Simulated decode failure")

        res = client.get(f"/api/results/{job_id}")
        self.assertEqual(res.status_code, 400)
        self.assertIn("Simulated decode failure", res.json()["detail"])

    def test_cancel_processing_unlocks_new_upload(self) -> None:
        pg_store = FakePgStore()
        started_ev = threading.Event()
        from app.engine.pipeline import JobCancelledError

        def cancellable_processor(
            input_path, output_dir, output_prefix, frame_skip, conf, progress_callback, cancel_event
        ):
            started_ev.set()
            for _ in range(100):
                if cancel_event.is_set():
                    raise JobCancelledError("Cancelled by user.")
                time.sleep(0.02)
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_mp4 = out_dir / f"{output_prefix}_annotated.mp4"
            out_json = out_dir / f"{output_prefix}_tracking.json"
            _create_mp4_bytes(out_mp4, width=320, height=240, num_frames=4)
            out_json.write_text('{"frames": []}', encoding="utf-8")
            return {
                "annotated_video_path": str(out_mp4),
                "tracking_json_path": str(out_json),
                "video_info": {"filename": Path(input_path).name, "width": 320, "height": 240},
                "summary": {"total_unique_objects": 0, "category_counts": {"humans": 0, "vehicles": 0, "animals": 0}},
            }

        client, _ = self._build_client(pg_store.conn_factory, cancellable_processor)
        sample_bytes = _create_mp4_bytes(self.temp_dir / "cancel.mp4")

        up1 = client.post("/api/upload", files={"file": ("cancel1.mp4", sample_bytes, "video/mp4")}).json()
        jid1 = up1["job_id"]
        self.created_job_ids.append(jid1)
        self.assertEqual(client.post(f"/api/start/{jid1}").status_code, 202)
        self.assertTrue(started_ev.wait(timeout=2.0))

        # Cancel job 1 -> status becomes cancelled and lock is released
        c_res = client.post(f"/api/cancel/{jid1}")
        self.assertEqual(c_res.status_code, 200)
        self.assertEqual(c_res.json()["status"], "cancelled")

        # Immediately upload and start job 2 without 409 lock!
        up2 = client.post("/api/upload", files={"file": ("next2.mp4", sample_bytes, "video/mp4")})
        self.assertEqual(up2.status_code, 200)
        jid2 = up2.json()["job_id"]
        self.created_job_ids.append(jid2)
        self.assertEqual(client.post(f"/api/start/{jid2}").status_code, 202)
        # Cancel job 2 cleanly too
        self.assertEqual(client.post(f"/api/cancel/{jid2}").status_code, 200)

    def test_delete_job_removes_db_and_disk_files(self) -> None:
        pg_store = FakePgStore()
        client, _ = self._build_client(pg_store.conn_factory, lambda **kw: {})
        sample_bytes = _create_mp4_bytes(self.temp_dir / "todelete.mp4")

        up = client.post("/api/upload", files={"file": ("todelete.mp4", sample_bytes, "video/mp4")})
        self.assertEqual(up.status_code, 200)
        jid = up.json()["job_id"]
        self.created_job_ids.append(jid)

        # Confirm upload file and job directory exist and row is in DB
        self.assertTrue(any(UPLOAD_DIR.glob(f"{jid}_*")))
        self.assertIn(jid, pg_store.rows)

        # Delete job via API
        del_res = client.delete(f"/api/jobs/{jid}")
        self.assertEqual(del_res.status_code, 200)
        self.assertTrue(del_res.json()["deleted"])
        self.assertGreater(del_res.json()["freed_bytes"], 0)
        self.assertNotIn(jid, pg_store.rows)
        self.assertFalse(any(UPLOAD_DIR.glob(f"{jid}_*")))
        self.assertFalse((JOB_OUTPUT_DIR / jid).exists())

        # Deleting again returns 404
        self.assertEqual(client.delete(f"/api/jobs/{jid}").status_code, 404)

    def test_stale_processing_job_recovers_after_restart(self) -> None:
        pg_store = FakePgStore()
        repo = JobRepository(conn_factory=pg_store.conn_factory)
        repo.create_job(
            {
                "job_id": "stale92job",
                "filename": "crashed.mp4",
                "status": "processing",
                "progress": 92.0,
                "progress_message": "Re-encoding annotated video to H.264...",
                "file_paths": {},
            }
        )
        client = TestClient(create_app(manager=JobManager(repository=repo, processor_fn=lambda **kw: {})))
        st = client.get("/api/status/stale92job")
        self.assertEqual(st.status_code, 200)
        data = st.json()
        self.assertEqual(data["status"], "failed")
        self.assertIn("server restart", data["error"].lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)

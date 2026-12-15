"""PostgreSQL persistence for job metadata, status, progress, summaries, and file paths.

Large tracking JSON files and video files are always kept on disk; only compact
metadata and file paths are stored in PostgreSQL. If PostgreSQL is unreachable,
methods surface a clear error message without crashing the application.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.config import (
    DATABASE_URL,
    JOB_OUTPUT_DIR,
    PG_CONNECT_TIMEOUT_SEC,
    PG_JOBS_TABLE,
    PG_PLATE_READINGS_TABLE,
    PG_TRACKED_OBJECTS_TABLE,
    PG_ZONES_TABLE,
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _ts_to_iso(val: Any) -> Optional[str]:
    """Normalize a datetime or string timestamp to ISO-8601 string."""
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.isoformat()
    return str(val)


def _row_to_job_doc(row: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a PostgreSQL row dict into the standard job metadata dict."""
    return {
        "job_id": row["job_id"],
        "filename": row.get("filename"),
        "file_size_bytes": row.get("file_size_bytes"),
        "duration_seconds": row.get("duration_seconds"),
        "fps": row.get("fps"),
        "frame_count": row.get("frame_count"),
        "width": row.get("width"),
        "height": row.get("height"),
        "original_width": row.get("original_width"),
        "original_height": row.get("original_height"),
        "status": row.get("status"),
        "progress": row.get("progress", 0.0),
        "progress_message": row.get("progress_message"),
        "error": row.get("error"),
        "frame_skip": row.get("frame_skip"),
        "conf": row.get("conf"),
        "video_info": row.get("video_info"),
        "summary": row.get("summary"),
        "file_paths": row.get("file_paths") or {},
        "created_at": _ts_to_iso(row.get("created_at")),
        "updated_at": _ts_to_iso(row.get("updated_at")),
        "started_at": _ts_to_iso(row.get("started_at")),
        "completed_at": _ts_to_iso(row.get("completed_at")),
    }


class JobRepository:
    """Manages job metadata in PostgreSQL with graceful fallback when Postgres is down."""

    def __init__(
        self,
        database_url: str = DATABASE_URL,
        table_name: str = PG_JOBS_TABLE,
        zones_table: str = PG_ZONES_TABLE,
        tracked_objects_table: str = PG_TRACKED_OBJECTS_TABLE,
        plate_readings_table: str = PG_PLATE_READINGS_TABLE,
        connect_timeout: int = PG_CONNECT_TIMEOUT_SEC,
        conn_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        for tname in (table_name, zones_table, tracked_objects_table, plate_readings_table):
            if not tname.isidentifier():
                raise ValueError(f"Invalid PostgreSQL table name: {tname}")

        self.database_url = database_url
        self.table_name = table_name
        self.zones_table = zones_table
        self.tracked_objects_table = tracked_objects_table
        self.plate_readings_table = plate_readings_table
        self.connect_timeout = connect_timeout
        self._conn_factory = conn_factory
        self._lock = threading.Lock()
        self._schema_ready = False
        self._memory_jobs: Dict[str, Dict[str, Any]] = {}
        self._last_db_error: Optional[str] = None

    def _connect(self):
        if self._conn_factory is not None:
            return self._conn_factory()
        return psycopg.connect(
            self.database_url,
            connect_timeout=self.connect_timeout,
            row_factory=dict_row,
        )

    def _ensure_schema(self, conn) -> None:
        if self._schema_ready:
            return
        ddl = f"""
        CREATE TABLE IF NOT EXISTS {self.table_name} (
            job_id TEXT PRIMARY KEY,
            filename TEXT,
            file_size_bytes BIGINT,
            duration_seconds DOUBLE PRECISION,
            fps DOUBLE PRECISION,
            frame_count INTEGER,
            width INTEGER,
            height INTEGER,
            original_width INTEGER,
            original_height INTEGER,
            status TEXT NOT NULL,
            progress DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            progress_message TEXT,
            error TEXT,
            frame_skip INTEGER,
            conf DOUBLE PRECISION,
            video_info JSONB,
            summary JSONB,
            file_paths JSONB,
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL,
            started_at TIMESTAMPTZ,
            completed_at TIMESTAMPTZ
        );
        CREATE INDEX IF NOT EXISTS idx_{self.table_name}_created_at
            ON {self.table_name} (created_at DESC);
        CREATE TABLE IF NOT EXISTS {self.zones_table} (
            zone_id TEXT NOT NULL,
            job_id TEXT NOT NULL,
            zone_json JSONB NOT NULL,
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL,
            PRIMARY KEY (job_id, zone_id)
        );
        CREATE INDEX IF NOT EXISTS idx_{self.zones_table}_job_id
            ON {self.zones_table} (job_id, created_at ASC);
        CREATE TABLE IF NOT EXISTS {self.tracked_objects_table} (
            id SERIAL PRIMARY KEY,
            job_id TEXT NOT NULL,
            track_id INTEGER NOT NULL,
            class_name TEXT NOT NULL,
            category TEXT,
            first_frame INTEGER,
            last_frame INTEGER,
            frame_count INTEGER,
            first_seen_sec DOUBLE PRECISION,
            last_seen_sec DOUBLE PRECISION,
            time_on_screen_sec DOUBLE PRECISION,
            avg_confidence DOUBLE PRECISION,
            displacement_px DOUBLE PRECISION,
            path_length_px DOUBLE PRECISION,
            dominant_direction TEXT,
            plate_text TEXT,
            plate_confidence DOUBLE PRECISION,
            plate_image_path TEXT,
            plate_uncertain BOOLEAN NOT NULL DEFAULT FALSE,
            plate_view TEXT,
            plate_timestamp_sec DOUBLE PRECISION,
            plate_clarity_score DOUBLE PRECISION,
            front_plate JSONB,
            rear_plate JSONB,
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL,
            UNIQUE (job_id, track_id)
        );
        ALTER TABLE {self.tracked_objects_table}
            ADD COLUMN IF NOT EXISTS plate_text TEXT;
        ALTER TABLE {self.tracked_objects_table}
            ADD COLUMN IF NOT EXISTS plate_confidence DOUBLE PRECISION;
        ALTER TABLE {self.tracked_objects_table}
            ADD COLUMN IF NOT EXISTS plate_image_path TEXT;
        ALTER TABLE {self.tracked_objects_table}
            ADD COLUMN IF NOT EXISTS plate_uncertain BOOLEAN NOT NULL DEFAULT FALSE;
        ALTER TABLE {self.tracked_objects_table}
            ADD COLUMN IF NOT EXISTS plate_view TEXT;
        ALTER TABLE {self.tracked_objects_table}
            ADD COLUMN IF NOT EXISTS plate_timestamp_sec DOUBLE PRECISION;
        ALTER TABLE {self.tracked_objects_table}
            ADD COLUMN IF NOT EXISTS plate_clarity_score DOUBLE PRECISION;
        ALTER TABLE {self.tracked_objects_table}
            ADD COLUMN IF NOT EXISTS front_plate JSONB;
        ALTER TABLE {self.tracked_objects_table}
            ADD COLUMN IF NOT EXISTS rear_plate JSONB;
        CREATE INDEX IF NOT EXISTS idx_{self.tracked_objects_table}_job_id
            ON {self.tracked_objects_table} (job_id, track_id ASC);
        CREATE TABLE IF NOT EXISTS {self.plate_readings_table} (
            id SERIAL PRIMARY KEY,
            tracked_object_id INTEGER NOT NULL REFERENCES {self.tracked_objects_table}(id) ON DELETE CASCADE,
            job_id TEXT NOT NULL,
            frame INTEGER NOT NULL,
            timestamp_sec DOUBLE PRECISION,
            plate_view TEXT,
            raw_text TEXT,
            cleaned_text TEXT,
            confidence DOUBLE PRECISION,
            clarity_score DOUBLE PRECISION,
            sharpness DOUBLE PRECISION,
            crop_path TEXT,
            created_at TIMESTAMPTZ NOT NULL
        );
        ALTER TABLE {self.plate_readings_table}
            ADD COLUMN IF NOT EXISTS timestamp_sec DOUBLE PRECISION;
        ALTER TABLE {self.plate_readings_table}
            ADD COLUMN IF NOT EXISTS plate_view TEXT;
        ALTER TABLE {self.plate_readings_table}
            ADD COLUMN IF NOT EXISTS clarity_score DOUBLE PRECISION;
        ALTER TABLE {self.plate_readings_table}
            ADD COLUMN IF NOT EXISTS sharpness DOUBLE PRECISION;
        CREATE INDEX IF NOT EXISTS idx_{self.plate_readings_table}_tracked_obj
            ON {self.plate_readings_table} (tracked_object_id, frame ASC);
        CREATE INDEX IF NOT EXISTS idx_{self.plate_readings_table}_job_id
            ON {self.plate_readings_table} (job_id, frame ASC);
        """
        with conn.cursor() as cur:
            cur.execute(ddl)
        conn.commit()
        self._schema_ready = True

    def check_connection(self) -> Tuple[bool, Optional[str]]:
        """Verify PostgreSQL connectivity and schema readiness."""
        try:
            with self._connect() as conn:
                self._ensure_schema(conn)
                with conn.cursor() as cur:
                    cur.execute("SELECT 1;")
                    cur.fetchone()
            self._last_db_error = None
            return True, None
        except (psycopg.Error, OSError) as exc:
            msg = (
                f"PostgreSQL is unavailable ({exc.__class__.__name__}: {exc}). "
                "Check DATABASE_URL in .env or ensure the PostgreSQL server is running."
            )
            self._last_db_error = msg
            return False, msg
        except Exception as exc:
            msg = f"PostgreSQL connection error: {exc}"
            self._last_db_error = msg
            return False, msg

    def _meta_file_path(self, job_id: str) -> Path:
        return JOB_OUTPUT_DIR / job_id / "job_meta.json"

    def _save_local_meta(self, doc: Dict[str, Any]) -> None:
        """Persist compact metadata mirror on disk so active/recent jobs stay accessible."""
        job_id = doc["job_id"]
        meta_path = self._meta_file_path(job_id)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)

    def _load_local_meta(self, job_id: str) -> Optional[Dict[str, Any]]:
        meta_path = self._meta_file_path(job_id)
        if not meta_path.exists():
            return None
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def _upsert_sql(self) -> str:
        return f"""
        INSERT INTO {self.table_name} (
            job_id, filename, file_size_bytes, duration_seconds, fps, frame_count,
            width, height, original_width, original_height, status, progress,
            progress_message, error, frame_skip, conf, video_info, summary,
            file_paths, created_at, updated_at, started_at, completed_at
        ) VALUES (
            %(job_id)s, %(filename)s, %(file_size_bytes)s, %(duration_seconds)s,
            %(fps)s, %(frame_count)s, %(width)s, %(height)s,
            %(original_width)s, %(original_height)s, %(status)s, %(progress)s,
            %(progress_message)s, %(error)s, %(frame_skip)s, %(conf)s,
            %(video_info)s, %(summary)s, %(file_paths)s,
            %(created_at)s, %(updated_at)s, %(started_at)s, %(completed_at)s
        )
        ON CONFLICT (job_id) DO UPDATE SET
            filename = EXCLUDED.filename,
            file_size_bytes = EXCLUDED.file_size_bytes,
            duration_seconds = EXCLUDED.duration_seconds,
            fps = EXCLUDED.fps,
            frame_count = EXCLUDED.frame_count,
            width = EXCLUDED.width,
            height = EXCLUDED.height,
            original_width = EXCLUDED.original_width,
            original_height = EXCLUDED.original_height,
            status = EXCLUDED.status,
            progress = EXCLUDED.progress,
            progress_message = EXCLUDED.progress_message,
            error = EXCLUDED.error,
            frame_skip = EXCLUDED.frame_skip,
            conf = EXCLUDED.conf,
            video_info = EXCLUDED.video_info,
            summary = EXCLUDED.summary,
            file_paths = EXCLUDED.file_paths,
            updated_at = EXCLUDED.updated_at,
            started_at = EXCLUDED.started_at,
            completed_at = EXCLUDED.completed_at;
        """

    def _to_params(self, doc: Dict[str, Any]) -> Dict[str, Any]:
        now = utc_now_iso()
        return {
            "job_id": doc["job_id"],
            "filename": doc.get("filename"),
            "file_size_bytes": doc.get("file_size_bytes"),
            "duration_seconds": doc.get("duration_seconds"),
            "fps": doc.get("fps"),
            "frame_count": doc.get("frame_count"),
            "width": doc.get("width"),
            "height": doc.get("height"),
            "original_width": doc.get("original_width"),
            "original_height": doc.get("original_height"),
            "status": doc.get("status") or "uploaded",
            "progress": float(doc.get("progress") or 0.0),
            "progress_message": doc.get("progress_message"),
            "error": doc.get("error"),
            "frame_skip": doc.get("frame_skip"),
            "conf": doc.get("conf"),
            "video_info": Jsonb(doc["video_info"]) if doc.get("video_info") is not None else None,
            "summary": Jsonb(doc["summary"]) if doc.get("summary") is not None else None,
            "file_paths": Jsonb(doc.get("file_paths") or {}),
            "created_at": doc.get("created_at") or now,
            "updated_at": doc.get("updated_at") or now,
            "started_at": doc.get("started_at"),
            "completed_at": doc.get("completed_at"),
        }

    def create_job(self, job_doc: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[str]]:
        """Insert a new job metadata row. Returns (saved_doc, db_error_if_any)."""
        doc = dict(job_doc)
        doc.setdefault("created_at", utc_now_iso())
        doc["updated_at"] = utc_now_iso()

        with self._lock:
            self._memory_jobs[doc["job_id"]] = dict(doc)
            self._save_local_meta(doc)

        try:
            with self._connect() as conn:
                self._ensure_schema(conn)
                with conn.cursor() as cur:
                    cur.execute(self._upsert_sql(), self._to_params(doc))
                conn.commit()
            self._last_db_error = None
            return doc, None
        except (psycopg.Error, OSError) as exc:
            err = (
                f"PostgreSQL write failed ({exc.__class__.__name__}); "
                "using local disk metadata only until PostgreSQL is available."
            )
            self._last_db_error = err
            return doc, err

    def update_job(
        self, job_id: str, updates: Dict[str, Any]
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Update job fields in memory/disk and PostgreSQL. Returns (doc, db_error_if_any)."""
        patch = dict(updates)
        patch["updated_at"] = utc_now_iso()

        with self._lock:
            current = (
                self._memory_jobs.get(job_id)
                or self._load_local_meta(job_id)
                or {"job_id": job_id, "created_at": patch["updated_at"]}
            )
            current.update(patch)
            self._memory_jobs[job_id] = current
            self._save_local_meta(current)

        try:
            with self._connect() as conn:
                self._ensure_schema(conn)
                with conn.cursor() as cur:
                    cur.execute(self._upsert_sql(), self._to_params(current))
                conn.commit()
            self._last_db_error = None
            return dict(current), None
        except (psycopg.Error, OSError) as exc:
            err = f"PostgreSQL update failed ({exc.__class__.__name__})."
            self._last_db_error = err
            return dict(current), err

    def get_job(self, job_id: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Fetch a job row from PostgreSQL, falling back cleanly if PostgreSQL is down."""
        try:
            with self._connect() as conn:
                self._ensure_schema(conn)
                with conn.cursor() as cur:
                    cur.execute(
                        f"SELECT * FROM {self.table_name} WHERE job_id = %s;",
                        (job_id,),
                    )
                    row = cur.fetchone()
            self._last_db_error = None
            if row is not None:
                doc = _row_to_job_doc(row)
                with self._lock:
                    self._memory_jobs[job_id] = dict(doc)
                return doc, None
        except (psycopg.Error, OSError) as exc:
            err = f"PostgreSQL read failed ({exc.__class__.__name__})."
            self._last_db_error = err
            with self._lock:
                local = self._memory_jobs.get(job_id) or self._load_local_meta(job_id)
            return (dict(local) if local else None), err

        with self._lock:
            local = self._memory_jobs.get(job_id) or self._load_local_meta(job_id)
        return (dict(local) if local else None), None

    def list_history(self, limit: int = 50) -> Tuple[List[Dict[str, Any]], bool, Optional[str]]:
        """List recent jobs from PostgreSQL. Returns (items, db_connected, db_error)."""
        try:
            with self._connect() as conn:
                self._ensure_schema(conn)
                with conn.cursor() as cur:
                    cur.execute(
                        f"SELECT * FROM {self.table_name} ORDER BY created_at DESC LIMIT %s;",
                        (limit,),
                    )
                    rows = cur.fetchall()
            self._last_db_error = None
            items = [_row_to_job_doc(r) for r in rows]
            return items, True, None
        except (psycopg.Error, OSError) as exc:
            err = (
                f"PostgreSQL is unavailable ({exc.__class__.__name__}). "
                "History cannot be loaded from PostgreSQL; check DATABASE_URL in .env."
            )
            self._last_db_error = err
            fallback: List[Dict[str, Any]] = []
            if JOB_OUTPUT_DIR.exists():
                for meta_file in JOB_OUTPUT_DIR.glob("*/job_meta.json"):
                    try:
                        with open(meta_file, "r", encoding="utf-8") as f:
                            fallback.append(json.load(f))
                    except Exception:
                        continue
            fallback.sort(key=lambda d: d.get("created_at", ""), reverse=True)
            return fallback[:limit], False, err

    def delete_job(self, job_id: str) -> Tuple[bool, Optional[str]]:
        """Delete a job row and its associated zones from PostgreSQL and memory."""
        with self._lock:
            existed_local = job_id in self._memory_jobs or self._meta_file_path(job_id).exists()
            self._memory_jobs.pop(job_id, None)

        try:
            with self._connect() as conn:
                self._ensure_schema(conn)
                with conn.cursor() as cur:
                    cur.execute(
                        f"DELETE FROM {self.plate_readings_table} WHERE job_id = %s;",
                        (job_id,),
                    )
                    cur.execute(
                        f"DELETE FROM {self.tracked_objects_table} WHERE job_id = %s;",
                        (job_id,),
                    )
                    cur.execute(
                        f"DELETE FROM {self.zones_table} WHERE job_id = %s;",
                        (job_id,),
                    )
                    cur.execute(
                        f"DELETE FROM {self.table_name} WHERE job_id = %s;",
                        (job_id,),
                    )
                    deleted_db = (cur.rowcount or 0) > 0
                conn.commit()
            self._last_db_error = None
            return bool(deleted_db or existed_local), None
        except (psycopg.Error, OSError) as exc:
            err = f"PostgreSQL delete failed ({exc.__class__.__name__}); removed local files only."
            self._last_db_error = err
            return existed_local, err

    def _zones_file_path(self, job_id: str) -> Path:
        return JOB_OUTPUT_DIR / job_id / "zones.json"

    def _load_local_zones(self, job_id: str) -> List[Dict[str, Any]]:
        zpath = self._zones_file_path(job_id)
        if not zpath.exists():
            return []
        try:
            data = json.loads(zpath.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save_local_zones(self, job_id: str, zones: List[Dict[str, Any]]) -> None:
        zpath = self._zones_file_path(job_id)
        zpath.parent.mkdir(parents=True, exist_ok=True)
        zpath.write_text(json.dumps(zones, indent=2), encoding="utf-8")

    def list_zones(self, job_id: str) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        """List saved zones for job_id from PostgreSQL (with local fallback)."""
        try:
            with self._connect() as conn:
                self._ensure_schema(conn)
                with conn.cursor() as cur:
                    cur.execute(
                        f"SELECT zone_json FROM {self.zones_table} "
                        f"WHERE job_id = %s ORDER BY created_at ASC;",
                        (job_id,),
                    )
                    rows = cur.fetchall()
            zones = [dict(r["zone_json"]) for r in rows]
            self._save_local_zones(job_id, zones)
            return zones, None
        except (psycopg.Error, OSError) as exc:
            err = f"PostgreSQL zones read failed ({exc.__class__.__name__}); loaded local zones."
            return self._load_local_zones(job_id), err

    def upsert_zone(
        self, job_id: str, zone: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """Create or update a single zone for job_id."""
        now = utc_now_iso()
        local = self._load_local_zones(job_id)
        idx = next((i for i, z in enumerate(local) if z.get("zone_id") == zone["zone_id"]), None)
        if idx is None:
            local.append(dict(zone))
        else:
            local[idx] = dict(zone)
        self._save_local_zones(job_id, local)

        try:
            with self._connect() as conn:
                self._ensure_schema(conn)
                with conn.cursor() as cur:
                    cur.execute(
                        f"""
                        INSERT INTO {self.zones_table} (
                            zone_id, job_id, zone_json, created_at, updated_at
                        ) VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT (job_id, zone_id) DO UPDATE SET
                            zone_json = EXCLUDED.zone_json,
                            updated_at = EXCLUDED.updated_at;
                        """,
                        (zone["zone_id"], job_id, Jsonb(zone), now, now),
                    )
                conn.commit()
            return dict(zone), None
        except (psycopg.Error, OSError) as exc:
            err = f"PostgreSQL zone save failed ({exc.__class__.__name__}); saved locally."
            return dict(zone), err

    def delete_zone(self, job_id: str, zone_id: str) -> Tuple[bool, Optional[str]]:
        """Delete a single zone by zone_id for job_id."""
        local = self._load_local_zones(job_id)
        new_local = [z for z in local if z.get("zone_id") != zone_id]
        deleted_local = len(new_local) != len(local)
        self._save_local_zones(job_id, new_local)

        try:
            with self._connect() as conn:
                self._ensure_schema(conn)
                with conn.cursor() as cur:
                    cur.execute(
                        f"DELETE FROM {self.zones_table} WHERE job_id = %s AND zone_id = %s;",
                        (job_id, zone_id),
                    )
                    deleted_db = (cur.rowcount or 0) > 0
                conn.commit()
            return bool(deleted_db or deleted_local), None
        except (psycopg.Error, OSError) as exc:
            err = f"PostgreSQL zone delete failed ({exc.__class__.__name__}); updated locally."
            return deleted_local, err

    def replace_zones(
        self, job_id: str, zones: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        """Replace all zones for job_id (used by Clear All and JSON Import)."""
        now = utc_now_iso()
        self._save_local_zones(job_id, [dict(z) for z in zones])

        try:
            with self._connect() as conn:
                self._ensure_schema(conn)
                with conn.cursor() as cur:
                    cur.execute(
                        f"DELETE FROM {self.zones_table} WHERE job_id = %s;",
                        (job_id,),
                    )
                    for z in zones:
                        cur.execute(
                            f"""
                            INSERT INTO {self.zones_table} (
                                zone_id, job_id, zone_json, created_at, updated_at
                            ) VALUES (%s, %s, %s, %s, %s);
                            """,
                            (z["zone_id"], job_id, Jsonb(z), now, now),
                        )
                conn.commit()
            return [dict(z) for z in zones], None
        except (psycopg.Error, OSError) as exc:
            err = f"PostgreSQL zones replace failed ({exc.__class__.__name__}); saved locally."
            return [dict(z) for z in zones], err

    def _anpr_file_path(self, job_id: str) -> Path:
        return JOB_OUTPUT_DIR / job_id / "anpr_records.json"

    def _save_local_anpr(
        self, job_id: str, objects: List[Dict[str, Any]], plate_readings: List[Dict[str, Any]]
    ) -> None:
        apath = self._anpr_file_path(job_id)
        apath.parent.mkdir(parents=True, exist_ok=True)
        apath.write_text(
            json.dumps({"objects": objects, "plate_readings": plate_readings}, indent=2),
            encoding="utf-8",
        )

    def _load_local_anpr(self, job_id: str) -> Dict[str, Any]:
        apath = self._anpr_file_path(job_id)
        if not apath.exists():
            return {"objects": [], "plate_readings": []}
        try:
            data = json.loads(apath.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {
                    "objects": data.get("objects") or [],
                    "plate_readings": data.get("plate_readings") or [],
                }
        except Exception:
            pass
        return {"objects": [], "plate_readings": []}

    def save_tracking_anpr_data(
        self,
        job_id: str,
        objects: List[Dict[str, Any]],
        plate_readings: List[Dict[str, Any]],
    ) -> Tuple[bool, Optional[str]]:
        """Persist tracked_objects (with plate info) and plate_readings to PostgreSQL + disk."""
        now = utc_now_iso()
        self._save_local_anpr(job_id, objects, plate_readings)
        if not objects and not plate_readings:
            return True, None

        try:
            with self._connect() as conn:
                self._ensure_schema(conn)
                track_to_db_id: Dict[int, int] = {}
                with conn.cursor() as cur:
                    cur.execute(
                        f"DELETE FROM {self.plate_readings_table} WHERE job_id = %s;",
                        (job_id,),
                    )
                    cur.execute(
                        f"DELETE FROM {self.tracked_objects_table} WHERE job_id = %s;",
                        (job_id,),
                    )
                    for obj in objects:
                        cur.execute(
                            f"""
                            INSERT INTO {self.tracked_objects_table} (
                                job_id, track_id, class_name, category, first_frame, last_frame,
                                frame_count, first_seen_sec, last_seen_sec, time_on_screen_sec,
                                avg_confidence, displacement_px, path_length_px, dominant_direction,
                                plate_text, plate_confidence, plate_image_path, plate_uncertain,
                                plate_view, plate_timestamp_sec, plate_clarity_score,
                                front_plate, rear_plate, created_at, updated_at
                            ) VALUES (
                                %s, %s, %s, %s, %s, %s,
                                %s, %s, %s, %s,
                                %s, %s, %s, %s,
                                %s, %s, %s, %s,
                                %s, %s, %s,
                                %s, %s, %s, %s
                            ) RETURNING id;
                            """,
                            (
                                job_id,
                                int(obj["track_id"]),
                                obj.get("class_name", ""),
                                obj.get("category"),
                                obj.get("first_frame"),
                                obj.get("last_frame"),
                                obj.get("frame_count"),
                                obj.get("first_seen_sec"),
                                obj.get("last_seen_sec"),
                                obj.get("time_on_screen_sec"),
                                obj.get("avg_confidence"),
                                obj.get("displacement_px"),
                                obj.get("path_length_px"),
                                obj.get("dominant_direction"),
                                obj.get("plate_text"),
                                obj.get("plate_confidence"),
                                obj.get("plate_image_path"),
                                bool(obj.get("plate_uncertain", False)),
                                obj.get("plate_view"),
                                obj.get("plate_timestamp_sec"),
                                obj.get("plate_clarity_score"),
                                Jsonb(obj["front_plate"]) if obj.get("front_plate") is not None else None,
                                Jsonb(obj["rear_plate"]) if obj.get("rear_plate") is not None else None,
                                now,
                                now,
                            ),
                        )
                        row = cur.fetchone()
                        if row and "id" in row:
                            track_to_db_id[int(obj["track_id"])] = int(row["id"])

                    for rec in plate_readings:
                        tid = int(rec["track_id"])
                        tracked_obj_id = track_to_db_id.get(tid)
                        if tracked_obj_id is None:
                            continue
                        cur.execute(
                            f"""
                            INSERT INTO {self.plate_readings_table} (
                                tracked_object_id, job_id, frame, timestamp_sec, plate_view,
                                raw_text, cleaned_text, confidence, clarity_score, sharpness,
                                crop_path, created_at
                            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                            """,
                            (
                                tracked_obj_id,
                                job_id,
                                int(rec["frame"]),
                                rec.get("timestamp_sec"),
                                rec.get("plate_view"),
                                rec.get("raw_text"),
                                rec.get("cleaned_text"),
                                rec.get("confidence"),
                                rec.get("clarity_score"),
                                rec.get("sharpness"),
                                rec.get("crop_path"),
                                now,
                            ),
                        )
                conn.commit()
            return True, None
        except (psycopg.Error, OSError) as exc:
            err = f"PostgreSQL ANPR save failed ({exc.__class__.__name__}); saved locally."
            return False, err

    def list_tracked_objects(self, job_id: str) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        """List persisted tracked_objects for job_id (with local fallback)."""
        try:
            with self._connect() as conn:
                self._ensure_schema(conn)
                with conn.cursor() as cur:
                    cur.execute(
                        f"SELECT * FROM {self.tracked_objects_table} WHERE job_id = %s ORDER BY track_id ASC;",
                        (job_id,),
                    )
                    rows = cur.fetchall()
            if rows:
                return [dict(r) for r in rows], None
        except (psycopg.Error, OSError) as exc:
            err = f"PostgreSQL tracked_objects read failed ({exc.__class__.__name__}); loaded local data."
            return self._load_local_anpr(job_id)["objects"], err

        return self._load_local_anpr(job_id)["objects"], None

    def list_plate_readings(
        self, job_id: str, track_id: Optional[int] = None
    ) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        """List individual plate_readings for job_id (optionally filtered by track_id)."""
        try:
            with self._connect() as conn:
                self._ensure_schema(conn)
                with conn.cursor() as cur:
                    if track_id is not None:
                        cur.execute(
                            f"""
                            SELECT pr.*, tobj.track_id
                            FROM {self.plate_readings_table} pr
                            JOIN {self.tracked_objects_table} tobj ON pr.tracked_object_id = tobj.id
                            WHERE pr.job_id = %s AND tobj.track_id = %s
                            ORDER BY pr.frame ASC;
                            """,
                            (job_id, int(track_id)),
                        )
                    else:
                        cur.execute(
                            f"""
                            SELECT pr.*, tobj.track_id
                            FROM {self.plate_readings_table} pr
                            JOIN {self.tracked_objects_table} tobj ON pr.tracked_object_id = tobj.id
                            WHERE pr.job_id = %s
                            ORDER BY pr.frame ASC;
                            """,
                            (job_id,),
                        )
                    rows = cur.fetchall()
            if rows:
                return [dict(r) for r in rows], None
        except (psycopg.Error, OSError) as exc:
            err = f"PostgreSQL plate_readings read failed ({exc.__class__.__name__}); loaded local data."
            local = self._load_local_anpr(job_id)["plate_readings"]
            if track_id is not None:
                local = [r for r in local if int(r.get("track_id", -1)) == int(track_id)]
            return local, err

        local = self._load_local_anpr(job_id)["plate_readings"]
        if track_id is not None:
            local = [r for r in local if int(r.get("track_id", -1)) == int(track_id)]
        return local, None

"""Background job orchestration, duplicate-run protection, and progress tracking."""

from __future__ import annotations

import inspect
import json
import logging
import os
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from app.config import (
    DEFAULT_CONFIDENCE,
    DEFAULT_IMGSZ,
    JOB_OUTPUT_DIR,
    PLATE_AUTO_ENHANCE_DEFAULT,
    PLATE_ENHANCEMENT_CACHE_DIR,
    UPLOAD_DIR,
)
from app.db.postgres import JobRepository, utc_now_iso
from app.engine.pipeline import JobCancelledError, VideoProcessingError, process_video
from app.engine.video_io import VideoMetadata
from app.services.plate_recovery import purge_expired_enhancement_cache

logger = logging.getLogger(__name__)


class DuplicateProcessingError(Exception):
    """Raised when attempting to start an already-active or completed job."""


class JobNotFoundError(Exception):
    """Raised when a requested job_id does not exist."""


class JobManager:
    """Coordinates background video analysis jobs with duplicate-run blocking."""

    def __init__(
        self,
        repository: Optional[JobRepository] = None,
        processor_fn: Callable[..., Dict[str, Any]] = process_video,
    ) -> None:
        expired_cache_count = purge_expired_enhancement_cache()
        if expired_cache_count:
            logger.info("Removed %s expired plate enhancement cache files.", expired_cache_count)
        self.repo = repository or JobRepository()
        self.processor_fn = processor_fn
        self._lock = threading.Lock()
        self._active_job_id: Optional[str] = None
        self._running_jobs: set[str] = set()
        self._live_progress: Dict[str, Tuple[float, str]] = {}
        self._cancel_events: Dict[str, threading.Event] = {}

    def create_uploaded_job(
        self,
        meta: VideoMetadata,
        original_filename: str,
        job_id: Optional[str] = None,
        quality_report: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """Persist metadata for a newly uploaded & validated video."""
        jid = job_id or uuid.uuid4().hex[:12]
        doc: Dict[str, Any] = {
            "job_id": jid,
            "filename": original_filename,
            "file_size_bytes": meta.file_size_bytes,
            "duration_seconds": round(meta.duration_seconds, 3),
            "fps": round(meta.fps, 3),
            "frame_count": meta.frame_count,
            "width": meta.resized_width,
            "height": meta.resized_height,
            "original_width": meta.original_width,
            "original_height": meta.original_height,
            "status": "uploaded",
            "progress": 0.0,
            "progress_message": "Ready to start analysis.",
            "error": None,
            "automatic_enhancement": PLATE_AUTO_ENHANCE_DEFAULT,
            "quality_report": quality_report,
            "video_info": None,
            "summary": None,
            "file_paths": {
                "input_video": str(meta.path),
                "annotated_video": None,
                "tracking_json": None,
            },
            "started_at": None,
            "completed_at": None,
        }
        return self.repo.create_job(doc)

    def start_job(
        self,
        job_id: str,
        frame_skip: int = 1,
        conf: float = DEFAULT_CONFIDENCE,
        imgsz: int = DEFAULT_IMGSZ,
        automatic_enhancement: bool = PLATE_AUTO_ENHANCE_DEFAULT,
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """Start background processing for job_id, blocking duplicate runs."""
        with self._lock:
            job, db_err = self.repo.get_job(job_id)
            if job is None:
                raise JobNotFoundError(f"Job '{job_id}' was not found.")

            status = job.get("status")
            if status in {"queued", "processing"}:
                raise DuplicateProcessingError(
                    f"Job '{job_id}' is already {status}."
                )
            if status == "completed":
                raise DuplicateProcessingError(
                    f"Job '{job_id}' has already been processed."
                )
            if (
                self._active_job_id is not None
                and self._active_job_id != job_id
                and self._active_job_id in self._running_jobs
            ):
                raise DuplicateProcessingError(
                    f"Another job ('{self._active_job_id}') is currently processing. "
                    "Please wait for it to finish."
                )

            input_path = (job.get("file_paths") or {}).get("input_video")
            if not input_path or not Path(input_path).exists():
                raise VideoProcessingError("Uploaded source video is missing on disk.")

            self._active_job_id = job_id
            self._running_jobs.add(job_id)
            cancel_event = threading.Event()
            self._cancel_events[job_id] = cancel_event
            self._live_progress[job_id] = (0.0, "Queued for processing...")
            updated, db_err = self.repo.update_job(
                job_id,
                {
                    "status": "queued",
                    "progress": 0.0,
                    "progress_message": "Queued for processing...",
                    "error": None,
                    "frame_skip": frame_skip,
                    "conf": conf,
                    "automatic_enhancement": bool(automatic_enhancement),
                    "started_at": utc_now_iso(),
                    "completed_at": None,
                },
            )

        worker = threading.Thread(
            target=self._run_worker,
            args=(job_id, Path(input_path), frame_skip, conf, imgsz, automatic_enhancement, cancel_event),
            daemon=True,
        )
        worker.start()
        return updated or job, db_err

    def cancel_job(self, job_id: str) -> Tuple[Dict[str, Any], Optional[str]]:
        """Cancel an uploaded, queued, or actively processing job immediately."""
        with self._lock:
            job, db_err = self.repo.get_job(job_id)
            if job is None:
                raise JobNotFoundError(f"Job '{job_id}' was not found.")

            ev = self._cancel_events.get(job_id)
            if ev is not None:
                ev.set()

            if self._active_job_id == job_id:
                self._active_job_id = None

            status = job.get("status")
            if status in {"completed", "failed", "cancelled"}:
                return job, db_err

            self._live_progress[job_id] = (float(job.get("progress") or 0.0), "Cancelled by user.")
            updated, db_err = self.repo.update_job(
                job_id,
                {
                    "status": "cancelled",
                    "progress_message": "Cancelled by user.",
                    "error": None,
                    "completed_at": utc_now_iso(),
                },
            )
            return updated or job, db_err

    def _run_worker(
        self,
        job_id: str,
        input_path: Path,
        frame_skip: int,
        conf: float,
        imgsz: int,
        automatic_enhancement: bool,
        cancel_event: threading.Event,
    ) -> None:
        """Background worker that executes the Stage 1 engine and persists status."""
        last_persisted_pct = -5.0
        if cancel_event.is_set():
            with self._lock:
                if self._active_job_id == job_id:
                    self._active_job_id = None
            return

        self.repo.update_job(
            job_id,
            {
                "status": "processing",
                "progress": 1.0,
                "progress_message": "Initializing object detection and tracking...",
            },
        )
        with self._lock:
            self._live_progress[job_id] = (1.0, "Initializing object detection and tracking...")

        def on_progress(pct: float, msg: str) -> None:
            nonlocal last_persisted_pct
            if cancel_event.is_set():
                return
            with self._lock:
                self._live_progress[job_id] = (pct, msg)
            if pct - last_persisted_pct >= 5.0 or pct >= 90.0:
                last_persisted_pct = pct
                self.repo.update_job(
                    job_id,
                    {
                        "status": "processing",
                        "progress": pct,
                        "progress_message": msg,
                    },
                )

        job_out_dir = JOB_OUTPUT_DIR / job_id
        try:
            kwargs: Dict[str, Any] = {
                "input_path": input_path,
                "output_dir": job_out_dir,
                "output_prefix": job_id,
                "frame_skip": frame_skip,
                "conf": conf,
                "progress_callback": on_progress,
            }
            if "cancel_event" in inspect.signature(self.processor_fn).parameters:
                kwargs["cancel_event"] = cancel_event
            if "imgsz" in inspect.signature(self.processor_fn).parameters:
                kwargs["imgsz"] = imgsz
            if "automatic_enhancement" in inspect.signature(self.processor_fn).parameters:
                kwargs["automatic_enhancement"] = automatic_enhancement

            result = self.processor_fn(**kwargs)
            if cancel_event.is_set():
                raise JobCancelledError("Cancelled by user.")

            self.repo.save_tracking_anpr_data(
                job_id=job_id,
                objects=result.get("objects") or [],
                plate_readings=result.get("plate_readings") or [],
                plate_detections=result.get("plate_detections") or [],
                plate_crops=result.get("plate_crops") or [],
            )

            self.repo.update_job(
                job_id,
                {
                    "status": "completed",
                    "progress": 100.0,
                    "progress_message": "Analysis complete.",
                    "error": None,
                    "video_info": result["video_info"],
                    "summary": result["summary"],
                    "file_paths": {
                        "input_video": str(input_path),
                        "annotated_video": result["annotated_video_path"],
                        "tracking_json": result["tracking_json_path"],
                    },
                    "completed_at": utc_now_iso(),
                },
            )
            with self._lock:
                self._live_progress[job_id] = (100.0, "Analysis complete.")
        except JobCancelledError:
            self.repo.update_job(
                job_id,
                {
                    "status": "cancelled",
                    "progress_message": "Cancelled by user.",
                    "error": None,
                    "completed_at": utc_now_iso(),
                },
            )
            with self._lock:
                self._live_progress[job_id] = (
                    float((self._live_progress.get(job_id) or (0.0, ""))[0]),
                    "Cancelled by user.",
                )
        except Exception as exc:
            if cancel_event.is_set():
                self.repo.update_job(
                    job_id,
                    {
                        "status": "cancelled",
                        "progress_message": "Cancelled by user.",
                        "error": None,
                        "completed_at": utc_now_iso(),
                    },
                )
            else:
                err_msg = str(exc) or exc.__class__.__name__
                self.repo.update_job(
                    job_id,
                    {
                        "status": "failed",
                        "progress_message": "Analysis failed.",
                        "error": err_msg,
                        "completed_at": utc_now_iso(),
                    },
                )
        finally:
            with self._lock:
                self._running_jobs.discard(job_id)
                if self._active_job_id == job_id:
                    self._active_job_id = None
                self._cancel_events.pop(job_id, None)

    def get_status(self, job_id: str) -> Tuple[Dict[str, Any], Optional[str]]:
        """Return live status and progress percentage for job_id."""
        job, db_err = self.repo.get_job(job_id)
        if job is None:
            raise JobNotFoundError(f"Job '{job_id}' was not found.")

        with self._lock:
            is_running_here = job_id in self._running_jobs
            live = self._live_progress.get(job_id)

        # If DB says queued/processing from an earlier server process that restarted/OOM-killed,
        # fail fast with a clear message instead of hanging forever.
        if job.get("status") in {"queued", "processing"} and not is_running_here:
            msg = (
                "Processing was interrupted by a server restart (if hosting on a 512 MB RAM plan, "
                "try Frame Skip 2–3, 480px Fast CPU, or a shorter video)."
            )
            updated, db_err = self.repo.update_job(
                job_id,
                {
                    "status": "failed",
                    "progress_message": "Interrupted by server restart.",
                    "error": msg,
                    "completed_at": utc_now_iso(),
                },
            )
            job = updated or job

        progress = job.get("progress", 0.0)
        message = job.get("progress_message", "")
        if live is not None and job.get("status") in {"queued", "processing"}:
            progress, message = live
        message_lower = str(message).lower()
        if "re-encoding" in message_lower or "encoding" in message_lower:
            stage = "Video encoding"
        elif "voting" in message_lower or "saving" in message_lower:
            stage = "Plate voting and save"
        elif "tracking objects" in message_lower or "initializing" in message_lower:
            stage = "Detection, tracking, enhancement and OCR"
        else:
            stage = "Queued"

        return (
            {
                "job_id": job_id,
                "filename": job.get("filename"),
                "status": job.get("status"),
                "progress": progress,
                "progress_message": message,
                "stage": stage,
                "error": job.get("error"),
                "updated_at": job.get("updated_at"),
            },
            db_err,
        )

    def get_results(self, job_id: str) -> Tuple[Dict[str, Any], Optional[str]]:
        """Return full job summary and file references for a completed job."""
        job, db_err = self.repo.get_job(job_id)
        if job is None:
            raise JobNotFoundError(f"Job '{job_id}' was not found.")
        return job, db_err

    def delete_job(self, job_id: str) -> Tuple[Dict[str, Any], Optional[str]]:
        """Delete a job from PostgreSQL and remove all associated files on disk."""
        with self._lock:
            job, _ = self.repo.get_job(job_id)
            if job is None:
                raise JobNotFoundError(f"Job '{job_id}' was not found.")
            ev = self._cancel_events.get(job_id)
            if ev is not None:
                ev.set()
            if self._active_job_id == job_id:
                self._active_job_id = None
            self._live_progress.pop(job_id, None)

        freed_bytes = 0
        # Remove uploaded source file(s)
        if UPLOAD_DIR.exists():
            for up_file in UPLOAD_DIR.glob(f"{job_id}_*"):
                try:
                    freed_bytes += up_file.stat().st_size
                except OSError:
                    pass
                up_file.unlink(missing_ok=True)

        # Remove explicit file_paths if outside standard folders
        for path_str in (job.get("file_paths") or {}).values():
            if path_str:
                p = Path(path_str)
                if p.exists() and p.is_file():
                    try:
                        freed_bytes += p.stat().st_size
                    except OSError:
                        pass
                    p.unlink(missing_ok=True)

        # Remove job artifact directory
        job_dir = JOB_OUTPUT_DIR / job_id
        tracking_path = (job.get("file_paths") or {}).get("tracking_json")
        cache_paths: set[Path] = set()
        if tracking_path and Path(tracking_path).is_file():
            try:
                tracking_data = json.loads(Path(tracking_path).read_text(encoding="utf-8"))
                cache_paths.update(
                    Path(value) for value in (tracking_data.get("plate_cache_paths") or [])
                )
                for crop in tracking_data.get("plate_crops") or []:
                    cache_paths.update(
                        Path(value)
                        for value in (crop.get("enhanced_paths") or {}).values()
                    )
            except (OSError, json.JSONDecodeError):
                logger.warning("Could not read cached crop references for deleted job %s.", job_id)

        shared_paths: set[str] = set()
        if cache_paths and JOB_OUTPUT_DIR.exists():
            for other_json in JOB_OUTPUT_DIR.glob("*/*_tracking.json"):
                if other_json.parent.name == job_id:
                    continue
                try:
                    other_data = json.loads(other_json.read_text(encoding="utf-8"))
                    for crop in other_data.get("plate_crops") or []:
                        shared_paths.update(
                            str(Path(value).resolve()).casefold()
                            for value in (crop.get("enhanced_paths") or {}).values()
                        )
                except (OSError, json.JSONDecodeError):
                    logger.warning("Could not inspect cached crop references in %s.", other_json.name)
        cache_root = PLATE_ENHANCEMENT_CACHE_DIR.resolve()
        for cached_path in cache_paths:
            try:
                resolved = cached_path.resolve()
                if os.path.commonpath([str(cache_root), str(resolved)]) != str(cache_root):
                    continue
                if str(resolved).casefold() not in shared_paths and resolved.is_file():
                    resolved.unlink()
            except (OSError, ValueError):
                logger.warning("Could not remove cached crop for deleted job %s.", job_id)

        if job_dir.exists():
            for item in job_dir.rglob("*"):
                if item.is_file():
                    try:
                        freed_bytes += item.stat().st_size
                    except OSError:
                        pass
            shutil.rmtree(job_dir, ignore_errors=True)

        deleted, db_err = self.repo.delete_job(job_id)
        return (
            {
                "deleted": bool(deleted),
                "job_id": job_id,
                "freed_bytes": freed_bytes,
            },
            db_err,
        )

"""FastAPI web application for video upload, background tracking, streaming, and history."""

from __future__ import annotations

import re
import logging
import os
import uuid
from pathlib import Path
from typing import Any, Dict, Generator, Optional

from fastapi import Body, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.analytics.processor import (
    AnalyticsError,
    attach_plate_urls,
    compute_analytics_summary,
    load_tracking_json,
)
from app.config import (
    ALLOWED_VIDEO_EXTENSIONS,
    ANPR_VEHICLE_CLASSES,
    BASE_DIR,
    DEFAULT_CONFIDENCE,
    DEFAULT_IMGSZ,
    MAX_UPLOAD_SIZE_BYTES,
    PLATE_AUTO_ENHANCE_DEFAULT,
    PLATE_ENHANCEMENT_CACHE_DIR,
    UPLOAD_DIR,
)
from app.engine.video_io import VideoValidationError, validate_video_file
from app.services.video_quality import analyze_video_quality
from app.web.analytics_routes import router as analytics_router
from app.web.feature_routes import router as feature_router
from app.web.job_manager import (
    DuplicateProcessingError,
    JobManager,
    JobNotFoundError,
)

STATIC_DIR = BASE_DIR / "app" / "static"
logger = logging.getLogger(__name__)


class StartAnalysisRequest(BaseModel):
    """Optional parameters when starting analysis for an uploaded video."""

    frame_skip: int = Field(default=1, ge=1, le=10)
    conf: float = Field(default=DEFAULT_CONFIDENCE, ge=0.05, le=0.95)
    imgsz: int = Field(default=DEFAULT_IMGSZ, ge=320, le=960)
    automatic_enhancement: bool = PLATE_AUTO_ENHANCE_DEFAULT


class PlateReviewRequest(BaseModel):
    """Human-confirmed or corrected plate text for one tracked vehicle."""

    manual_text: str = Field(..., min_length=1, max_length=16)


def _sanitize_filename(filename: str) -> str:
    """Keep a safe filesystem filename while preserving extension."""
    name = Path(filename or "upload.mp4").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return cleaned or "upload.mp4"


def _iter_file_range(
    path: Path, start: int, end: int, chunk_size: int = 1024 * 512
) -> Generator[bytes, None, None]:
    """Stream a byte range from disk."""
    with open(path, "rb") as f:
        f.seek(start)
        remaining = end - start + 1
        while remaining > 0:
            data = f.read(min(chunk_size, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


def create_app(manager: Optional[JobManager] = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    app = FastAPI(
        title="Multi-Object Detection & Movement Tracking System",
        version="2.0.0",
    )
    app.state.job_manager = manager or JobManager()
    app.include_router(analytics_router)
    app.include_router(feature_router)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    samples_dir = BASE_DIR / "samples"
    if samples_dir.exists():
        app.mount("/samples", StaticFiles(directory=str(samples_dir)), name="samples")

    @app.middleware("http")
    async def no_cache_static_assets(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        return response

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return HTMLResponse(
            index_path.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @app.get("/api/health")
    async def health_check() -> Dict[str, Any]:
        jm: JobManager = app.state.job_manager
        connected, db_error = jm.repo.check_connection()
        return {
            "status": "ok",
            "database": "postgresql",
            "db_connected": connected,
            "db_error": db_error,
        }

    @app.post("/api/upload")
    async def upload_video(file: UploadFile = File(...)) -> Dict[str, Any]:
        jm: JobManager = app.state.job_manager
        original_name = _sanitize_filename(file.filename or "")
        ext = Path(original_name).suffix.lower()
        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_VIDEO_EXTENSIONS))
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}'. Allowed formats: {allowed}.",
            )

        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        job_id = uuid.uuid4().hex[:12]
        dest_path = UPLOAD_DIR / f"{job_id}_{original_name}"

        total_bytes = 0
        upload_ok = False
        try:
            with open(dest_path, "wb") as out_file:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > MAX_UPLOAD_SIZE_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail="File size exceeds the 100 MB upload limit.",
                        )
                    out_file.write(chunk)

            meta = validate_video_file(dest_path)
            try:
                quality_report = analyze_video_quality(dest_path)
            except Exception as exc:
                logger.exception("Video quality sampling failed for upload %s.", original_name)
                quality_report = {
                    "available": False,
                    "error": f"Quality analysis unavailable ({exc.__class__.__name__}).",
                }
            upload_ok = True
        except HTTPException:
            raise
        except VideoValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"Failed to process uploaded video: {exc}"
            ) from exc
        finally:
            await file.close()
            if not upload_ok:
                dest_path.unlink(missing_ok=True)

        doc, db_err = jm.create_uploaded_job(
            meta=meta,
            original_filename=original_name,
            job_id=job_id,
            quality_report=quality_report,
        )
        return {
            "job_id": doc["job_id"],
            "filename": doc["filename"],
            "file_size_bytes": doc["file_size_bytes"],
            "duration_seconds": doc["duration_seconds"],
            "width": doc["width"],
            "height": doc["height"],
            "original_width": doc["original_width"],
            "original_height": doc["original_height"],
            "fps": doc["fps"],
            "frame_count": doc["frame_count"],
            "status": doc["status"],
            "quality_report": quality_report,
            "automatic_enhancement_default": PLATE_AUTO_ENHANCE_DEFAULT,
            "db_connected": db_err is None,
            "db_error": db_err,
        }

    @app.post("/api/start/{job_id}", status_code=202)
    async def start_analysis(
        job_id: str,
        payload: Optional[StartAnalysisRequest] = Body(default=None),
    ) -> Dict[str, Any]:
        jm: JobManager = app.state.job_manager
        req = payload or StartAnalysisRequest()
        try:
            job, db_err = jm.start_job(
                job_id=job_id,
                frame_skip=req.frame_skip,
                conf=req.conf,
                imgsz=req.imgsz,
                automatic_enhancement=req.automatic_enhancement,
            )
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except DuplicateProcessingError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "job_id": job_id,
            "status": job.get("status", "queued"),
            "progress": job.get("progress", 0.0),
            "progress_message": job.get("progress_message", "Queued for processing..."),
            "db_connected": db_err is None,
            "db_error": db_err,
        }

    @app.post("/api/cancel/{job_id}")
    async def cancel_analysis(job_id: str) -> Dict[str, Any]:
        jm: JobManager = app.state.job_manager
        try:
            job, db_err = jm.cancel_job(job_id)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        return {
            "job_id": job_id,
            "status": job.get("status", "cancelled"),
            "progress": job.get("progress", 0.0),
            "progress_message": job.get("progress_message", "Cancelled by user."),
            "db_connected": db_err is None,
            "db_error": db_err,
        }

    @app.get("/api/status/{job_id}")
    async def get_status(job_id: str) -> Dict[str, Any]:
        jm: JobManager = app.state.job_manager
        try:
            status_data, db_err = jm.get_status(job_id)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        status_data["db_connected"] = db_err is None
        status_data["db_error"] = db_err
        return status_data

    @app.get("/api/results/{job_id}")
    async def get_results(job_id: str) -> Dict[str, Any]:
        jm: JobManager = app.state.job_manager
        try:
            job, db_err = jm.get_results(job_id)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        status = job.get("status")
        if status in {"uploaded", "queued", "processing"}:
            raise HTTPException(
                status_code=409,
                detail=f"Results are not ready yet (current status: {status}).",
            )
        if status == "failed":
            raise HTTPException(
                status_code=400,
                detail=job.get("error") or "Video processing failed.",
            )
        if status == "cancelled":
            raise HTTPException(
                status_code=400,
                detail="Video processing was cancelled.",
            )

        annotated_path = (job.get("file_paths") or {}).get("annotated_video")
        if not annotated_path or not Path(annotated_path).exists():
            raise HTTPException(
                status_code=404,
                detail="Processed annotated video file is missing on disk.",
            )

        objects_out: list[Dict[str, Any]] = []
        vehicles_out: list[Dict[str, Any]] = []
        tracking_json_path = (job.get("file_paths") or {}).get("tracking_json")
        if tracking_json_path and Path(tracking_json_path).exists():
            try:
                tdata = load_tracking_json(tracking_json_path)
                computed = compute_analytics_summary(tdata)
                objects_out = computed.get("objects") or []
            except Exception:
                objects_out = []
        if not objects_out:
            objects_out, _ = jm.repo.list_tracked_objects(job_id)

        for obj in objects_out:
            attach_plate_urls(job_id, obj)
            if obj.get("class_name") in ANPR_VEHICLE_CLASSES:
                vehicles_out.append(obj)

        return {
            "job_id": job["job_id"],
            "filename": job.get("filename"),
            "status": status,
            "file_size_bytes": job.get("file_size_bytes"),
            "duration_seconds": job.get("duration_seconds"),
            "video_info": job.get("video_info"),
            "summary": job.get("summary"),
            "objects": objects_out,
            "vehicles": vehicles_out,
            "video_stream_url": f"/api/video/{job_id}",
            "video_download_url": f"/api/video/{job_id}?download=1",
            "created_at": job.get("created_at"),
            "completed_at": job.get("completed_at"),
            "db_connected": db_err is None,
            "db_error": db_err,
        }

    @app.get("/api/results/{job_id}/quality")
    async def get_video_quality(job_id: str) -> Dict[str, Any]:
        jm: JobManager = app.state.job_manager
        try:
            job, db_err = jm.get_results(job_id)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "job_id": job_id,
            "quality_report": job.get("quality_report") or {"available": False},
            "db_connected": db_err is None,
            "db_error": db_err,
        }

    @app.get("/api/results/{job_id}/recovery")
    async def get_recovery_results(job_id: str) -> Dict[str, Any]:
        jm: JobManager = app.state.job_manager
        try:
            job, db_err = jm.get_results(job_id)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        json_path = (job.get("file_paths") or {}).get("tracking_json")
        if not json_path or not Path(json_path).is_file():
            raise HTTPException(status_code=409, detail="Recovery results are not ready.")
        tracking_data = load_tracking_json(json_path)
        repo_crops, crop_db_err = jm.repo.list_plate_crops(job_id)
        crops = tracking_data.get("plate_crops") or repo_crops
        readings = tracking_data.get("plate_readings") or []
        reviews, review_db_err = jm.repo.list_plate_reviews(job_id)
        review_by_track = {int(row["track_id"]): row for row in reviews}
        crops_by_track: Dict[int, list[Dict[str, Any]]] = {}
        for crop in crops:
            track_id = int(crop["track_id"])
            crop["original_url"] = (
                f"/api/results/{job_id}/plate-crops/{crop['crop_id']}/original"
            )
            crop["enhanced_urls"] = {
                name: f"/api/results/{job_id}/plate-crops/{crop['crop_id']}/{name}"
                for name in (crop.get("enhanced_paths") or {})
            }
            crops_by_track.setdefault(track_id, []).append(crop)
        readings_by_track: Dict[int, list[Dict[str, Any]]] = {}
        for reading in readings:
            readings_by_track.setdefault(int(reading["track_id"]), []).append(reading)

        vehicle_results = []
        for obj in tracking_data.get("objects") or []:
            if obj.get("class_name") not in ANPR_VEHICLE_CLASSES:
                continue
            track_id = int(obj["track_id"])
            review = review_by_track.get(track_id) or {}
            ai_text = obj.get("plate_text")
            vehicle_results.append(
                {
                    "track_id": track_id,
                    "vehicle_type": obj.get("class_name"),
                    "ai_text": review.get("ai_text") or ai_text,
                    "final_text": review.get("final_text") or ai_text,
                    "confidence": obj.get("plate_confidence"),
                    "status": review.get("status")
                    or obj.get("plate_status")
                    or ("Needs review" if ai_text else "Unable to recognize"),
                    "candidates": obj.get("plate_candidates") or [],
                    "reviewed_by_user": bool(review.get("reviewed_by_user", False)),
                    "review_history": review.get("review_history") or [],
                    "crops": crops_by_track.get(track_id, []),
                    "readings": readings_by_track.get(track_id, []),
                    "enhancement_enabled": job.get("automatic_enhancement", True),
                }
            )
        return {
            "job_id": job_id,
            "quality_report": job.get("quality_report") or {"available": False},
            "automatic_enhancement": job.get("automatic_enhancement", True),
            "original_video_url": f"/api/source-video/{job_id}",
            "vehicles": vehicle_results,
            "db_error": db_err or crop_db_err or review_db_err,
        }

    @app.get("/api/results/{job_id}/plate-crops/{crop_id}/{variant}")
    async def get_recovery_crop(job_id: str, crop_id: str, variant: str):
        if variant != "original" and not re.fullmatch(r"[a-z0-9+_]{1,80}", variant):
            raise HTTPException(status_code=400, detail="Invalid crop variant.")
        jm: JobManager = app.state.job_manager
        try:
            job, _ = jm.get_results(job_id)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        json_path = (job.get("file_paths") or {}).get("tracking_json")
        if not json_path or not Path(json_path).is_file():
            raise HTTPException(status_code=404, detail="Plate crop not found.")
        tracking_data = load_tracking_json(json_path)
        row = next(
            (item for item in tracking_data.get("plate_crops") or [] if item.get("crop_id") == crop_id),
            None,
        )
        if row is None:
            raise HTTPException(status_code=404, detail="Plate crop not found.")
        if variant == "original":
            crop_path = Path(row["original_path"])
            allowed_roots = [Path(job.get("file_paths", {}).get("tracking_json", "")).parent]
        else:
            crop_path = Path((row.get("enhanced_paths") or {}).get(variant, ""))
            allowed_roots = [PLATE_ENHANCEMENT_CACHE_DIR]
        if not crop_path.is_file():
            raise HTTPException(status_code=404, detail="Requested crop variant is unavailable.")
        resolved = str(crop_path.resolve())
        if not any(
            os.path.commonpath([str(root.resolve()), resolved]) == str(root.resolve())
            for root in allowed_roots
        ):
            raise HTTPException(status_code=404, detail="Requested crop variant is unavailable.")
        return FileResponse(path=str(crop_path), media_type="image/jpeg" if variant == "original" else "image/png")

    @app.post("/api/results/{job_id}/plates/{track_id}/review")
    async def review_vehicle_plate(
        job_id: str, track_id: int, payload: PlateReviewRequest
    ) -> Dict[str, Any]:
        jm: JobManager = app.state.job_manager
        try:
            job, db_err = jm.get_results(job_id)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        json_path = (job.get("file_paths") or {}).get("tracking_json")
        if not json_path or not Path(json_path).is_file():
            raise HTTPException(status_code=409, detail="Plate results are not ready.")
        tracking_data = load_tracking_json(json_path)
        vehicle = next(
            (
                obj
                for obj in tracking_data.get("objects") or []
                if int(obj.get("track_id", -1)) == track_id
                and obj.get("class_name") in ANPR_VEHICLE_CLASSES
            ),
            None,
        )
        if vehicle is None:
            raise HTTPException(status_code=404, detail="Tracked vehicle not found.")
        manual_text = re.sub(r"[^A-Za-z0-9]", "", payload.manual_text).upper()
        if not manual_text:
            raise HTTPException(status_code=422, detail="Enter a plate number to save.")
        review, review_err = jm.repo.save_plate_review(
            job_id,
            track_id,
            vehicle.get("plate_text"),
            manual_text,
        )
        return {
            "review": review,
            "db_connected": db_err is None and review_err is None,
            "db_error": review_err or db_err,
        }

    @app.get("/api/source-video/{job_id}")
    async def stream_source_video(job_id: str):
        jm: JobManager = app.state.job_manager
        try:
            job, _ = jm.get_results(job_id)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        source = (job.get("file_paths") or {}).get("input_video")
        if not source or not Path(source).is_file():
            raise HTTPException(status_code=404, detail="Original video not found.")
        return FileResponse(path=source, media_type="video/mp4")

    @app.get("/api/results/{job_id}/plate-image/{track_id}")
    async def get_plate_crop_image(
        job_id: str,
        track_id: int,
        view: Optional[str] = Query(default=None, description="Optional 'front' or 'rear' view"),
    ):
        """Serve the clearest cropped license plate image for a tracked vehicle (overall or by view)."""
        jm: JobManager = app.state.job_manager
        try:
            job, _ = jm.get_results(job_id)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        norm_view = view.strip().lower() if view else None
        if norm_view is not None and norm_view not in {"front", "rear"}:
            raise HTTPException(status_code=400, detail="view must be 'front' or 'rear'.")

        def _extract_path(obj: Dict[str, Any]) -> Optional[str]:
            if norm_view in {"front", "rear"}:
                sub = obj.get(f"{norm_view}_plate")
                if isinstance(sub, dict):
                    return sub.get("plate_image_path")
                return None
            return obj.get("plate_image_path")

        plate_path_str: Optional[str] = None
        tracking_json_path = (job.get("file_paths") or {}).get("tracking_json")
        if tracking_json_path and Path(tracking_json_path).exists():
            try:
                tdata = load_tracking_json(tracking_json_path)
                for obj in tdata.get("objects") or []:
                    if int(obj.get("track_id", -1)) == int(track_id):
                        plate_path_str = _extract_path(obj)
                        break
            except Exception:
                plate_path_str = None

        if not plate_path_str:
            db_objs, _ = jm.repo.list_tracked_objects(job_id)
            for obj in db_objs:
                if int(obj.get("track_id", -1)) == int(track_id):
                    plate_path_str = _extract_path(obj)
                    break

        if not plate_path_str:
            raise HTTPException(status_code=404, detail="No plate crop image available for this track.")

        plate_path = Path(plate_path_str)
        if not plate_path.exists() or not plate_path.is_file():
            raise HTTPException(status_code=404, detail="Plate crop image not found on disk.")

        return FileResponse(path=str(plate_path), media_type="image/jpeg")

    @app.get("/api/results/{job_id}/plate-detections/{plate_id}/crop")
    async def get_plate_detection_crop(job_id: str, plate_id: int):
        """Serve the latest saved crop for a stable Plate ID."""
        jm: JobManager = app.state.job_manager
        try:
            job, _ = jm.get_results(job_id)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        detection_rows: list[Dict[str, Any]] = []
        tracking_json_path = (job.get("file_paths") or {}).get("tracking_json")
        if tracking_json_path and Path(tracking_json_path).is_file():
            try:
                tracking_data = load_tracking_json(tracking_json_path)
                detection_rows = [
                    detection
                    for detection in tracking_data.get("plate_detections") or []
                    if int(detection.get("plate_id", -1)) == plate_id
                ]
            except AnalyticsError:
                detection_rows = []
        if not detection_rows:
            detection_rows, _ = jm.repo.list_plate_detections(job_id, plate_id=plate_id)

        for detection in reversed(detection_rows):
            crop_path = detection.get("crop_path")
            if crop_path and Path(crop_path).is_file():
                return FileResponse(path=str(crop_path), media_type="image/jpeg")
        raise HTTPException(status_code=404, detail="No saved crop found for this plate ID.")

    @app.get("/api/video/{job_id}")
    async def stream_or_download_video(
        job_id: str, request: Request, download: bool = False
    ):
        jm: JobManager = app.state.job_manager
        try:
            job, _ = jm.get_results(job_id)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        video_path_str = (job.get("file_paths") or {}).get("annotated_video")
        if not video_path_str:
            raise HTTPException(
                status_code=404, detail="Annotated video has not been generated yet."
            )
        video_path = Path(video_path_str)
        if not video_path.exists():
            raise HTTPException(status_code=404, detail="Annotated video file not found on disk.")

        download_name = f"{Path(job.get('filename') or job_id).stem}_annotated.mp4"
        if download:
            return FileResponse(
                path=str(video_path),
                media_type="video/mp4",
                filename=download_name,
            )

        file_size = video_path.stat().st_size
        range_header = request.headers.get("range")
        if range_header:
            match = re.match(r"bytes=(\d+)-(\d*)", range_header.strip())
            if not match:
                return JSONResponse(
                    status_code=416,
                    content={"detail": "Invalid Range header."},
                )
            start = int(match.group(1))
            end = int(match.group(2)) if match.group(2) else file_size - 1
            end = min(end, file_size - 1)
            if start >= file_size or start > end:
                return JSONResponse(
                    status_code=416,
                    content={"detail": "Requested range not satisfiable."},
                    headers={"Content-Range": f"bytes */{file_size}"},
                )

            headers = {
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(end - start + 1),
            }
            return StreamingResponse(
                _iter_file_range(video_path, start, end),
                status_code=206,
                media_type="video/mp4",
                headers=headers,
            )

        return FileResponse(
            path=str(video_path),
            media_type="video/mp4",
            headers={"Accept-Ranges": "bytes"},
        )

    @app.get("/api/history")
    async def get_history(limit: int = 50) -> Dict[str, Any]:
        jm: JobManager = app.state.job_manager
        safe_limit = max(1, min(limit, 200))
        items, db_connected, db_error = jm.repo.list_history(limit=safe_limit)

        formatted = []
        for item in items:
            summary = item.get("summary") or {}
            formatted.append(
                {
                    "job_id": item.get("job_id"),
                    "filename": item.get("filename"),
                    "status": item.get("status"),
                    "progress": item.get("progress", 0.0),
                    "error": item.get("error"),
                    "duration_seconds": item.get("duration_seconds"),
                    "width": item.get("width"),
                    "height": item.get("height"),
                    "total_unique_objects": summary.get("total_unique_objects"),
                    "category_counts": summary.get("category_counts"),
                    "created_at": item.get("created_at"),
                    "completed_at": item.get("completed_at"),
                }
            )

        return {
            "items": formatted,
            "count": len(formatted),
            "db_connected": db_connected,
            "db_error": db_error,
        }

    @app.delete("/api/jobs/{job_id}")
    async def delete_job(job_id: str) -> Dict[str, Any]:
        jm: JobManager = app.state.job_manager
        try:
            result, db_err = jm.delete_job(job_id)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        return {
            **result,
            "db_connected": db_err is None,
            "db_error": db_err,
        }

    return app


app = create_app()

from app.web.auth import setup_auth
setup_auth(app)

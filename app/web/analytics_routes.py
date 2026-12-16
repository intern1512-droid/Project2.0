"""Stage 3 FastAPI routes for post-processing analytics, heatmaps, entry/exit, and PDF."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from app.analytics.pdf_report import generate_pdf_report
from app.analytics.processor import (
    AnalyticsError,
    attach_plate_urls,
    build_csv_report,
    build_json_report,
    compute_analytics_summary,
    compute_line_crossings,
    extract_frame_snapshot,
    generate_heatmap,
    load_tracking_json,
)
from app.config import JOB_OUTPUT_DIR
from app.services.prediction import PredictionError, predict_track_trajectory
from app.services.zones import (
    compute_all_zones_stats,
    render_zone_map_image,
    scale_zone_to_processed,
)
from app.web.job_manager import JobManager, JobNotFoundError

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


class LineCrossingRequest(BaseModel):
    """Two-point counting line in resized video pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float


def _job_dir(job_id: str, tracking_json_path: Path) -> Path:
    """Resolve artifact directory for a completed job."""
    candidate = JOB_OUTPUT_DIR / job_id
    if candidate.exists():
        return candidate
    return tracking_json_path.parent


def _load_job_and_tracking(
    request: Request, job_id: str
) -> Tuple[Dict[str, Any], Dict[str, Any], Path]:
    """Validate job completion and load saved tracking JSON from disk."""
    jm: JobManager = request.app.state.job_manager
    try:
        job, _ = jm.get_results(job_id)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    status = job.get("status")
    if status in {"uploaded", "queued", "processing"}:
        raise HTTPException(
            status_code=409,
            detail=f"Analytics unavailable while job is {status}.",
        )
    if status == "failed":
        raise HTTPException(
            status_code=400,
            detail=job.get("error") or "Video processing failed.",
        )

    json_path_str = (job.get("file_paths") or {}).get("tracking_json")
    if not json_path_str:
        raise HTTPException(status_code=404, detail="Tracking JSON path is missing for this job.")

    json_path = Path(json_path_str)
    try:
        tracking_data = load_tracking_json(json_path)
    except AnalyticsError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return job, tracking_data, _job_dir(job_id, json_path)


def _ensure_snapshot_and_heatmap(
    job: Dict[str, Any], tracking_data: Dict[str, Any], out_dir: Path
) -> Tuple[Path, Path]:
    """Ensure clean background frame snapshot and Gaussian heatmap exist on disk."""
    info = tracking_data.get("video_info") or {}
    width = int(info.get("width") or job.get("width") or 640)
    height = int(info.get("height") or job.get("height") or 360)
    file_paths = job.get("file_paths") or {}

    snapshot_path = out_dir / "snapshot.jpg"
    extract_frame_snapshot(
        output_image_path=snapshot_path,
        width=width,
        height=height,
        input_video_path=file_paths.get("input_video"),
        annotated_video_path=file_paths.get("annotated_video"),
        frame_index=0,
    )

    heatmap_path = out_dir / "heatmap.png"
    if not heatmap_path.exists() or heatmap_path.stat().st_size == 0:
        generate_heatmap(
            tracking_data=tracking_data,
            background_image_path=snapshot_path,
            output_heatmap_path=heatmap_path,
        )

    return snapshot_path, heatmap_path


def _load_saved_crossings(out_dir: Path) -> Optional[Dict[str, Any]]:
    cross_path = out_dir / "line_crossings.json"
    if not cross_path.exists():
        return None
    try:
        return json.loads(cross_path.read_text(encoding="utf-8"))
    except Exception:
        return None


@router.get("/{job_id}")
async def get_analytics(job_id: str, request: Request) -> Dict[str, Any]:
    """Compute and return full Stage 3 analytics from saved tracking JSON."""
    job, tracking_data, out_dir = _load_job_and_tracking(request, job_id)
    analytics = compute_analytics_summary(tracking_data)
    _ensure_snapshot_and_heatmap(job, tracking_data, out_dir)
    saved_crossings = _load_saved_crossings(out_dir)

    for obj in analytics.get("objects") or []:
        attach_plate_urls(job_id, obj)
    for veh in analytics.get("vehicles") or []:
        attach_plate_urls(job_id, veh)
    jm: JobManager = request.app.state.job_manager
    plate_detections, _ = jm.repo.list_plate_detections(job_id)
    plate_detections = [
        detection
        for detection in plate_detections
        if isinstance(detection, dict) and detection.get("plate_id") is not None
    ]
    if not plate_detections:
        plate_detections = tracking_data.get("plate_detections") or []
    for detection in plate_detections:
        detection["crop_url"] = (
            f"/api/results/{job_id}/plate-detections/{int(detection['plate_id'])}/crop"
        )

    return {
        "job_id": job_id,
        "filename": job.get("filename"),
        "video_info": analytics["video_info"],
        "statistics": analytics["statistics"],
        "objects_over_time": analytics["objects_over_time"],
        "objects": analytics["objects"],
        "vehicles": analytics.get("vehicles") or [],
        "plate_detections": plate_detections,
        "line_crossings": saved_crossings,
        "snapshot_url": f"/api/analytics/{job_id}/snapshot",
        "heatmap_url": f"/api/analytics/{job_id}/heatmap",
        "heatmap_download_url": f"/api/analytics/{job_id}/heatmap?download=1",
        "pdf_url": f"/api/analytics/{job_id}/report.pdf",
        "csv_url": f"/api/analytics/{job_id}/report.csv",
        "json_url": f"/api/analytics/{job_id}/report.json",
        "video_stream_url": f"/api/video/{job_id}",
        "video_download_url": f"/api/video/{job_id}?download=1",
    }


@router.get("/{job_id}/snapshot")
async def get_snapshot(job_id: str, request: Request):
    """Return a clean resized frame snapshot for track inspection and line drawing."""
    job, tracking_data, out_dir = _load_job_and_tracking(request, job_id)
    snapshot_path, _ = _ensure_snapshot_and_heatmap(job, tracking_data, out_dir)
    return FileResponse(path=str(snapshot_path), media_type="image/jpeg")


@router.get("/{job_id}/heatmap")
async def get_heatmap(
    job_id: str, request: Request, download: bool = False
):
    """Return the Gaussian-blurred movement heatmap overlay image."""
    job, tracking_data, out_dir = _load_job_and_tracking(request, job_id)
    _, heatmap_path = _ensure_snapshot_and_heatmap(job, tracking_data, out_dir)
    if download:
        stem = Path(job.get("filename") or job_id).stem
        return FileResponse(
            path=str(heatmap_path),
            media_type="image/png",
            filename=f"{stem}_heatmap.png",
        )
    return FileResponse(path=str(heatmap_path), media_type="image/png")


@router.post("/{job_id}/entry-exit")
async def calculate_entry_exit(
    job_id: str, payload: LineCrossingRequest, request: Request
) -> Dict[str, Any]:
    """Compute debounced IN/OUT crossings for a user-drawn line from saved JSON."""
    _, tracking_data, out_dir = _load_job_and_tracking(request, job_id)
    try:
        result = compute_line_crossings(
            tracking_data=tracking_data,
            x1=payload.x1,
            y1=payload.y1,
            x2=payload.x2,
            y2=payload.y2,
        )
    except AnalyticsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    cross_path = out_dir / "line_crossings.json"
    cross_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


@router.delete("/{job_id}/entry-exit")
async def clear_entry_exit(job_id: str, request: Request) -> Dict[str, Any]:
    """Clear the saved entry/exit line for a job."""
    _, _, out_dir = _load_job_and_tracking(request, job_id)
    cross_path = out_dir / "line_crossings.json"
    cross_path.unlink(missing_ok=True)
    return {"cleared": True}


@router.get("/{job_id}/report.pdf")
async def download_pdf_report(
    job_id: str,
    request: Request,
    predict_track_id: Optional[int] = Query(default=None),
    horizon: float = Query(default=2.0, ge=0.5, le=5.0),
):
    """Generate and return the PDF analytics report for a completed job."""
    job, tracking_data, out_dir = _load_job_and_tracking(request, job_id)
    analytics = compute_analytics_summary(tracking_data)
    snapshot_path, heatmap_path = _ensure_snapshot_and_heatmap(job, tracking_data, out_dir)
    saved_crossings = _load_saved_crossings(out_dir)

    jm: JobManager = request.app.state.job_manager
    zones, _ = jm.repo.list_zones(job_id)
    zone_stats = None
    zone_map_path = None
    if zones:
        zone_stats = compute_all_zones_stats(zones=zones, tracking_data=tracking_data)
        zone_map_path = out_dir / "zone_map.png"
        render_zone_map_image(
            zones=zones,
            video_info=tracking_data.get("video_info") or {},
            snapshot_path=snapshot_path,
            output_path=zone_map_path,
            zone_stats=zone_stats,
        )

    prediction_example = None
    objects = analytics.get("objects") or []
    target_tid = predict_track_id
    if target_tid is None and objects:
        # Pick longest-tracked object as a representative prediction example
        longest = max(objects, key=lambda o: int(o.get("frame_count", 0)))
        target_tid = int(longest["track_id"])

    if target_tid is not None:
        try:
            scaled_zones = [
                scale_zone_to_processed(z, tracking_data.get("video_info") or {})
                for z in zones
            ]
            prediction_example = predict_track_trajectory(
                tracking_data=tracking_data,
                track_id=target_tid,
                current_time=None,
                horizon_sec=horizon,
                zones_scaled=scaled_zones,
            )
        except PredictionError:
            prediction_example = None

    pdf_path = out_dir / "report.pdf"
    generate_pdf_report(
        output_pdf_path=pdf_path,
        analytics=analytics,
        heatmap_path=heatmap_path,
        line_crossings=saved_crossings,
        zone_stats=zone_stats,
        zone_map_path=zone_map_path,
        prediction_example=prediction_example,
    )

    stem = Path(job.get("filename") or job_id).stem
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=f"{stem}_analytics_report.pdf",
    )


@router.get("/{job_id}/report.csv")
async def download_csv_report(job_id: str, request: Request):
    """Download tracked objects and ANPR plate columns as a CSV report."""
    job, tracking_data, _ = _load_job_and_tracking(request, job_id)
    analytics = compute_analytics_summary(tracking_data)
    csv_text = build_csv_report(analytics)
    stem = Path(job.get("filename") or job_id).stem
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{stem}_tracking_report.csv"'},
    )


@router.get("/{job_id}/report.json")
async def download_json_report(job_id: str, request: Request):
    """Download full structured JSON report including ANPR plates and individual readings."""
    job, tracking_data, _ = _load_job_and_tracking(request, job_id)
    analytics = compute_analytics_summary(tracking_data)
    jm: JobManager = request.app.state.job_manager
    readings, _ = jm.repo.list_plate_readings(job_id)
    if not readings:
        readings = tracking_data.get("plate_readings") or []
    payload = build_json_report(
        job_id=job_id,
        analytics=analytics,
        tracking_data=tracking_data,
        plate_readings=readings,
    )
    stem = Path(job.get("filename") or job_id).stem
    return Response(
        content=json.dumps(payload, indent=2, default=str),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{stem}_tracking_report.json"'},
    )


@router.get("/{job_id}/plates")
async def get_vehicle_plates(job_id: str, request: Request) -> Dict[str, Any]:
    """Return vehicles, legacy OCR readings, and detector-only plate observations."""
    _, tracking_data, _ = _load_job_and_tracking(request, job_id)
    analytics = compute_analytics_summary(tracking_data)
    vehicles = analytics.get("vehicles") or []
    for veh in vehicles:
        attach_plate_urls(job_id, veh)
    jm: JobManager = request.app.state.job_manager
    readings, db_err = jm.repo.list_plate_readings(job_id)
    if not readings:
        readings = tracking_data.get("plate_readings") or []
    detections, detection_db_err = jm.repo.list_plate_detections(job_id)
    detections = [
        detection
        for detection in detections
        if isinstance(detection, dict) and detection.get("plate_id") is not None
    ]
    if not detections:
        detections = tracking_data.get("plate_detections") or []
    for detection in detections:
        detection["crop_url"] = (
            f"/api/results/{job_id}/plate-detections/{int(detection['plate_id'])}/crop"
        )
    return {
        "job_id": job_id,
        "vehicles": vehicles,
        "plate_readings": readings,
        "plate_detections": detections,
        "db_connected": db_err is None and detection_db_err is None,
        "db_error": db_err or detection_db_err,
    }

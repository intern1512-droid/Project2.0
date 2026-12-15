"""API routes for Object Trajectory Prediction, Synced Frames, and Interactive Zone Editor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Body, HTTPException, Query, Request
from pydantic import BaseModel, Field

from app.services.prediction import PredictionError, predict_track_trajectory
from app.services.zones import (
    ZoneValidationError,
    compute_all_zones_stats,
    render_zone_map_image,
    scale_zone_to_processed,
    validate_zone_payload,
)
from app.web.analytics_routes import _ensure_snapshot_and_heatmap, _load_job_and_tracking
from app.web.job_manager import JobManager

router = APIRouter(prefix="/api/analysis", tags=["analysis-features"])


class ZonePayload(BaseModel):
    """Zone creation / update schema (coordinates in original video resolution)."""

    zone_id: Optional[str] = None
    name: str = Field(..., min_length=1, max_length=60)
    type: str = Field(..., description="'area' or 'line'")
    shape: Optional[str] = Field(default=None, description="'polygon', 'rectangle', or 'line'")
    color: str = Field(default="#22c55e")
    points: List[List[float]]
    class_filter: List[str] = Field(default_factory=list)


class ZonesImportRequest(BaseModel):
    """Bulk zone import payload."""

    zones: List[ZonePayload]


class ZonesComputeRequest(BaseModel):
    """Optional inline zones payload for computation; defaults to saved zones."""

    zones: Optional[List[ZonePayload]] = None


def _save_zone_stats_cache(out_dir: Path, stats: Dict[str, Any]) -> None:
    stats_path = out_dir / "zone_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")


@router.get("/{job_id}/frames")
async def get_frames_for_sync(job_id: str, request: Request) -> Dict[str, Any]:
    """Return per-frame detections and metadata from saved JSON for video overlay sync."""
    _, tracking_data, _ = _load_job_and_tracking(request, job_id)
    return {
        "job_id": job_id,
        "video_info": tracking_data.get("video_info") or {},
        "objects": tracking_data.get("objects") or [],
        "frames": tracking_data.get("frames") or [],
    }


@router.get("/{job_id}/prediction")
async def get_track_prediction(
    job_id: str,
    request: Request,
    track_id: int = Query(..., description="Tracked object ID"),
    time: Optional[float] = Query(default=None, ge=0.0, description="Current video timestamp (s)"),
    horizon: float = Query(default=2.0, ge=0.5, le=5.0, description="Prediction horizon in seconds"),
) -> Dict[str, Any]:
    """Predict future trajectory for a selected track ID up to current time + horizon."""
    _, tracking_data, _ = _load_job_and_tracking(request, job_id)
    jm: JobManager = request.app.state.job_manager
    saved_zones, _ = jm.repo.list_zones(job_id)
    video_info = tracking_data.get("video_info") or {}
    scaled_zones = [scale_zone_to_processed(z, video_info) for z in saved_zones]

    try:
        return predict_track_trajectory(
            tracking_data=tracking_data,
            track_id=track_id,
            current_time=time,
            horizon_sec=horizon,
            zones_scaled=scaled_zones,
        )
    except PredictionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{job_id}/zones")
async def list_zones(job_id: str, request: Request) -> Dict[str, Any]:
    """List saved zones for a completed analysis job."""
    _, tracking_data, _ = _load_job_and_tracking(request, job_id)
    jm: JobManager = request.app.state.job_manager
    zones, db_err = jm.repo.list_zones(job_id)
    info = tracking_data.get("video_info") or {}
    return {
        "job_id": job_id,
        "zones": zones,
        "original_width": int(info.get("original_width") or info.get("width") or 640),
        "original_height": int(info.get("original_height") or info.get("height") or 360),
        "processed_width": int(info.get("width") or 640),
        "processed_height": int(info.get("height") or 360),
        "db_connected": db_err is None,
        "db_error": db_err,
    }


@router.post("/{job_id}/zones", status_code=201)
async def create_zone(
    job_id: str, payload: ZonePayload, request: Request
) -> Dict[str, Any]:
    """Create and persist a new zone (polygon, rectangle, or line)."""
    _, tracking_data, _ = _load_job_and_tracking(request, job_id)
    info = tracking_data.get("video_info") or {}
    orig_w = int(info.get("original_width") or info.get("width") or 640)
    orig_h = int(info.get("original_height") or info.get("height") or 360)

    try:
        zone = validate_zone_payload(
            payload.model_dump(),
            original_width=orig_w,
            original_height=orig_h,
        )
    except ZoneValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    jm: JobManager = request.app.state.job_manager
    saved, db_err = jm.repo.upsert_zone(job_id, zone)
    return {"zone": saved, "db_connected": db_err is None, "db_error": db_err}


@router.put("/{job_id}/zones/{zone_id}")
async def update_zone(
    job_id: str, zone_id: str, payload: ZonePayload, request: Request
) -> Dict[str, Any]:
    """Update an existing zone's geometry, name, color, or class filter."""
    _, tracking_data, _ = _load_job_and_tracking(request, job_id)
    jm: JobManager = request.app.state.job_manager
    existing, _ = jm.repo.list_zones(job_id)
    if not any(z.get("zone_id") == zone_id for z in existing):
        raise HTTPException(status_code=404, detail=f"Zone '{zone_id}' not found.")

    info = tracking_data.get("video_info") or {}
    orig_w = int(info.get("original_width") or info.get("width") or 640)
    orig_h = int(info.get("original_height") or info.get("height") or 360)

    try:
        zone = validate_zone_payload(
            payload.model_dump(),
            original_width=orig_w,
            original_height=orig_h,
            existing_zone_id=zone_id,
        )
    except ZoneValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    saved, db_err = jm.repo.upsert_zone(job_id, zone)
    return {"zone": saved, "db_connected": db_err is None, "db_error": db_err}


@router.delete("/{job_id}/zones/{zone_id}")
async def delete_zone(job_id: str, zone_id: str, request: Request) -> Dict[str, Any]:
    """Delete a single zone by zone_id."""
    _, _, out_dir = _load_job_and_tracking(request, job_id)
    jm: JobManager = request.app.state.job_manager
    deleted, db_err = jm.repo.delete_zone(job_id, zone_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Zone '{zone_id}' not found.")
    (out_dir / "zone_stats.json").unlink(missing_ok=True)
    return {"deleted": True, "zone_id": zone_id, "db_connected": db_err is None, "db_error": db_err}


@router.delete("/{job_id}/zones")
async def clear_all_zones(job_id: str, request: Request) -> Dict[str, Any]:
    """Remove all saved zones for job_id."""
    _, _, out_dir = _load_job_and_tracking(request, job_id)
    jm: JobManager = request.app.state.job_manager
    _, db_err = jm.repo.replace_zones(job_id, [])
    (out_dir / "zone_stats.json").unlink(missing_ok=True)
    (out_dir / "zone_map.png").unlink(missing_ok=True)
    return {"cleared": True, "db_connected": db_err is None, "db_error": db_err}


@router.post("/{job_id}/zones/import")
async def import_zones(
    job_id: str, payload: ZonesImportRequest, request: Request
) -> Dict[str, Any]:
    """Validate and replace saved zones from an exported JSON list."""
    _, tracking_data, out_dir = _load_job_and_tracking(request, job_id)
    info = tracking_data.get("video_info") or {}
    orig_w = int(info.get("original_width") or info.get("width") or 640)
    orig_h = int(info.get("original_height") or info.get("height") or 360)

    validated: List[Dict[str, Any]] = []
    try:
        for z in payload.zones:
            validated.append(
                validate_zone_payload(
                    z.model_dump(),
                    original_width=orig_w,
                    original_height=orig_h,
                )
            )
    except ZoneValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    jm: JobManager = request.app.state.job_manager
    saved_list, db_err = jm.repo.replace_zones(job_id, validated)
    (out_dir / "zone_stats.json").unlink(missing_ok=True)
    return {
        "zones": saved_list,
        "count": len(saved_list),
        "db_connected": db_err is None,
        "db_error": db_err,
    }


@router.post("/{job_id}/zones/compute")
async def compute_zones(
    job_id: str,
    request: Request,
    payload: Optional[ZonesComputeRequest] = Body(default=None),
) -> Dict[str, Any]:
    """Compute entry/exit, occupancy, and dwell times across zones from saved JSON."""
    job, tracking_data, out_dir = _load_job_and_tracking(request, job_id)
    jm: JobManager = request.app.state.job_manager
    info = tracking_data.get("video_info") or {}
    orig_w = int(info.get("original_width") or info.get("width") or 640)
    orig_h = int(info.get("original_height") or info.get("height") or 360)

    if payload is not None and payload.zones is not None:
        try:
            zones = [
                validate_zone_payload(
                    z.model_dump(),
                    original_width=orig_w,
                    original_height=orig_h,
                )
                for z in payload.zones
            ]
        except ZoneValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _, db_err = jm.repo.replace_zones(job_id, zones)
    else:
        zones, db_err = jm.repo.list_zones(job_id)

    stats = compute_all_zones_stats(zones=zones, tracking_data=tracking_data)
    _save_zone_stats_cache(out_dir, stats)

    snapshot_path, _ = _ensure_snapshot_and_heatmap(job, tracking_data, out_dir)
    if zones:
        render_zone_map_image(
            zones=zones,
            video_info=info,
            snapshot_path=snapshot_path,
            output_path=out_dir / "zone_map.png",
            zone_stats=stats,
        )

    return {
        "job_id": job_id,
        **stats,
        "db_connected": db_err is None,
        "db_error": db_err,
    }


@router.get("/{job_id}/zones/stats")
async def get_zone_stats(job_id: str, request: Request) -> Dict[str, Any]:
    """Return computed zone stats (computing from saved zones if cache is absent)."""
    job, tracking_data, out_dir = _load_job_and_tracking(request, job_id)
    jm: JobManager = request.app.state.job_manager
    zones, db_err = jm.repo.list_zones(job_id)

    stats_path = out_dir / "zone_stats.json"
    if stats_path.exists():
        try:
            cached = json.loads(stats_path.read_text(encoding="utf-8"))
            if len(cached.get("zones") or []) == len(zones):
                return {
                    "job_id": job_id,
                    **cached,
                    "db_connected": db_err is None,
                    "db_error": db_err,
                }
        except Exception:
            pass

    stats = compute_all_zones_stats(zones=zones, tracking_data=tracking_data)
    _save_zone_stats_cache(out_dir, stats)
    snapshot_path, _ = _ensure_snapshot_and_heatmap(job, tracking_data, out_dir)
    if zones:
        render_zone_map_image(
            zones=zones,
            video_info=tracking_data.get("video_info") or {},
            snapshot_path=snapshot_path,
            output_path=out_dir / "zone_map.png",
            zone_stats=stats,
        )

    return {
        "job_id": job_id,
        **stats,
        "db_connected": db_err is None,
        "db_error": db_err,
    }

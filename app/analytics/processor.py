"""Vectorized NumPy analytics computed solely from saved tracking JSON.

Never re-runs object detection. All distance metrics are strictly in pixels.
"""

from __future__ import annotations

import csv
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.config import ANPR_VEHICLE_CLASSES, TARGET_CLASSES

LINE_DEADBAND_PX = 3.0
CROSSING_DEBOUNCE_FRAMES = 5


class AnalyticsError(Exception):
    """Raised when tracking JSON is missing, malformed, or analytics inputs are invalid."""


def load_tracking_json(json_path: Path | str) -> Dict[str, Any]:
    """Load and validate a saved Stage 1 tracking JSON file from disk."""
    path = Path(json_path)
    if not path.exists() or not path.is_file():
        raise AnalyticsError(f"Tracking JSON file not found: {path}")

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        raise AnalyticsError(f"Failed to parse tracking JSON '{path.name}': {exc}") from exc

    if not isinstance(data, dict) or "video_info" not in data or "summary" not in data:
        raise AnalyticsError("Tracking JSON is missing required 'video_info' or 'summary' fields.")

    data.setdefault("objects", [])
    data.setdefault("frames", [])
    data.setdefault("plate_readings", [])
    data.setdefault("plate_detections", [])
    return data


def compute_analytics_summary(tracking_data: Dict[str, Any]) -> Dict[str, Any]:
    """Compute Stage 3 dashboard statistics and time series from saved tracking JSON."""
    video_info = tracking_data.get("video_info", {})
    summary = tracking_data.get("summary", {})
    objects: List[Dict[str, Any]] = tracking_data.get("objects", [])
    frames: List[Dict[str, Any]] = tracking_data.get("frames", [])

    class_counts: Dict[str, int] = {
        cname: int((summary.get("class_counts") or {}).get(cname, 0))
        for cname in TARGET_CLASSES.values()
    }
    category_counts = summary.get("category_counts") or {
        "humans": class_counts.get("person", 0),
        "vehicles": sum(
            class_counts.get(k, 0) for k in ("bicycle", "car", "motorcycle", "bus", "truck")
        ),
        "animals": sum(
            class_counts.get(k, 0) for k in ("bird", "cat", "dog", "horse", "sheep", "cow")
        ),
    }

    # Direction breakdown across unique tracked objects
    dir_counter: Counter = Counter()
    all_ids: List[int] = []
    for obj in objects:
        all_ids.append(int(obj["track_id"]))
        dir_counter[obj.get("dominant_direction", "Stationary")] += 1

    direction_order = ["N", "NE", "E", "SE", "S", "SW", "W", "NW", "Stationary"]
    direction_counts = {d: int(dir_counter.get(d, 0)) for d in direction_order}
    for d, cnt in dir_counter.items():
        if d not in direction_counts:
            direction_counts[d] = int(cnt)

    # Vectorized NumPy time series of active objects per processed frame
    if frames:
        timestamps = np.array(
            [float(fr.get("timestamp_sec", 0.0)) for fr in frames], dtype=np.float64
        )
        frame_indices = np.array(
            [int(fr.get("frame_index", i)) for i, fr in enumerate(frames)], dtype=np.int64
        )
        counts = np.array(
            [len(fr.get("objects") or []) for fr in frames], dtype=np.int64
        )

        # Downsample evenly if video is very long so Chart.js remains fast
        max_points = 250
        if len(frames) > max_points:
            idx = np.linspace(0, len(frames) - 1, num=max_points, dtype=np.int64)
            timestamps = timestamps[idx]
            frame_indices = frame_indices[idx]
            counts = counts[idx]

        objects_over_time = {
            "timestamps_sec": [round(float(t), 2) for t in timestamps.tolist()],
            "frame_indices": frame_indices.tolist(),
            "counts": counts.tolist(),
        }
        peak_simultaneous = int(np.max(counts)) if counts.size > 0 else 0
        avg_simultaneous = round(float(np.mean(counts)), 2) if counts.size > 0 else 0.0
    else:
        objects_over_time = {"timestamps_sec": [], "frame_indices": [], "counts": []}
        peak_simultaneous = 0
        avg_simultaneous = 0.0

    # Vectorized displacement summary stats across unique objects
    if objects:
        disps = np.array(
            [float(o.get("displacement_px", 0.0)) for o in objects], dtype=np.float64
        )
        paths = np.array(
            [float(o.get("path_length_px", 0.0)) for o in objects], dtype=np.float64
        )
        avg_disp_px = round(float(np.mean(disps)), 2)
        max_disp_px = round(float(np.max(disps)), 2)
        avg_path_px = round(float(np.mean(paths)), 2)
    else:
        avg_disp_px = 0.0
        max_disp_px = 0.0
        avg_path_px = 0.0

    # Enrich objects with timing + normalized ANPR fields
    fps = float(video_info.get("fps") or 30.0)
    if fps <= 0:
        fps = 30.0
    enriched_objects: List[Dict[str, Any]] = []
    vehicles: List[Dict[str, Any]] = []
    plates_detected_count = 0

    for obj in objects:
        item = dict(obj)
        first_f = int(item.get("first_frame", 0))
        last_f = int(item.get("last_frame", first_f))
        first_seen = item.get("first_seen_sec")
        last_seen = item.get("last_seen_sec")
        if first_seen is None:
            first_seen = round(first_f / fps, 3)
        if last_seen is None:
            last_seen = round(last_f / fps, 3)
        time_on_screen = item.get("time_on_screen_sec")
        if time_on_screen is None:
            time_on_screen = round(max(0.0, float(last_seen) - float(first_seen)), 3)

        item["first_seen_sec"] = round(float(first_seen), 3)
        item["last_seen_sec"] = round(float(last_seen), 3)
        item["time_on_screen_sec"] = round(float(time_on_screen), 3)
        item.setdefault("plate_text", None)
        item.setdefault("plate_confidence", None)
        item.setdefault("plate_image_path", None)
        item.setdefault("plate_uncertain", False)
        item.setdefault("plate_valid_format", False)
        item.setdefault("plate_reading_count", 0)
        item.setdefault("plate_view", None)
        item.setdefault("plate_timestamp_sec", None)
        item.setdefault("plate_clarity_score", None)
        item.setdefault("front_plate", None)
        item.setdefault("rear_plate", None)
        if item.get("plate_text"):
            plates_detected_count += 1
        enriched_objects.append(item)
        if item.get("class_name") in ANPR_VEHICLE_CLASSES:
            vehicles.append(item)

    statistics = {
        "total_unique_objects": int(summary.get("total_unique_objects", len(objects))),
        "humans": int(category_counts.get("humans", 0)),
        "vehicles": int(category_counts.get("vehicles", 0)),
        "animals": int(category_counts.get("animals", 0)),
        "cars": int(class_counts.get("car", 0)),
        "motorcycles": int(class_counts.get("motorcycle", 0)),
        "buses": int(class_counts.get("bus", 0)),
        "trucks": int(class_counts.get("truck", 0)),
        "bicycles": int(class_counts.get("bicycle", 0)),
        "plates_detected": int(summary.get("plates_detected_count", plates_detected_count)),
        "anpr_enabled": bool(summary.get("anpr_enabled", False)),
        "class_counts": class_counts,
        "detected_classes": summary.get("detected_classes") or {},
        "track_ids": sorted(all_ids),
        "track_ids_by_class": summary.get("track_ids_by_class") or {},
        "direction_counts": direction_counts,
        "peak_simultaneous_objects": peak_simultaneous,
        "avg_simultaneous_objects": avg_simultaneous,
        "avg_displacement_px": avg_disp_px,
        "max_displacement_px": max_disp_px,
        "avg_path_length_px": avg_path_px,
        "displacement_unit": "pixels",
        "has_detections": bool(summary.get("has_detections", len(objects) > 0)),
        "message": summary.get("message", ""),
    }

    return {
        "video_info": video_info,
        "statistics": statistics,
        "objects_over_time": objects_over_time,
        "objects": enriched_objects,
        "vehicles": vehicles,
    }


def extract_frame_snapshot(
    output_image_path: Path | str,
    width: int,
    height: int,
    input_video_path: Optional[Path | str] = None,
    annotated_video_path: Optional[Path | str] = None,
    frame_index: int = 0,
) -> Path:
    """Extract and resize a clean video frame snapshot for dashboard overlays."""
    out_path = Path(output_image_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path

    frame = None
    for candidate in (input_video_path, annotated_video_path):
        if not candidate:
            continue
        p = Path(candidate)
        if not p.exists():
            continue
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            cap.release()
            continue
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            target_idx = min(max(0, frame_index), max(0, total - 1)) if total > 0 else 0
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
            ok, read_frame = cap.read()
            if ok and read_frame is not None and read_frame.size > 0:
                frame = read_frame
                break
        finally:
            cap.release()

    if frame is None:
        frame = np.full((max(2, height), max(2, width), 3), 24, dtype=np.uint8)
    elif frame.shape[1] != width or frame.shape[0] != height:
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

    cv2.imwrite(str(out_path), frame)
    return out_path


def compute_line_crossings(
    tracking_data: Dict[str, Any],
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    deadband_px: float = LINE_DEADBAND_PX,
    debounce_frames: int = CROSSING_DEBOUNCE_FRAMES,
) -> Dict[str, Any]:
    """Compute debounced IN/OUT line crossings using a vectorized side-of-line test.

    Given directed line P1(x1, y1) -> P2(x2, y2):
    - Cross product sign = (px - x1)*(y2 - y1) - (py - y1)*(x2 - x1)
    - Transition from negative side (-1) to positive side (+1) is classified as IN.
    - Transition from positive side (+1) to negative side (-1) is classified as OUT.
    - Points within `deadband_px` of the line are ignored, and crossings within
      `debounce_frames` of the previous crossing for the same object are debounced
      so each object counts once per crossing.
    """
    dx_line = float(x2) - float(x1)
    dy_line = float(y2) - float(y1)
    line_len = math.hypot(dx_line, dy_line)
    if line_len < 5.0:
        raise AnalyticsError("Counting line is too short; please pick two distinct points.")

    objects: List[Dict[str, Any]] = tracking_data.get("objects", [])
    frames: List[Dict[str, Any]] = tracking_data.get("frames", [])

    # Build per-track ordered (frame_index, cx, cy) arrays from raw frame data
    # (falls back to object trajectory if frames array is absent).
    track_series: Dict[int, List[Tuple[int, float, float]]] = defaultdict(list)
    track_class: Dict[int, str] = {}

    for obj in objects:
        track_class[int(obj["track_id"])] = str(obj["class_name"])

    if frames:
        for fr in frames:
            fidx = int(fr.get("frame_index", 0))
            for item in fr.get("objects") or []:
                tid = int(item["track_id"])
                cx, cy = item["centroid"]
                track_series[tid].append((fidx, float(cx), float(cy)))
                track_class.setdefault(tid, str(item["class_name"]))
    else:
        for obj in objects:
            tid = int(obj["track_id"])
            start_f = int(obj.get("first_frame", 0))
            for i, pt in enumerate(obj.get("trajectory") or []):
                track_series[tid].append((start_f + i, float(pt[0]), float(pt[1])))

    total_in = 0
    total_out = 0
    by_class: Dict[str, Dict[str, int]] = defaultdict(lambda: {"in": 0, "out": 0})
    events: List[Dict[str, Any]] = []

    for tid in sorted(track_series.keys()):
        series = track_series[tid]
        if len(series) < 2:
            continue

        arr = np.asarray(series, dtype=np.float64)  # shape (N, 3): [frame, x, y]
        frame_nums = arr[:, 0].astype(np.int64)
        xs = arr[:, 1]
        ys = arr[:, 2]

        # Vectorized perpendicular signed distance to the line
        signed_dist = ((xs - x1) * dy_line - (ys - y1) * dx_line) / line_len

        # Map points outside deadband to -1 / +1; points inside deadband are 0
        sides = np.zeros(len(signed_dist), dtype=np.int8)
        sides[signed_dist >= deadband_px] = 1
        sides[signed_dist <= -deadband_px] = -1

        valid_mask = sides != 0
        if int(np.count_nonzero(valid_mask)) < 2:
            continue

        valid_sides = sides[valid_mask]
        valid_frames = frame_nums[valid_mask]

        # Detect sign flips using vectorized slicing
        flips = np.flatnonzero(valid_sides[1:] != valid_sides[:-1])
        if flips.size == 0:
            continue

        cls_name = track_class.get(tid, "object")
        last_crossing_frame = -10**9

        for idx in flips.tolist():
            prev_side = int(valid_sides[idx])
            curr_side = int(valid_sides[idx + 1])
            cross_frame = int(valid_frames[idx + 1])

            if cross_frame - last_crossing_frame < debounce_frames:
                continue

            last_crossing_frame = cross_frame
            direction_io = "IN" if (prev_side == -1 and curr_side == 1) else "OUT"
            if direction_io == "IN":
                total_in += 1
                by_class[cls_name]["in"] += 1
            else:
                total_out += 1
                by_class[cls_name]["out"] += 1

            events.append(
                {
                    "track_id": tid,
                    "class_name": cls_name,
                    "direction": direction_io,
                    "frame_index": cross_frame,
                }
            )

    events.sort(key=lambda e: (e["frame_index"], e["track_id"]))

    return {
        "line": {
            "x1": round(float(x1), 1),
            "y1": round(float(y1), 1),
            "x2": round(float(x2), 1),
            "y2": round(float(y2), 1),
        },
        "total_in": total_in,
        "total_out": total_out,
        "net": total_in - total_out,
        "by_class": {k: dict(v) for k, v in sorted(by_class.items())},
        "events": events,
    }


def generate_heatmap(
    tracking_data: Dict[str, Any],
    background_image_path: Path | str,
    output_heatmap_path: Path | str,
) -> Path:
    """Generate a Gaussian-blurred centroid density colormap overlay on a video frame."""
    video_info = tracking_data.get("video_info", {})
    width = max(2, int(video_info.get("width", 640)))
    height = max(2, int(video_info.get("height", 360)))

    bg_path = Path(background_image_path)
    out_path = Path(output_heatmap_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bg = cv2.imread(str(bg_path)) if bg_path.exists() else None
    if bg is None:
        bg = np.full((height, width, 3), 24, dtype=np.uint8)
    elif bg.shape[1] != width or bg.shape[0] != height:
        bg = cv2.resize(bg, (width, height), interpolation=cv2.INTER_AREA)

    # Collect all centroids from frames (or trajectories) into a NumPy array
    frames = tracking_data.get("frames") or []
    pts: List[List[float]] = []
    if frames:
        for fr in frames:
            for obj in fr.get("objects") or []:
                pts.append(obj["centroid"])
    else:
        for obj in tracking_data.get("objects") or []:
            pts.extend(obj.get("trajectory") or [])

    if not pts:
        # Handle zero-detection videos cleanly without crashing
        annotated = bg.copy()
        cv2.putText(
            annotated,
            "No detections available for heatmap",
            (20, max(40, height // 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (220, 220, 220),
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(out_path), annotated)
        return out_path

    coords = np.asarray(pts, dtype=np.int64)
    xs = np.clip(coords[:, 0], 0, width - 1)
    ys = np.clip(coords[:, 1], 0, height - 1)

    # Vectorized centroid accumulation onto pixel grid
    density = np.zeros((height, width), dtype=np.float32)
    np.add.at(density, (ys, xs), 1.0)

    # Gaussian blur proportional to frame width
    sigma = max(12.0, width * 0.025)
    blurred = cv2.GaussianBlur(density, (0, 0), sigmaX=sigma, sigmaY=sigma)

    max_val = float(np.max(blurred))
    if max_val <= 0.0:
        cv2.imwrite(str(out_path), bg)
        return out_path

    # Log-compression improves visibility when one hotspot dominates
    norm = np.log1p(blurred * (255.0 / max_val))
    norm = (norm / float(np.max(norm))) * 255.0
    norm_u8 = np.clip(norm, 0, 255).astype(np.uint8)

    colored = cv2.applyColorMap(norm_u8, cv2.COLORMAP_JET)

    # Smooth alpha blend weighted by local intensity so cold regions keep frame clarity
    alpha = (norm_u8.astype(np.float32) / 255.0) * 0.68
    alpha = np.where(norm_u8 > 8, alpha, 0.0)[..., np.newaxis]

    blended = bg.astype(np.float32) * (1.0 - alpha) + colored.astype(np.float32) * alpha
    cv2.imwrite(str(out_path), np.clip(blended, 0, 255).astype(np.uint8))
    return out_path


def attach_plate_urls(job_id: str, obj: Dict[str, Any]) -> None:
    """Attach main and view-specific (front/rear) plate image URLs when files exist."""
    tid = obj.get("track_id")
    img_path = obj.get("plate_image_path")
    obj["plate_image_url"] = (
        f"/api/results/{job_id}/plate-image/{tid}"
        if img_path and Path(img_path).exists()
        else None
    )
    for view in ("front", "rear"):
        key = f"{view}_plate"
        sub = obj.get(key)
        if isinstance(sub, dict):
            sub_path = sub.get("plate_image_path")
            sub["plate_image_url"] = (
                f"/api/results/{job_id}/plate-image/{tid}?view={view}"
                if sub_path and Path(sub_path).exists()
                else None
            )


def _plate_status_label(obj: Dict[str, Any]) -> str:
    if not obj.get("plate_text"):
        return "none"
    return "uncertain" if obj.get("plate_uncertain") else "verified"


def build_csv_report(analytics: Dict[str, Any]) -> str:
    """Serialize tracked objects and ANPR plate columns into a CSV report string."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "track_id",
            "class_name",
            "category",
            "plate",
            "plate_confidence",
            "plate_status",
            "plate_view",
            "plate_timestamp_sec",
            "first_frame",
            "last_frame",
            "first_seen_sec",
            "last_seen_sec",
            "time_on_screen_sec",
            "displacement_px",
            "path_length_px",
            "dominant_direction",
            "avg_confidence",
        ]
    )
    for obj in analytics.get("objects") or []:
        writer.writerow(
            [
                obj.get("track_id"),
                obj.get("class_name"),
                obj.get("category"),
                obj.get("plate_text") or "",
                obj.get("plate_confidence") if obj.get("plate_confidence") is not None else "",
                _plate_status_label(obj),
                obj.get("plate_view") or "",
                obj.get("plate_timestamp_sec") if obj.get("plate_timestamp_sec") is not None else "",
                obj.get("first_frame"),
                obj.get("last_frame"),
                obj.get("first_seen_sec"),
                obj.get("last_seen_sec"),
                obj.get("time_on_screen_sec"),
                obj.get("displacement_px"),
                obj.get("path_length_px"),
                obj.get("dominant_direction"),
                obj.get("avg_confidence"),
            ]
        )
    return buf.getvalue()


def build_json_report(
    job_id: str,
    analytics: Dict[str, Any],
    tracking_data: Dict[str, Any],
    plate_readings: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build structured JSON export payload including ANPR plate fields and readings."""
    objects_out: List[Dict[str, Any]] = []
    for obj in analytics.get("objects") or []:
        item = dict(obj)
        item["plate"] = item.get("plate_text")
        item["plate_status"] = _plate_status_label(item)
        objects_out.append(item)

    vehicles_out = [o for o in objects_out if o.get("class_name") in ANPR_VEHICLE_CLASSES]
    readings = plate_readings if plate_readings is not None else (tracking_data.get("plate_readings") or [])
    return {
        "job_id": job_id,
        "video_info": analytics.get("video_info") or {},
        "statistics": analytics.get("statistics") or {},
        "objects": objects_out,
        "vehicles": vehicles_out,
        "plate_readings": readings,
    }

"""Interactive Zone Editor validation and vectorized NumPy zone analytics.

Supports polygon, rectangle (type='area'), and counting line (type='line') zones.
Coordinates are stored in original video resolution and scaled cleanly when
evaluating tracking JSON centroids.
"""

from __future__ import annotations

import math
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.analytics.processor import compute_line_crossings
from app.config import TARGET_CLASSES

BORDER_HYSTERESIS_PX = 2.5
ZONE_DEBOUNCE_FRAMES = 4
VALID_CLASS_NAMES = set(TARGET_CLASSES.values())


class ZoneValidationError(Exception):
    """Raised when a zone definition fails geometry or attribute validation."""


def validate_zone_payload(
    payload: Dict[str, Any],
    original_width: Optional[int] = None,
    original_height: Optional[int] = None,
    existing_zone_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate and normalize a zone definition in original video coordinates."""
    name = str(payload.get("name") or "").strip()
    if not name:
        raise ZoneValidationError("Zone name is required.")

    ztype = str(payload.get("type") or "").strip().lower()
    if ztype not in {"area", "line"}:
        raise ZoneValidationError("Zone type must be 'area' or 'line'.")

    shape = str(payload.get("shape") or ("line" if ztype == "line" else "polygon")).strip().lower()
    if ztype == "line":
        shape = "line"
    elif shape not in {"polygon", "rectangle"}:
        shape = "polygon"

    color = str(payload.get("color") or "#22c55e").strip()
    if not color.startswith("#") or len(color) not in {4, 7}:
        color = "#22c55e"

    raw_points = payload.get("points")
    if not isinstance(raw_points, list):
        raise ZoneValidationError("Zone points must be a list of [x, y] coordinates.")

    points: List[List[float]] = []
    for pt in raw_points:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise ZoneValidationError("Each zone point must be a [x, y] pair.")
        x, y = float(pt[0]), float(pt[1])
        if original_width and original_width > 0:
            x = max(0.0, min(float(original_width), x))
        if original_height and original_height > 0:
            y = max(0.0, min(float(original_height), y))
        points.append([round(x, 2), round(y, 2)])

    if ztype == "area" and len(points) < 3:
        raise ZoneValidationError("Area zones (polygon/rectangle) require at least 3 points.")
    if ztype == "line":
        if len(points) != 2:
            raise ZoneValidationError("Line zones require exactly 2 points.")
        if math.hypot(points[1][0] - points[0][0], points[1][1] - points[0][1]) < 5.0:
            raise ZoneValidationError("Line zone endpoints must be at least 5 pixels apart.")

    raw_filter = payload.get("class_filter") or []
    if not isinstance(raw_filter, list):
        raise ZoneValidationError("class_filter must be a list of class names.")
    class_filter: List[str] = []
    for c in raw_filter:
        cname = str(c).strip().lower()
        if cname and cname in VALID_CLASS_NAMES and cname not in class_filter:
            class_filter.append(cname)

    zone_id = str(existing_zone_id or payload.get("zone_id") or uuid.uuid4().hex[:10])
    return {
        "zone_id": zone_id,
        "name": name[:60],
        "type": ztype,
        "shape": shape,
        "color": color,
        "points": points,
        "class_filter": class_filter,
    }


def scale_zone_to_processed(
    zone: Dict[str, Any], video_info: Dict[str, Any]
) -> Dict[str, Any]:
    """Scale zone coordinates from original video resolution to processed frame resolution."""
    proc_w = float(video_info.get("width") or 1.0)
    proc_h = float(video_info.get("height") or 1.0)
    orig_w = float(video_info.get("original_width") or proc_w)
    orig_h = float(video_info.get("original_height") or proc_h)

    sx = proc_w / orig_w if orig_w > 0 else 1.0
    sy = proc_h / orig_h if orig_h > 0 else 1.0

    scaled = dict(zone)
    scaled["points"] = [
        [float(pt[0]) * sx, float(pt[1]) * sy] for pt in (zone.get("points") or [])
    ]
    return scaled


def _vectorized_point_in_polygon(
    xs: np.ndarray, ys: np.ndarray, poly: np.ndarray
) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon over N points (xs, ys) and M vertices."""
    inside = np.zeros(xs.shape[0], dtype=bool)
    num_v = poly.shape[0]
    if num_v < 3 or xs.size == 0:
        return inside

    x1 = poly[:, 0]
    y1 = poly[:, 1]
    x2 = np.roll(x1, -1)
    y2 = np.roll(y1, -1)

    for i in range(num_v):
        yi, yj = y1[i], y2[i]
        xi, xj = x1[i], x2[i]
        cond_y = (yi > ys) != (yj > ys)
        denom = (yj - yi) if abs(yj - yi) > 1e-12 else 1e-12
        x_intersect = (xj - xi) * (ys - yi) / denom + xi
        inside ^= cond_y & (xs < x_intersect)
    return inside


def _vectorized_min_edge_distance(
    xs: np.ndarray, ys: np.ndarray, poly: np.ndarray
) -> np.ndarray:
    """Vectorized minimum Euclidean distance from N points to polygon boundary segments."""
    if xs.size == 0 or poly.shape[0] < 2:
        return np.zeros(xs.shape[0], dtype=np.float64)

    min_d2 = np.full(xs.shape[0], np.inf, dtype=np.float64)
    x1 = poly[:, 0]
    y1 = poly[:, 1]
    x2 = np.roll(x1, -1)
    y2 = np.roll(y1, -1)

    for i in range(poly.shape[0]):
        vx = x2[i] - x1[i]
        vy = y2[i] - y1[i]
        seg_len2 = vx * vx + vy * vy
        if seg_len2 <= 1e-12:
            d2 = (xs - x1[i]) ** 2 + (ys - y1[i]) ** 2
        else:
            t = ((xs - x1[i]) * vx + (ys - y1[i]) * vy) / seg_len2
            t = np.clip(t, 0.0, 1.0)
            proj_x = x1[i] + t * vx
            proj_y = y1[i] + t * vy
            d2 = (xs - proj_x) ** 2 + (ys - proj_y) ** 2
        min_d2 = np.minimum(min_d2, d2)

    return np.sqrt(min_d2)


def _compute_area_zone_stats(
    zone_scaled: Dict[str, Any],
    tracking_data: Dict[str, Any],
    border_margin_px: float = BORDER_HYSTERESIS_PX,
    debounce_frames: int = ZONE_DEBOUNCE_FRAMES,
) -> Dict[str, Any]:
    """Compute entry/exit counts, occupancy over time, and dwell times for an area zone."""
    video_info = tracking_data.get("video_info") or {}
    fps = float(video_info.get("fps") or 30.0)
    if fps <= 0:
        fps = 30.0

    frames = tracking_data.get("frames") or []
    objects = tracking_data.get("objects") or []
    poly = np.asarray(zone_scaled["points"], dtype=np.float64)
    cls_filter = set(zone_scaled.get("class_filter") or [])

    # Map track_id -> canonical class from object summary
    track_class: Dict[int, str] = {
        int(o["track_id"]): str(o.get("class_name", "object")) for o in objects
    }

    # Build ordered frame-by-frame observations filtered by zone's class_filter
    all_frame_indices: List[int] = []
    all_timestamps: List[float] = []
    track_obs: Dict[int, List[Tuple[int, float, float, float]]] = defaultdict(list)

    if frames:
        for fr in frames:
            fidx = int(fr.get("frame_index", 0))
            t_sec = float(fr.get("timestamp_sec", fidx / fps))
            all_frame_indices.append(fidx)
            all_timestamps.append(t_sec)
            for item in fr.get("objects") or []:
                tid = int(item["track_id"])
                cname = track_class.get(tid, str(item.get("class_name", "object")))
                if cls_filter and cname not in cls_filter:
                    continue
                cx, cy = item["centroid"]
                track_obs[tid].append((fidx, t_sec, float(cx), float(cy)))
    else:
        max_f = 0
        for o in objects:
            tid = int(o["track_id"])
            cname = str(o.get("class_name", "object"))
            if cls_filter and cname not in cls_filter:
                continue
            start_f = int(o.get("first_frame", 0))
            for i, pt in enumerate(o.get("trajectory") or []):
                fidx = start_f + i
                max_f = max(max_f, fidx)
                track_obs[tid].append((fidx, fidx / fps, float(pt[0]), float(pt[1])))
        all_frame_indices = list(range(max_f + 1))
        all_timestamps = [f / fps for f in all_frame_indices]

    frame_to_pos = {fidx: idx for idx, fidx in enumerate(all_frame_indices)}
    occupancy_arr = np.zeros(len(all_frame_indices), dtype=np.int64)

    entry_count = 0
    exit_count = 0
    visited_ids: List[int] = []
    dwell_records: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []
    by_class: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"entries": 0, "exits": 0, "unique_visited": 0, "_dwells": []}
    )

    for tid in sorted(track_obs.keys()):
        series = track_obs[tid]
        arr = np.asarray(series, dtype=np.float64)
        f_arr = arr[:, 0].astype(np.int64)
        t_arr = arr[:, 1]
        xs = arr[:, 2]
        ys = arr[:, 3]

        inside_mask = _vectorized_point_in_polygon(xs, ys, poly)
        edge_dist = _vectorized_min_edge_distance(xs, ys, poly)

        # Accumulate confirmed occupancy per frame
        for i in range(len(series)):
            if inside_mask[i]:
                pos = frame_to_pos.get(int(f_arr[i]))
                if pos is not None:
                    occupancy_arr[pos] += 1

        # Debounced state machine for entered/exited + dwell time
        cname = track_class.get(tid, "object")
        is_inside = False
        enter_frame: Optional[int] = None
        enter_time: Optional[float] = None
        last_inside_time: Optional[float] = None
        last_transition_frame = -10**9
        consecutive_in = 0
        consecutive_out = 0
        visited_this_zone = False

        for i in range(len(series)):
            fidx = int(f_arr[i])
            t_sec = float(t_arr[i])
            ins = bool(inside_mask[i])
            dist = float(edge_dist[i])

            if ins:
                consecutive_in += 1
                consecutive_out = 0
                last_inside_time = t_sec
                if not is_inside and (fidx - last_transition_frame >= debounce_frames):
                    if dist >= border_margin_px or consecutive_in >= 2:
                        is_inside = True
                        enter_frame = fidx
                        enter_time = t_sec
                        last_transition_frame = fidx
                        entry_count += 1
                        by_class[cname]["entries"] += 1
                        if not visited_this_zone:
                            visited_this_zone = True
                            visited_ids.append(tid)
                            by_class[cname]["unique_visited"] += 1
                        events.append(
                            {
                                "zone_id": zone_scaled["zone_id"],
                                "zone_name": zone_scaled["name"],
                                "zone_color": zone_scaled["color"],
                                "track_id": tid,
                                "class_name": cname,
                                "event": "entered",
                                "frame_index": fidx,
                                "timestamp_sec": round(t_sec, 3),
                            }
                        )
            else:
                consecutive_out += 1
                consecutive_in = 0
                if is_inside and (fidx - last_transition_frame >= debounce_frames):
                    if dist >= border_margin_px or consecutive_out >= 2:
                        is_inside = False
                        last_transition_frame = fidx
                        exit_count += 1
                        by_class[cname]["exits"] += 1
                        dwell_sec = max(1.0 / fps, t_sec - float(enter_time or t_sec))
                        dwell_records.append(
                            {
                                "track_id": tid,
                                "class_name": cname,
                                "enter_frame": enter_frame,
                                "exit_frame": fidx,
                                "enter_time_sec": round(float(enter_time or t_sec), 3),
                                "exit_time_sec": round(t_sec, 3),
                                "dwell_time_sec": round(dwell_sec, 2),
                                "still_inside": False,
                            }
                        )
                        by_class[cname]["_dwells"].append(dwell_sec)
                        events.append(
                            {
                                "zone_id": zone_scaled["zone_id"],
                                "zone_name": zone_scaled["name"],
                                "zone_color": zone_scaled["color"],
                                "track_id": tid,
                                "class_name": cname,
                                "event": "exited",
                                "frame_index": fidx,
                                "timestamp_sec": round(t_sec, 3),
                            }
                        )

        # If object remained inside through the end of its track, still record dwell time
        if is_inside and enter_time is not None:
            end_t = float(last_inside_time or enter_time)
            dwell_sec = max(1.0 / fps, end_t - enter_time)
            dwell_records.append(
                {
                    "track_id": tid,
                    "class_name": cname,
                    "enter_frame": enter_frame,
                    "exit_frame": None,
                    "enter_time_sec": round(enter_time, 3),
                    "exit_time_sec": None,
                    "dwell_time_sec": round(dwell_sec, 2),
                    "still_inside": True,
                }
            )
            by_class[cname]["_dwells"].append(dwell_sec)

    # Downsample occupancy-over-time evenly for Chart.js on long videos
    ts_arr = np.asarray(all_timestamps, dtype=np.float64)
    f_idx_arr = np.asarray(all_frame_indices, dtype=np.int64)
    if len(all_frame_indices) > 250:
        sample_idx = np.linspace(0, len(all_frame_indices) - 1, num=250, dtype=np.int64)
        ts_plot = ts_arr[sample_idx]
        f_plot = f_idx_arr[sample_idx]
        occ_plot = occupancy_arr[sample_idx]
    else:
        ts_plot = ts_arr
        f_plot = f_idx_arr
        occ_plot = occupancy_arr

    all_dwells = [d["dwell_time_sec"] for d in dwell_records]
    avg_dwell = round(float(np.mean(all_dwells)), 2) if all_dwells else 0.0
    max_dwell = round(float(np.max(all_dwells)), 2) if all_dwells else 0.0

    clean_by_class: Dict[str, Dict[str, Any]] = {}
    for cname, info in sorted(by_class.items()):
        dw = info["_dwells"]
        clean_by_class[cname] = {
            "entries": info["entries"],
            "exits": info["exits"],
            "unique_visited": info["unique_visited"],
            "avg_dwell_sec": round(float(np.mean(dw)), 2) if dw else 0.0,
        }

    events.sort(key=lambda e: (e["frame_index"], e["track_id"]))

    return {
        "entry_count": entry_count,
        "exit_count": exit_count,
        "unique_objects_visited": len(visited_ids),
        "visited_track_ids": visited_ids,
        "current_occupancy": int(occupancy_arr[-1]) if occupancy_arr.size > 0 else 0,
        "peak_occupancy": int(np.max(occupancy_arr)) if occupancy_arr.size > 0 else 0,
        "avg_dwell_time_sec": avg_dwell,
        "max_dwell_time_sec": max_dwell,
        "dwell_times": dwell_records,
        "by_class": clean_by_class,
        "occupancy_over_time": {
            "timestamps_sec": [round(float(t), 2) for t in ts_plot.tolist()],
            "frame_indices": f_plot.tolist(),
            "counts": occ_plot.tolist(),
        },
        "events": events,
    }


def _filter_tracking_by_class(
    tracking_data: Dict[str, Any], class_filter: List[str]
) -> Dict[str, Any]:
    """Return a filtered shallow copy of tracking_data for line-zone class filtering."""
    if not class_filter:
        return tracking_data
    allowed = set(class_filter)
    filtered_objs = [
        o for o in (tracking_data.get("objects") or []) if o.get("class_name") in allowed
    ]
    allowed_ids = {int(o["track_id"]) for o in filtered_objs}
    filtered_frames = []
    for fr in tracking_data.get("frames") or []:
        f_objs = [
            item
            for item in (fr.get("objects") or [])
            if int(item["track_id"]) in allowed_ids or item.get("class_name") in allowed
        ]
        filtered_frames.append(
            {
                "frame_index": fr.get("frame_index"),
                "timestamp_sec": fr.get("timestamp_sec"),
                "objects": f_objs,
            }
        )
    return {
        "video_info": tracking_data.get("video_info") or {},
        "summary": tracking_data.get("summary") or {},
        "objects": filtered_objs,
        "frames": filtered_frames,
    }


def _compute_line_zone_stats(
    zone_scaled: Dict[str, Any], tracking_data: Dict[str, Any]
) -> Dict[str, Any]:
    """Compute IN/OUT stats for a 'line' zone reusing compute_line_crossings."""
    video_info = tracking_data.get("video_info") or {}
    fps = float(video_info.get("fps") or 30.0)
    if fps <= 0:
        fps = 30.0

    filtered = _filter_tracking_by_class(
        tracking_data, zone_scaled.get("class_filter") or []
    )
    p1, p2 = zone_scaled["points"]
    res = compute_line_crossings(
        tracking_data=filtered,
        x1=p1[0],
        y1=p1[1],
        x2=p2[0],
        y2=p2[1],
    )

    events: List[Dict[str, Any]] = []
    visited_ids = sorted({int(e["track_id"]) for e in res["events"]})
    for ev in res["events"]:
        fidx = int(ev["frame_index"])
        events.append(
            {
                "zone_id": zone_scaled["zone_id"],
                "zone_name": zone_scaled["name"],
                "zone_color": zone_scaled["color"],
                "track_id": int(ev["track_id"]),
                "class_name": ev["class_name"],
                "event": ev["direction"],
                "direction": ev["direction"],
                "frame_index": fidx,
                "timestamp_sec": round(fidx / fps, 3),
            }
        )

    by_class = {}
    for cname, counts in res["by_class"].items():
        by_class[cname] = {
            "in": counts["in"],
            "out": counts["out"],
            "entries": counts["in"],
            "exits": counts["out"],
        }

    return {
        "entry_count": res["total_in"],
        "exit_count": res["total_out"],
        "net": res["net"],
        "unique_objects_visited": len(visited_ids),
        "visited_track_ids": visited_ids,
        "current_occupancy": None,
        "peak_occupancy": None,
        "avg_dwell_time_sec": None,
        "max_dwell_time_sec": None,
        "dwell_times": [],
        "by_class": by_class,
        "occupancy_over_time": {"timestamps_sec": [], "frame_indices": [], "counts": []},
        "events": events,
    }


def compute_all_zones_stats(
    zones: List[Dict[str, Any]], tracking_data: Dict[str, Any]
) -> Dict[str, Any]:
    """Compute per-zone stats and combined timeline events from saved tracking JSON."""
    video_info = tracking_data.get("video_info") or {}
    zone_results: List[Dict[str, Any]] = []
    all_events: List[Dict[str, Any]] = []

    for zone in zones:
        scaled = scale_zone_to_processed(zone, video_info)
        if zone.get("type") == "line":
            stats = _compute_line_zone_stats(scaled, tracking_data)
        else:
            stats = _compute_area_zone_stats(scaled, tracking_data)

        zone_entry = {
            "zone_id": zone["zone_id"],
            "name": zone["name"],
            "type": zone["type"],
            "shape": zone.get("shape"),
            "color": zone["color"],
            "points": zone["points"],
            "class_filter": zone.get("class_filter") or [],
            **stats,
        }
        zone_results.append(zone_entry)
        all_events.extend(stats["events"])

    all_events.sort(key=lambda e: (e["frame_index"], e["track_id"]))

    return {
        "zone_count": len(zone_results),
        "zones": zone_results,
        "all_events": all_events,
    }


def _hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    """Convert #RRGGBB or #RGB hex string to OpenCV BGR tuple."""
    h = hex_color.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return (34, 197, 94)
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def render_zone_map_image(
    zones: List[Dict[str, Any]],
    video_info: Dict[str, Any],
    snapshot_path: Path | str,
    output_path: Path | str,
    zone_stats: Optional[Dict[str, Any]] = None,
) -> Path:
    """Render all configured zones onto the frame snapshot for PDF and preview."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    snap = Path(snapshot_path)
    width = max(2, int(video_info.get("width") or 640))
    height = max(2, int(video_info.get("height") or 360))

    bg = cv2.imread(str(snap)) if snap.exists() else None
    if bg is None:
        bg = np.full((height, width, 3), 24, dtype=np.uint8)
    elif bg.shape[1] != width or bg.shape[0] != height:
        bg = cv2.resize(bg, (width, height), interpolation=cv2.INTER_AREA)

    overlay = bg.copy()
    stats_by_id = {
        z["zone_id"]: z for z in ((zone_stats or {}).get("zones") or [])
    }

    for zone in zones:
        scaled = scale_zone_to_processed(zone, video_info)
        pts = np.asarray(scaled["points"], dtype=np.int32)
        color_bgr = _hex_to_bgr(zone.get("color", "#22c55e"))

        if zone.get("type") == "line" and len(pts) == 2:
            cv2.line(bg, tuple(pts[0]), tuple(pts[1]), color_bgr, 3, lineType=cv2.LINE_AA)
            cv2.circle(bg, tuple(pts[0]), 5, color_bgr, -1)
            cv2.circle(bg, tuple(pts[1]), 5, color_bgr, -1)
            lx = int((pts[0][0] + pts[1][0]) / 2)
            ly = max(20, int((pts[0][1] + pts[1][1]) / 2) - 8)
        elif len(pts) >= 3:
            cv2.fillPoly(overlay, [pts], color_bgr)
            cv2.polylines(bg, [pts], isClosed=True, color=color_bgr, thickness=2, lineType=cv2.LINE_AA)
            lx = int(np.mean(pts[:, 0]))
            ly = max(20, int(np.min(pts[:, 1])) + 18)
        else:
            continue

        zst = stats_by_id.get(zone["zone_id"])
        label = zone["name"]
        if zst is not None:
            label = f"{zone['name']} (IN:{zst['entry_count']} OUT:{zst['exit_count']})"

        cv2.putText(bg, label, (max(6, lx - 40), ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(bg, label, (max(6, lx - 40), ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    blended = cv2.addWeighted(overlay, 0.25, bg, 0.75, 0)
    # Re-draw crisp borders/text over blended fill
    for zone in zones:
        scaled = scale_zone_to_processed(zone, video_info)
        pts = np.asarray(scaled["points"], dtype=np.int32)
        color_bgr = _hex_to_bgr(zone.get("color", "#22c55e"))
        if zone.get("type") == "line" and len(pts) == 2:
            cv2.line(blended, tuple(pts[0]), tuple(pts[1]), color_bgr, 3, lineType=cv2.LINE_AA)
        elif len(pts) >= 3:
            cv2.polylines(blended, [pts], isClosed=True, color=color_bgr, thickness=2, lineType=cv2.LINE_AA)

    cv2.imwrite(str(out), blended)
    return out

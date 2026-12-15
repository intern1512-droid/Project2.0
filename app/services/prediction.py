"""Object trajectory prediction using a constant-velocity 2D Kalman filter.

Computes future centroid positions solely from saved tracking JSON.
All positions, errors, and uncertainty radii are strictly in pixels.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

MIN_HORIZON_SEC = 0.5
MAX_HORIZON_SEC = 5.0
KALMAN_MIN_POINTS = 5
HISTORY_WINDOW_POINTS = 30
PREDICTION_STEP_SEC = 0.2


class PredictionError(Exception):
    """Raised when prediction inputs or track lookup fail."""


def extract_track_observations(
    tracking_data: Dict[str, Any], track_id: int
) -> Tuple[Optional[Dict[str, Any]], List[Tuple[int, float, float, float]]]:
    """Extract sorted (frame_index, timestamp_sec, cx, cy) observations for a track_id."""
    video_info = tracking_data.get("video_info") or {}
    fps = float(video_info.get("fps") or 30.0)
    if fps <= 0:
        fps = 30.0

    objects = tracking_data.get("objects") or []
    obj_meta = next(
        (o for o in objects if int(o.get("track_id", -1)) == int(track_id)),
        None,
    )

    obs: List[Tuple[int, float, float, float]] = []
    frames = tracking_data.get("frames") or []
    if frames:
        for fr in frames:
            fidx = int(fr.get("frame_index", 0))
            t_sec = float(fr.get("timestamp_sec", fidx / fps))
            for item in fr.get("objects") or []:
                if int(item.get("track_id", -1)) == int(track_id):
                    cx, cy = item["centroid"]
                    obs.append((fidx, t_sec, float(cx), float(cy)))
    elif obj_meta is not None:
        start_f = int(obj_meta.get("first_frame", 0))
        skip = max(1, int(video_info.get("frame_skip", 1)))
        for idx, pt in enumerate(obj_meta.get("trajectory") or []):
            fidx = start_f + idx * skip
            obs.append((fidx, fidx / fps, float(pt[0]), float(pt[1])))

    obs.sort(key=lambda row: row[0])
    return obj_meta, obs


def _fit_kalman_cv(
    points: np.ndarray, times: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Run a 2D constant-velocity Kalman filter over (times, points).

    State vector: [x, y, vx, vy]^T in pixels and pixels/second.
    Handles irregular dt (frame skips or occlusion gaps) cleanly.
    """
    init_vx = 0.0
    init_vy = 0.0
    if len(points) >= 2:
        dt0 = max(1e-3, float(times[1] - times[0]))
        init_vx = float(points[1, 0] - points[0, 0]) / dt0
        init_vy = float(points[1, 1] - points[0, 1]) / dt0

    x = np.array([points[0, 0], points[0, 1], init_vx, init_vy], dtype=np.float64)
    P = np.diag([25.0, 25.0, 400.0, 400.0])
    H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    R = np.eye(2, dtype=np.float64) * 16.0  # ~4 px measurement std dev
    I4 = np.eye(4, dtype=np.float64)
    sigma_a2 = 180.0 ** 2  # Acceleration process noise (px/s^2)^2

    for i in range(1, len(points)):
        dt = float(times[i] - times[i - 1])
        dt = max(1e-3, min(dt, 5.0))

        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        # Continuous white-noise acceleration process covariance
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        q_scale = sigma_a2 * (2.5 if dt > 0.5 else 1.0)
        Q = q_scale * np.array(
            [
                [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
                [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
                [0.5 * dt3, 0.0, dt2, 0.0],
                [0.0, 0.5 * dt3, 0.0, dt2],
            ],
            dtype=np.float64,
        )

        # Predict
        x = F @ x
        P = F @ P @ F.T + Q

        # Update
        z = points[i]
        y_res = z - (H @ x)
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ y_res
        P = (I4 - K @ H) @ P

    return x, P


def _fit_linear_fallback(
    points: np.ndarray, times: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Linear least-squares fallback for short tracks (< 5 points)."""
    t_last = float(times[-1])
    if len(points) == 1:
        x = np.array([points[0, 0], points[0, 1], 0.0, 0.0], dtype=np.float64)
        P = np.diag([36.0, 36.0, 225.0, 225.0])
        return x, P

    t_rel = times - times[0]
    if float(np.ptp(t_rel)) < 1e-4:
        x = np.array([points[-1, 0], points[-1, 1], 0.0, 0.0], dtype=np.float64)
        P = np.diag([36.0, 36.0, 225.0, 225.0])
        return x, P

    # Weighted linear fit giving slightly more weight to recent points
    weights = np.linspace(0.5, 1.0, num=len(points))
    vx, cx = np.polyfit(t_rel, points[:, 0], deg=1, w=weights)
    vy, cy = np.polyfit(t_rel, points[:, 1], deg=1, w=weights)
    t_end_rel = t_last - float(times[0])
    px = float(vx * t_end_rel + cx)
    py = float(vy * t_end_rel + cy)

    x = np.array([px, py, float(vx), float(vy)], dtype=np.float64)
    P = np.diag([49.0, 49.0, 625.0, 625.0])
    return x, P


def _propagate_state(
    x: np.ndarray, P: np.ndarray, dt: float
) -> Tuple[float, float, float]:
    """Propagate state forward by dt seconds and return (px, py, uncertainty_radius_px)."""
    dt = max(0.0, float(dt))
    F = np.array(
        [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    sigma_a2 = 160.0 ** 2
    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt2 * dt2
    Q = sigma_a2 * np.array(
        [
            [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
            [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
            [0.5 * dt3, 0.0, dt2, 0.0],
            [0.0, 0.5 * dt3, 0.0, dt2],
        ],
        dtype=np.float64,
    )
    x_fut = F @ x
    P_fut = F @ P @ F.T + Q
    pos_var = max(float(P_fut[0, 0]), float(P_fut[1, 1]), 1.0)
    # Radius grows smoothly with horizon
    radius = math.sqrt(pos_var) * 1.15 + 6.0 * dt
    return float(x_fut[0]), float(x_fut[1]), float(radius)


def _evaluate_accuracy(
    obs_history: List[Tuple[int, float, float, float]],
    obs_future: List[Tuple[int, float, float, float]],
    x_state: np.ndarray,
    P_cov: np.ndarray,
    t_ref: float,
    horizon: float,
) -> Dict[str, Any]:
    """Compare predicted positions against actual later observations in pixels."""
    targets = [row for row in obs_future if 0.0 < (row[1] - t_ref) <= horizon]
    eval_mode = "future_actual"

    # If inspecting near the end of a long track, run a retrospective split check
    if not targets and len(obs_history) >= 8:
        split_idx = max(5, int(len(obs_history) * 0.7))
        hist_sub = obs_history[:split_idx]
        targets = obs_history[split_idx:]
        pts_sub = np.array([[r[2], r[3]] for r in hist_sub], dtype=np.float64)
        t_sub = np.array([r[1] for r in hist_sub], dtype=np.float64)
        x_state, P_cov = _fit_kalman_cv(pts_sub, t_sub)
        t_ref = float(t_sub[-1])
        targets = [row for row in targets if 0.0 < (row[1] - t_ref) <= horizon]
        eval_mode = "retrospective_split"

    if not targets:
        return {
            "available": False,
            "mode": None,
            "num_points": 0,
            "avg_error_px": None,
            "max_error_px": None,
            "unit": "pixels",
            "note": "Not enough later frames to estimate prediction error.",
        }

    errors: List[float] = []
    for _fidx, t_act, ax, ay in targets:
        px, py, _ = _propagate_state(x_state, P_cov, t_act - t_ref)
        errors.append(math.hypot(px - ax, py - ay))

    err_arr = np.asarray(errors, dtype=np.float64)
    return {
        "available": True,
        "mode": eval_mode,
        "num_points": int(err_arr.size),
        "avg_error_px": round(float(np.mean(err_arr)), 2),
        "max_error_px": round(float(np.max(err_arr)), 2),
        "unit": "pixels",
        "note": (
            "Estimated short-term accuracy vs. later actual frames (pixels)."
            if eval_mode == "future_actual"
            else "Estimated accuracy from retrospective track split (pixels)."
        ),
    }


def _point_in_polygon(px: float, py: float, poly: List[List[float]]) -> bool:
    """Ray-casting point-in-polygon check for a single point."""
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i][0], poly[i][1]
        xj, yj = poly[j][0], poly[j][1]
        if ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / ((yj - yi) if (yj - yi) != 0 else 1e-12) + xi
        ):
            inside = not inside
        j = i
    return inside


def predict_track_trajectory(
    tracking_data: Dict[str, Any],
    track_id: int,
    current_time: Optional[float] = None,
    horizon_sec: float = 2.0,
    zones_scaled: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Predict future centroid path for track_id up to current_time + horizon_sec."""
    horizon = max(MIN_HORIZON_SEC, min(MAX_HORIZON_SEC, float(horizon_sec)))
    obj_meta, all_obs = extract_track_observations(tracking_data, track_id)

    if not all_obs and obj_meta is None:
        raise PredictionError(f"Track ID #{track_id} was not found in this analysis.")

    if not all_obs:
        return {
            "track_id": int(track_id),
            "class_name": obj_meta.get("class_name") if obj_meta else "object",
            "has_prediction": False,
            "method": "none",
            "label": "Predicted (estimate)",
            "message": f"Track #{track_id} has no recorded centroid points.",
            "past_points": [],
            "predicted_points": [],
            "predicted_zone_entries": [],
            "accuracy": {"available": False, "unit": "pixels"},
        }

    first_t = all_obs[0][1]
    last_t = all_obs[-1][1]
    ref_time = float(last_t if current_time is None else current_time)

    obs_up_to_now = [row for row in all_obs if row[1] <= ref_time + 1e-6]
    obs_after_now = [row for row in all_obs if row[1] > ref_time + 1e-6]

    class_name = (obj_meta or {}).get("class_name", "object")
    if not obs_up_to_now:
        return {
            "track_id": int(track_id),
            "class_name": class_name,
            "has_prediction": False,
            "method": "none",
            "label": "Predicted (estimate)",
            "current_time": round(ref_time, 3),
            "first_seen_time": round(first_t, 3),
            "last_seen_time": round(last_t, 3),
            "horizon_sec": horizon,
            "message": (
                f"Track #{track_id} ({class_name}) is not present at {ref_time:.2f}s "
                f"(first seen at {first_t:.2f}s)."
            ),
            "past_points": [],
            "predicted_points": [],
            "predicted_zone_entries": [],
            "accuracy": {"available": False, "unit": "pixels"},
        }

    recent = obs_up_to_now[-HISTORY_WINDOW_POINTS:]
    pts = np.array([[r[2], r[3]] for r in recent], dtype=np.float64)
    times = np.array([r[1] for r in recent], dtype=np.float64)

    if len(recent) >= KALMAN_MIN_POINTS:
        x_state, P_cov = _fit_kalman_cv(pts, times)
        method = "kalman_cv"
    elif len(recent) >= 2:
        x_state, P_cov = _fit_linear_fallback(pts, times)
        method = "linear_fallback"
    else:
        x_state, P_cov = _fit_linear_fallback(pts, times)
        method = "stationary_fallback"

    t_anchor = float(times[-1])
    num_steps = max(2, int(round(horizon / PREDICTION_STEP_SEC)))
    dt_steps = np.linspace(PREDICTION_STEP_SEC, horizon, num=num_steps)

    predicted_points: List[Dict[str, Any]] = []
    for dt in dt_steps.tolist():
        px, py, radius = _propagate_state(x_state, P_cov, dt)
        predicted_points.append(
            {
                "dt_sec": round(float(dt), 2),
                "timestamp_sec": round(t_anchor + float(dt), 2),
                "x": round(px, 2),
                "y": round(py, 2),
                "uncertainty_radius_px": round(radius, 2),
            }
        )

    # Check optional zone entry predictions for "area" zones
    predicted_zone_entries: List[Dict[str, Any]] = []
    if zones_scaled:
        curr_x, curr_y = float(pts[-1, 0]), float(pts[-1, 1])
        for z in zones_scaled:
            if z.get("type") != "area":
                continue
            cls_filter = z.get("class_filter") or []
            if cls_filter and class_name not in cls_filter:
                continue
            poly = z.get("points") or []
            if len(poly) < 3 or _point_in_polygon(curr_x, curr_y, poly):
                continue
            for pred_pt in predicted_points:
                if _point_in_polygon(pred_pt["x"], pred_pt["y"], poly):
                    eta = pred_pt["dt_sec"]
                    predicted_zone_entries.append(
                        {
                            "zone_id": z.get("zone_id"),
                            "zone_name": z.get("name"),
                            "eta_sec": eta,
                            "message": (
                                f"Track #{track_id} is likely to enter "
                                f"{z.get('name')} in ~{eta:.1f} s"
                            ),
                        }
                    )
                    break

    accuracy = _evaluate_accuracy(
        obs_history=obs_up_to_now,
        obs_future=obs_after_now,
        x_state=x_state,
        P_cov=P_cov,
        t_ref=t_anchor,
        horizon=horizon,
    )

    speed_px_per_sec = round(math.hypot(float(x_state[2]), float(x_state[3])), 2)

    return {
        "track_id": int(track_id),
        "class_name": class_name,
        "has_prediction": True,
        "method": method,
        "label": "Predicted (estimate)",
        "current_time": round(ref_time, 3),
        "anchor_time": round(t_anchor, 3),
        "first_seen_time": round(first_t, 3),
        "last_seen_time": round(last_t, 3),
        "horizon_sec": horizon,
        "velocity_px_per_sec": speed_px_per_sec,
        "velocity_unit": "pixels/s",
        "history_points_used": len(recent),
        "past_points": [
            {
                "frame_index": r[0],
                "timestamp_sec": round(r[1], 3),
                "x": round(r[2], 2),
                "y": round(r[3], 2),
            }
            for r in obs_up_to_now
        ],
        "predicted_points": predicted_points,
        "predicted_zone_entries": predicted_zone_entries,
        "accuracy": accuracy,
        "message": (
            "Short-term constant-velocity Kalman estimate (less accurate for sudden turns or stops)."
            if method == "kalman_cv"
            else "Short track (< 5 points): using linear estimate."
        ),
    }

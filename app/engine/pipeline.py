"""Main video processing pipeline: detection, BoT-SORT tracking, annotation, and JSON export."""

from __future__ import annotations

import ctypes
import gc
import os
from dataclasses import asdict
import json
import logging
import sys
import threading
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.config import (
    CATEGORIES,
    CLASS_TO_CATEGORY,
    DEFAULT_CONFIDENCE,
    DEFAULT_IMGSZ,
    DEFAULT_OUTPUT_DIR,
    MAX_FRAME_WIDTH,
    STATIONARY_DISPLACEMENT_THRESHOLD_PX,
    TARGET_CLASSES,
    TRAIL_MAX_LENGTH,
    PIXELS_PER_METER,
    PLATE_AUTO_ENHANCE_DEFAULT,
)
from app.engine.anpr import AnprProcessor, PlateDetectionTracker
from app.engine.tracker_utils import (
    compute_displacement_and_vector,
    compute_path_length,
    compute_recent_direction,
    get_id_color,
    vector_to_compass,
)
from app.engine.video_io import (
    VideoCancelledError,
    VideoValidationError,
    reencode_to_h264,
    resize_frame_if_needed,
    validate_video_file,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str], None]


class VideoProcessingError(Exception):
    """Raised when video validation, tracking, or encoding fails."""


class JobCancelledError(Exception):
    """Raised when processing is cancelled by the user."""


def _estimate_speed_kmh(
    points: List[List[int]],
    fps: float,
    frame_skip: int,
    pixels_per_meter: float = PIXELS_PER_METER,
) -> float:
    """Estimate speed from the most recent track segment."""
    if len(points) < 2 or fps <= 0:
        return 0.0
    meters_per_pixel = 1.0 / max(0.1, float(pixels_per_meter))
    px_per_second = 0.0
    used_samples = 0
    for previous, current in zip(points[-11:-1], points[-10:]):
        px_distance = float(np.hypot(current[0] - previous[0], current[1] - previous[1]))
        if px_distance >= 0.5:
            px_per_second += px_distance * (fps / float(frame_skip))
            used_samples += 1
    if used_samples:
        px_per_second /= float(used_samples)
    meters_per_second = px_per_second * meters_per_pixel
    return round(max(0.0, meters_per_second * 3.6), 1)


def _notify(callback: Optional[ProgressCallback], percent: float, message: str) -> None:
    """Safely invoke progress_callback if provided."""
    if callback is not None:
        callback(round(min(100.0, max(0.0, percent)), 2), message)


def _draw_object_overlay(
    frame: np.ndarray,
    bbox: List[int],
    centroid: List[int],
    track_id: int,
    class_name: str,
    confidence: float,
    trail: Deque[Tuple[int, int]],
    direction: str,
    dir_unit: Tuple[float, float],
    plate_text: Optional[str] = None,
    plate_uncertain: bool = False,
    speed_kmh: float = 0.0,
) -> None:
    """Draw bounding box, Class #ID label, optional plate badge, trail, and direction arrow/text onto frame."""
    color = get_id_color(track_id)
    x1, y1, x2, y2 = bbox
    cx, cy = centroid

    # 1. Trajectory trail (last ~30 points)
    if len(trail) >= 2:
        pts = np.array(trail, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

    # 2. Bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # 3. Label: Class #ID (confidence)
    label = f"{class_name} #{track_id} ({confidence:.2f})"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.52
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    label_y_top = max(0, y1 - th - baseline - 6)
    label_y_bottom = label_y_top + th + baseline + 6
    cv2.rectangle(
        frame,
        (x1, label_y_top),
        (min(frame.shape[1] - 1, x1 + tw + 8), label_y_bottom),
        color,
        -1,
    )
    cv2.putText(
        frame,
        label,
        (x1 + 4, label_y_bottom - baseline - 2),
        font,
        font_scale,
        (0, 0, 0),
        thickness,
        cv2.LINE_AA,
    )

    # 3b. Number Plate badge above the vehicle box (or just below label if at top edge)
    if plate_text:
        plate_label = f"{plate_text} (?)" if plate_uncertain else plate_text
        p_scale = 0.52
        p_thick = 2 if not plate_uncertain else 1
        (pw, ph), p_base = cv2.getTextSize(plate_label, font, p_scale, p_thick)
        box_h = ph + p_base + 6
        if label_y_top >= box_h + 2:
            py_bottom = label_y_top - 2
            py_top = py_bottom - box_h
        else:
            py_top = min(frame.shape[0] - box_h - 1, label_y_bottom + 2)
            py_bottom = py_top + box_h
        px_right = min(frame.shape[1] - 1, x1 + pw + 10)
        bg_color = (0, 165, 255) if plate_uncertain else (0, 230, 255)
        cv2.rectangle(frame, (x1, py_top), (px_right, py_bottom), bg_color, -1)
        cv2.rectangle(frame, (x1, py_top), (px_right, py_bottom), (15, 23, 42), 1)
        cv2.putText(
            frame,
            plate_label,
            (x1 + 5, py_bottom - p_base - 2),
            font,
            p_scale,
            (15, 23, 42),
            p_thick,
            cv2.LINE_AA,
        )

    if class_name in ("car", "motorcycle", "bus", "truck"):
        panel_lines = [
            f"Type: {class_name.capitalize()}",
            f"Number Plate: {plate_text or 'Detecting'}",
            f"Speed: {speed_kmh:.0f} km/h",
        ]
        panel_font = cv2.FONT_HERSHEY_SIMPLEX
        panel_scale = 0.48
        panel_thickness = 1
        line_height = 18
        max_width = max(
            cv2.getTextSize(line, panel_font, panel_scale, panel_thickness)[0][0]
            for line in panel_lines
        )
        panel_x1 = min(x1, max(0, frame.shape[1] - max_width - 12))
        panel_y1 = min(y2 + 4, max(0, frame.shape[0] - (len(panel_lines) * line_height + 8)))
        panel_x2 = min(frame.shape[1] - 1, panel_x1 + max_width + 10)
        panel_y2 = min(frame.shape[0] - 1, panel_y1 + len(panel_lines) * line_height + 7)
        cv2.rectangle(
            frame,
            (panel_x1, panel_y1),
            (panel_x2, panel_y2),
            (0, 86, 204),
            -1,
        )
        cv2.rectangle(
            frame,
            (panel_x1, panel_y1),
            (panel_x2, panel_y2),
            (15, 23, 42),
            1,
        )
        for index, line in enumerate(panel_lines):
            text_y = panel_y1 + 16 + index * line_height
            cv2.putText(
                frame,
                line,
                (panel_x1 + 5, text_y),
                panel_font,
                panel_scale,
                (255, 255, 255),
                panel_thickness,
                cv2.LINE_AA,
            )

    # 4. Centroid dot + direction arrow/text
    cv2.circle(frame, (cx, cy), 4, color, -1, lineType=cv2.LINE_AA)
    if direction != "Stationary":
        arrow_len = 28
        end_x = int(round(cx + dir_unit[0] * arrow_len))
        end_y = int(round(cy + dir_unit[1] * arrow_len))
        cv2.arrowedLine(
            frame,
            (cx, cy),
            (end_x, end_y),
            color,
            2,
            tipLength=0.35,
            line_type=cv2.LINE_AA,
        )

    dir_text = f"Dir: {direction}"
    dir_y = min(frame.shape[0] - 8, y2 + 16)
    cv2.putText(
        frame,
        dir_text,
        (x1 + 2, dir_y),
        font,
        0.48,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        dir_text,
        (x1 + 2, dir_y),
        font,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def _draw_plate_overlay(frame: np.ndarray, detection: Dict[str, Any]) -> None:
    """Draw a detector-only plate box and its independent Plate ID."""
    x1, y1, x2, y2 = detection["bbox"]
    color = (0, 220, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = f"Plate {detection['plate_id']} ({detection['confidence']:.2f})"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thickness = 1
    (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, thickness)
    top = max(0, y1 - text_height - baseline - 4)
    cv2.rectangle(
        frame,
        (x1, top),
        (min(frame.shape[1] - 1, x1 + text_width + 6), y1),
        color,
        -1,
    )
    cv2.putText(
        frame,
        label,
        (x1 + 3, max(text_height, y1 - baseline - 2)),
        font,
        scale,
        (15, 23, 42),
        thickness,
        cv2.LINE_AA,
    )


def process_video(
    input_path: Path | str,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    output_prefix: Optional[str] = None,
    frame_skip: int = 1,
    conf: float = DEFAULT_CONFIDENCE,
    imgsz: int = DEFAULT_IMGSZ,
    max_width: int = MAX_FRAME_WIDTH,
    progress_callback: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
    anpr_processor: Optional[AnprProcessor] = None,
    tracker: Optional[Any] = None,
    plate_processor: Optional[PlateDetectionTracker] = None,
    automatic_enhancement: bool = PLATE_AUTO_ENHANCE_DEFAULT,
) -> Dict[str, Any]:
    """Run YOLOv8n + BoT-SORT tracking and plate localization on a video.

    Produces:
      1. H.264 annotated MP4 video.
      2. Structured tracking JSON with video info, summaries, objects, and frame records.
    The legacy anpr_processor argument supplies only its detector; OCR is not invoked.
    """
    if frame_skip < 1:
        raise VideoProcessingError("frame_skip must be >= 1.")

    _notify(progress_callback, 1.0, "Validating input video...")
    try:
        meta = validate_video_file(input_path, max_width=max_width)
    except VideoValidationError as exc:
        raise VideoProcessingError(str(exc)) from exc

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_prefix or meta.path.stem

    raw_video_path = out_dir / f"{prefix}_raw_temp.mp4"
    final_video_path = out_dir / f"{prefix}_annotated.mp4"
    json_path = out_dir / f"{prefix}_tracking.json"

    _notify(progress_callback, 4.0, "Loading YOLOv8n + BoT-SORT tracker...")
    if tracker is None:
        from app.engine.detector import ObjectTracker

        tracker = ObjectTracker(conf=conf, imgsz=imgsz)

    plates_dir = out_dir / "plates"
    if plate_processor is not None and anpr_processor is not None:
        raise VideoProcessingError("Specify either plate_processor or anpr_processor, not both.")
    if plate_processor is not None:
        plates = plate_processor
    elif anpr_processor is not None:
        plates = PlateDetectionTracker(
            plates_dir=plates_dir,
            plate_detector=anpr_processor.plate_detector,
            frame_interval=anpr_processor.frame_interval,
        )
    else:
        plates = AnprProcessor(
            plates_dir=plates_dir,
            automatic_enhancement=automatic_enhancement,
        )
    if plates.plates_dir is None:
        plates.plates_dir = plates_dir

    cap = cv2.VideoCapture(str(meta.path))
    if not cap.isOpened():
        raise VideoProcessingError(f"Failed to reopen video: {meta.path}")

    out_fps = max(1.0, meta.fps / float(frame_skip))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(raw_video_path),
        fourcc,
        out_fps,
        (meta.resized_width, meta.resized_height),
    )
    if not writer.isOpened():
        cap.release()
        raise VideoProcessingError("Failed to initialize OpenCV VideoWriter.")

    # Per-track state
    trails: Dict[int, Deque[Tuple[int, int]]] = defaultdict(
        lambda: deque(maxlen=TRAIL_MAX_LENGTH)
    )
    track_points: Dict[int, List[List[int]]] = defaultdict(list)
    track_first_frame: Dict[int, int] = {}
    track_last_frame: Dict[int, int] = {}
    track_class_votes: Dict[int, Counter] = defaultdict(Counter)
    track_conf_sum: Dict[int, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    track_confidences: Dict[int, List[float]] = defaultdict(list)
    track_step_dirs: Dict[int, Counter] = defaultdict(Counter)

    frame_records: List[Dict[str, Any]] = []
    plate_readings: List[Dict[str, Any]] = []
    processed_frames = 0
    frame_idx = 0
    start_time = time.perf_counter()

    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("Video processing was cancelled by the user.")

            ok, frame = cap.read()
            if not ok or frame is None:
                break

            if frame_idx % frame_skip != 0:
                frame_idx += 1
                continue

            resized = resize_frame_if_needed(
                frame, (meta.resized_width, meta.resized_height)
            )
            try:
                detections = tracker.track_frame(resized)
            except Exception:
                logger.exception("Object detection/tracking failed on frame %s; skipping detections.", frame_idx)
                detections = []

            # Pass 1: update tracks and detect plates on the clean frame.
            pending_draws: List[
                Tuple[Any, str, Tuple[float, float], List[Dict[str, Any]], Optional[Dict[str, Any]], float]
            ] = []
            frame_objs: List[Dict[str, Any]] = []
            for det in detections:
                tid = det.track_id
                cx, cy = det.centroid

                trails[tid].append((cx, cy))
                track_points[tid].append([cx, cy])
                if tid not in track_first_frame:
                    track_first_frame[tid] = frame_idx
                track_last_frame[tid] = frame_idx

                track_class_votes[tid][det.class_name] += 1
                track_conf_sum[tid][det.class_name] += det.confidence
                track_confidences[tid].append(det.confidence)

                direction, dir_unit = compute_recent_direction(list(trails[tid]))
                if direction != "Stationary":
                    track_step_dirs[tid][direction] += 1

                frame_ts = round(frame_idx / meta.fps, 3)
                plate_detections: List[Dict[str, Any]] = []
                best_plate: Optional[Dict[str, Any]] = None
                if isinstance(plates, AnprProcessor):
                    readings_before = len(plates.readings)
                    best_plate, _plate_record = plates.process_vehicle(
                        frame=resized,
                        frame_index=frame_idx,
                        track_id=tid,
                        class_name=det.class_name,
                        vehicle_bbox=det.bbox,
                        timestamp_sec=frame_ts,
                    )
                    plates.remember_vehicle(
                        frame, resized.shape, tid, det.class_name, det.bbox, frame_idx, frame_ts
                    )
                    for plate_record in plates.readings[readings_before:]:
                        plate_readings.append(
                            {
                                "track_id": plate_record.track_id,
                                "frame": plate_record.frame,
                                "raw_text": plate_record.raw_text,
                                "cleaned_text": plate_record.cleaned_text,
                                "confidence": plate_record.confidence,
                                "crop_path": plate_record.crop_path,
                                "is_valid_format": plate_record.is_valid_format,
                                "timestamp_sec": plate_record.timestamp_sec,
                                "plate_view": plate_record.plate_view,
                                "det_confidence": plate_record.det_confidence,
                                "sharpness": plate_record.sharpness,
                                "crop_width": plate_record.crop_width,
                                "crop_height": plate_record.crop_height,
                                "clarity_score": plate_record.clarity_score,
                                "variant": plate_record.variant,
                                "normalized": plate_record.normalized,
                                "crop_id": plate_record.crop_id,
                                "original_crop_path": plate_record.original_crop_path,
                                "enhanced_crop_path": plate_record.enhanced_crop_path,
                            }
                        )
                else:
                    plate_detections = plates.process_vehicle(
                        frame=resized,
                        frame_index=frame_idx,
                        vehicle_track_id=tid,
                        class_name=det.class_name,
                        vehicle_bbox=det.bbox,
                        timestamp_sec=frame_ts,
                    )
                speed_kmh = _estimate_speed_kmh(
                    list(trails[tid]),
                    meta.fps,
                    frame_skip,
                )
                pending_draws.append(
                    (det, direction, dir_unit, plate_detections, best_plate, speed_kmh)
                )

                obj_rec: Dict[str, Any] = {
                    "track_id": tid,
                    "class_name": det.class_name,
                    "confidence": det.confidence,
                    "bbox": det.bbox,
                    "centroid": det.centroid,
                    "direction": direction,
                }
                if plate_detections:
                    obj_rec["plate_detections"] = [
                        {
                            "plate_id": plate["plate_id"],
                            "bbox": plate["bbox"],
                            "confidence": plate["confidence"],
                        }
                        for plate in plate_detections
                    ]
                if best_plate:
                    obj_rec["plate_text"] = best_plate.get("plate_text")
                    obj_rec["plate_confidence"] = best_plate.get("plate_confidence")
                    obj_rec["plate_status"] = best_plate.get("status", "Needs review")
                frame_objs.append(obj_rec)

            # Pass 2: draw all visual overlays onto frame
            for det, direction, dir_unit, plate_detections, best_plate, speed_kmh in pending_draws:
                plate_text = best_plate.get("plate_text") if best_plate else None
                plate_uncertain = bool(best_plate.get("plate_uncertain")) if best_plate else False
                _draw_object_overlay(
                    frame=resized,
                    bbox=det.bbox,
                    centroid=det.centroid,
                    track_id=det.track_id,
                    class_name=det.class_name,
                    confidence=det.confidence,
                    trail=trails[det.track_id],
                    direction=direction,
                    dir_unit=dir_unit,
                    plate_text=plate_text,
                    plate_uncertain=plate_uncertain,
                    speed_kmh=speed_kmh,
                )
                for plate_detection in plate_detections:
                    _draw_plate_overlay(resized, plate_detection)

            writer.write(resized)
            frame_records.append(
                {
                    "frame_index": frame_idx,
                    "timestamp_sec": round(frame_idx / meta.fps, 3),
                    "objects": frame_objs,
                }
            )
            processed_frames += 1

            if meta.frame_count > 0 and (processed_frames % 5 == 0 or frame_idx == meta.frame_count - 1):
                pct = 5.0 + 85.0 * min(1.0, (frame_idx + 1) / float(meta.frame_count))
                _notify(
                    progress_callback,
                    pct,
                    f"Tracking objects: frame {frame_idx + 1}/{meta.frame_count}",
                )

            frame_idx += 1
    except JobCancelledError:
        if raw_video_path.exists():
            raw_video_path.unlink(missing_ok=True)
        raise
    finally:
        cap.release()
        writer.release()

    plate_detection_enabled = plates.enabled
    if processed_frames == 0:
        if raw_video_path.exists():
            raw_video_path.unlink(missing_ok=True)
        raise VideoProcessingError("No frames could be processed from the video.")

    _notify(progress_callback, 89.0, "Temporal voting and final plate aggregation...")

    # Second pass: read plates again for vehicles that look faster than the limit.
    if isinstance(plates, AnprProcessor):
        _notify(progress_callback, 90.0, "Re-reading plates of speeding vehicles...")
        limit = float(os.getenv("SPEED_REREAD_KMH", "30"))
        for tid, points in track_points.items():
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("Video processing was cancelled by the user.")
            if _estimate_speed_kmh(points, meta.fps, frame_skip) > limit:
                plate_readings.extend(asdict(record) for record in plates.reread_vehicle(tid))

    # Release YOLO/PyTorch memory back to OS before spawning FFmpeg H.264 encode
    plates.release_model()
    del tracker
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass

    _notify(progress_callback, 92.0, "Re-encoding annotated video to H.264...")
    try:
        reencode_to_h264(
            raw_video_path,
            final_video_path,
            cancel_event=cancel_event,
        )
    except VideoCancelledError as exc:
        raise JobCancelledError(str(exc)) from exc
    finally:
        if raw_video_path.exists():
            raw_video_path.unlink(missing_ok=True)

    elapsed = max(1e-6, time.perf_counter() - start_time)
    processing_fps = processed_frames / elapsed

    # Build per-object summaries (assign each unique track ID to exactly one canonical class)
    _notify(progress_callback, 96.0, "Saving tracking, quality, and plate recovery results...")
    object_summaries: List[Dict[str, Any]] = []
    class_counts: Counter = Counter()
    category_counts: Dict[str, int] = {cat: 0 for cat in CATEGORIES}
    track_ids_by_class: Dict[str, List[int]] = defaultdict(list)
    if isinstance(plates, AnprProcessor):
        plates_detected_count = sum(
            1
            for tid in track_points.keys()
            if plates.aggregator.get_best_plate(tid) is not None
        )
    else:
        plates_detected_count = plates.unique_plate_count

    for tid in sorted(track_points.keys()):
        votes = track_class_votes[tid]
        # Tie-break by cumulative confidence so every track ID belongs to one class only.
        canonical_class = max(
            votes.keys(),
            key=lambda cname: (votes[cname], track_conf_sum[tid][cname]),
        )
        category = CLASS_TO_CATEGORY.get(canonical_class, "other")
        pts = track_points[tid]
        dx, dy, net_disp_px = compute_displacement_and_vector(pts[0], pts[-1])
        path_len_px = compute_path_length(pts)

        dominant_dir = vector_to_compass(
            dx, dy, threshold_px=STATIONARY_DISPLACEMENT_THRESHOLD_PX
        )
        if (
            dominant_dir == "Stationary"
            and path_len_px >= STATIONARY_DISPLACEMENT_THRESHOLD_PX * 2.0
            and track_step_dirs[tid]
        ):
            dominant_dir = track_step_dirs[tid].most_common(1)[0][0]

        avg_conf = sum(track_confidences[tid]) / len(track_confidences[tid])
        speed_kmh = _estimate_speed_kmh(
            pts,
            meta.fps,
            frame_skip,
        )
        first_f = track_first_frame[tid]
        last_f = track_last_frame[tid]
        first_seen_sec = round(first_f / meta.fps, 3)
        last_seen_sec = round(last_f / meta.fps, 3)
        time_on_screen_sec = round(max(0.0, last_seen_sec - first_seen_sec), 3)

        class_counts[canonical_class] += 1
        if category in category_counts:
            category_counts[category] += 1
        track_ids_by_class[canonical_class].append(tid)

        summary_item: Dict[str, Any] = {
                "track_id": tid,
                "class_name": canonical_class,
                "category": category,
                "first_frame": first_f,
                "last_frame": last_f,
                "frame_count": len(pts),
                "first_seen_sec": first_seen_sec,
                "last_seen_sec": last_seen_sec,
                "time_on_screen_sec": time_on_screen_sec,
                "avg_confidence": round(avg_conf, 4),
                "displacement_px": round(net_disp_px, 2),
                "path_length_px": round(path_len_px, 2),
                "displacement_unit": "pixels",
                "dominant_direction": dominant_dir,
                "trajectory": pts,
                "estimated_speed_kmh": speed_kmh,
                "speed_unit": "km/h",
                "speed_calibration": "approximate",
            }
        if isinstance(plates, AnprProcessor):
            best_plate = plates.aggregator.get_best_plate(tid)
            if best_plate:
                summary_item.update(
                    {
                        "plate_text": best_plate.get("plate_text"),
                        "plate_confidence": best_plate.get("plate_confidence"),
                        "plate_image_path": best_plate.get("plate_image_path"),
                        "plate_uncertain": best_plate.get("plate_uncertain"),
                        "plate_valid_format": best_plate.get("is_valid_format"),
                        "plate_reading_count": best_plate.get("reading_count"),
                        "plate_view": best_plate.get("plate_view"),
                        "plate_timestamp_sec": best_plate.get("plate_timestamp_sec"),
                        "plate_clarity_score": best_plate.get("plate_clarity_score"),
                        "plate_status": best_plate.get("status", "Needs review"),
                        "plate_candidates": best_plate.get("candidates", []),
                        "plate_normalized": best_plate.get("normalized", False),
                        "front_plate": None,
                        "rear_plate": None,
                    }
                )
        object_summaries.append(summary_item)

    all_target_class_counts = {
        cname: int(class_counts.get(cname, 0)) for cname in TARGET_CLASSES.values()
    }
    has_detections = len(object_summaries) > 0
    summary = {
        "total_unique_objects": len(object_summaries),
        "category_counts": category_counts,
        "class_counts": all_target_class_counts,
        "detected_classes": {k: int(v) for k, v in sorted(class_counts.items())},
        "track_ids_by_class": dict(sorted(track_ids_by_class.items())),
        "has_detections": has_detections,
        "anpr_enabled": plate_detection_enabled,
        "plate_detection_enabled": plate_detection_enabled,
        "plates_detected_count": plates_detected_count,
        "message": (
            "Tracking completed successfully."
            if has_detections
            else "No target objects (humans, vehicles, or animals) were detected in this video."
        ),
    }

    video_info = {
        "filename": meta.path.name,
        "fps": round(meta.fps, 3),
        "output_fps": round(out_fps, 3),
        "width": meta.resized_width,
        "height": meta.resized_height,
        "original_width": meta.original_width,
        "original_height": meta.original_height,
        "duration_seconds": round(meta.duration_seconds, 3),
        "frame_count": meta.frame_count,
        "processed_frames": processed_frames,
        "frame_skip": frame_skip,
        "processing_time_seconds": round(elapsed, 3),
        "processing_fps": round(processing_fps, 2),
    }

    payload = {
        "video_info": video_info,
        "summary": summary,
        "objects": object_summaries,
        "plate_readings": plate_readings,
        "plate_detections": getattr(plates, "detections", []),
        "plate_crops": getattr(plates, "crop_records", []),
        "plate_cache_paths": sorted(getattr(plates, "cache_paths", set())),
        "frames": frame_records,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))

    _notify(progress_callback, 100.0, "Processing complete.")

    return {
        "annotated_video_path": str(final_video_path),
        "tracking_json_path": str(json_path),
        "video_info": video_info,
        "summary": summary,
        "objects": object_summaries,
        "plate_readings": plate_readings,
        "plate_detections": getattr(plates, "detections", []),
        "plate_crops": getattr(plates, "crop_records", []),
        "plate_cache_paths": sorted(getattr(plates, "cache_paths", set())),
    }
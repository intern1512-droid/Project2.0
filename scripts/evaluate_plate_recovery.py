"""Evaluate baseline and enhanced plate OCR against a local ground-truth CSV."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from app.engine.pipeline import process_video


def normalize(text: Any) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(text or "").upper())


def character_error_rate(reference: str, prediction: str) -> float:
    """Return Levenshtein distance divided by reference length."""
    previous = list(range(len(prediction) + 1))
    for row_index, ref_char in enumerate(reference, start=1):
        current = [row_index]
        for column_index, pred_char in enumerate(prediction, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column_index] + 1,
                    previous[column_index - 1] + (ref_char != pred_char),
                )
            )
        previous = current
    return previous[-1] / max(1, len(reference))


def load_ground_truth(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError("Ground-truth CSV must include a header row.")
        columns = {re.sub(r"[^a-z0-9]", "", name.lower()): name for name in reader.fieldnames}
        video_col = columns.get("video")
        track_col = columns.get("vehicletrack") or columns.get("track") or columns.get("trackid")
        plate_col = columns.get("trueplatetext") or columns.get("trueplate") or columns.get("platetext")
        if not video_col or not track_col or not plate_col:
            raise ValueError(
                "CSV headers must identify video, vehicle/track, and true plate text."
            )
        rows = []
        for row in reader:
            rows.append(
                {
                    "video": str(row[video_col]).strip(),
                    "track": str(row[track_col]).strip(),
                    "plate": normalize(row[plate_col]),
                }
            )
    if not rows:
        raise ValueError("Ground-truth CSV contains no data rows.")
    return rows


def create_degraded_copy(source: Path, destination: Path) -> None:
    """Create a deterministic local blur/noise/dark/downscale test copy."""
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Unable to read input video: {source}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    destination.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise OSError(f"Unable to create degraded video: {destination}")
    rng = np.random.default_rng(42)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            small = cv2.resize(
                frame,
                (max(1, width // 2), max(1, height // 2)),
                interpolation=cv2.INTER_AREA,
            )
            degraded = cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)
            degraded = cv2.GaussianBlur(degraded, (5, 5), 0)
            noise = rng.normal(0.0, 10.0, degraded.shape)
            degraded = np.clip(degraded.astype(np.float32) * 0.6 + noise, 0, 255).astype(
                np.uint8
            )
            writer.write(degraded)
    finally:
        capture.release()
        writer.release()


def run_mode(
    video_path: Path,
    output_dir: Path,
    enhanced: bool,
    frame_skip: int,
    confidence: float,
) -> dict[int, dict[str, Any]]:
    result = process_video(
        input_path=video_path,
        output_dir=output_dir,
        output_prefix=f"{video_path.stem}_{'enhanced' if enhanced else 'baseline'}",
        frame_skip=frame_skip,
        conf=confidence,
        automatic_enhancement=enhanced,
    )
    return {
        int(item["track_id"]): item
        for item in result.get("objects", [])
        if item.get("track_id") is not None
    }


def summarize(rows: list[dict[str, str]], predictions: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    exact_matches = 0
    total_cer = 0.0
    needs_review = 0
    unable = 0
    for row in rows:
        result = predictions.get((row["video"], row["track"]), {})
        predicted = normalize(result.get("plate_text"))
        status = result.get("plate_status") or ("Needs review" if predicted else "Unable to recognize")
        exact_matches += predicted == row["plate"]
        total_cer += character_error_rate(row["plate"], predicted)
        needs_review += status == "Needs review"
        unable += status == "Unable to recognize" or not predicted
    count = len(rows)
    return {
        "samples": count,
        "exact_match_rate_percent": round(100.0 * exact_matches / count, 2),
        "character_error_rate_percent": round(100.0 * total_cer / count, 2),
        "needs_review_percent": round(100.0 * needs_review / count, 2),
        "unable_to_recognize_percent": round(100.0 * unable / count, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, required=True, help="Folder containing test videos.")
    parser.add_argument("--ground-truth", type=Path, required=True, help="CSV with video, vehicle/track, true plate text.")
    parser.add_argument("--frame-skip", type=int, default=1)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--create-degraded-copies", action="store_true")
    parser.add_argument("--degraded-dir", type=Path, help="Output folder for generated degraded copies.")
    parser.add_argument("--output", type=Path, help="Optional JSON report path.")
    args = parser.parse_args()

    try:
        ground_truth = load_ground_truth(args.ground_truth)
        video_files = {
            path.name: path
            for path in args.videos.iterdir()
            if path.is_file() and path.suffix.lower() in {".mp4", ".avi", ".mov"}
        }
        video_by_name: dict[str, Path] = {}
        for name in {row["video"] for row in ground_truth}:
            source = video_files.get(name)
            if source is None:
                raise FileNotFoundError(f"Ground-truth video '{name}' was not found in {args.videos}.")
            if args.create_degraded_copies:
                if args.degraded_dir is None:
                    raise ValueError("--degraded-dir is required with --create-degraded-copies.")
                degraded_path = args.degraded_dir / f"{source.stem}_degraded.mp4"
                create_degraded_copy(source, degraded_path)
                source = degraded_path
            video_by_name[name] = source

        baseline: dict[tuple[str, str], dict[str, Any]] = {}
        enhanced: dict[tuple[str, str], dict[str, Any]] = {}
        with tempfile.TemporaryDirectory(prefix="plate_recovery_eval_") as temp:
            output_root = Path(temp)
            for name, video_path in video_by_name.items():
                baseline_tracks = run_mode(
                    video_path, output_root / "baseline", False, args.frame_skip, args.confidence
                )
                enhanced_tracks = run_mode(
                    video_path, output_root / "enhanced", True, args.frame_skip, args.confidence
                )
                for track_id, prediction in baseline_tracks.items():
                    baseline[(name, str(track_id))] = prediction
                for track_id, prediction in enhanced_tracks.items():
                    enhanced[(name, str(track_id))] = prediction

        report = {
            "baseline": summarize(ground_truth, baseline),
            "enhanced": summarize(ground_truth, enhanced),
            "note": "Metrics are measured only on the supplied videos and ground truth.",
        }
        print(json.dumps(report, indent=2))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

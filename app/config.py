"""Shared configuration, target COCO classes, and processing limits."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs"
STORAGE_DIR = BASE_DIR / "storage"
UPLOAD_DIR = STORAGE_DIR / "uploads"
JOB_OUTPUT_DIR = STORAGE_DIR / "jobs"

# PostgreSQL configuration (local or cloud via .env)
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/object_tracking_db",
)
PG_JOBS_TABLE = os.getenv("PG_JOBS_TABLE", "jobs")
PG_ZONES_TABLE = os.getenv("PG_ZONES_TABLE", "zones")
PG_TRACKED_OBJECTS_TABLE = os.getenv("PG_TRACKED_OBJECTS_TABLE", "tracked_objects")
PG_PLATE_READINGS_TABLE = os.getenv("PG_PLATE_READINGS_TABLE", "plate_readings")
PG_PLATE_DETECTIONS_TABLE = os.getenv("PG_PLATE_DETECTIONS_TABLE", "plate_detections")
PG_CONNECT_TIMEOUT_SEC = int(os.getenv("PG_CONNECT_TIMEOUT_SEC", "2"))

# ANPR (Automatic Number Plate Recognition) configuration
PLATE_MODEL_PATH = os.getenv("PLATE_MODEL_PATH", "").strip() or str(
    BASE_DIR / "models" / "license_plate_yolov8n.pt"
)
ANPR_OCR_ENGINE = os.getenv("ANPR_OCR_ENGINE", "easyocr").strip().lower()
ANPR_PLATE_CONFIDENCE = float(os.getenv("ANPR_PLATE_CONFIDENCE", "0.25"))
ANPR_FRAME_INTERVAL = max(1, int(os.getenv("ANPR_FRAME_INTERVAL", "3")))
ANPR_MIN_CROP_WIDTH = int(os.getenv("ANPR_MIN_CROP_WIDTH", "32"))
ANPR_MIN_CROP_HEIGHT = int(os.getenv("ANPR_MIN_CROP_HEIGHT", "12"))
ANPR_MIN_CROP_AREA = int(os.getenv("ANPR_MIN_CROP_AREA", "450"))
ANPR_BLUR_THRESHOLD = float(os.getenv("ANPR_BLUR_THRESHOLD", "45.0"))
ANPR_LOW_CONFIDENCE_THRESHOLD = float(os.getenv("ANPR_LOW_CONFIDENCE_THRESHOLD", "0.60"))
PIXELS_PER_METER = float(os.getenv("PIXELS_PER_METER", "20.0"))

# Local low-quality video recovery
VIDEO_QUALITY_SAMPLE_FPS = max(0.5, float(os.getenv("VIDEO_QUALITY_SAMPLE_FPS", "2.0")))
QUALITY_BLUR_THRESHOLD = float(os.getenv("QUALITY_BLUR_THRESHOLD", "80.0"))
QUALITY_LOW_LIGHT_THRESHOLD = float(os.getenv("QUALITY_LOW_LIGHT_THRESHOLD", "65.0"))
QUALITY_OVEREXPOSURE_THRESHOLD = float(os.getenv("QUALITY_OVEREXPOSURE_THRESHOLD", "0.12"))
QUALITY_NOISE_THRESHOLD = float(os.getenv("QUALITY_NOISE_THRESHOLD", "14.0"))
QUALITY_MOTION_DIRECTION_THRESHOLD = float(os.getenv("QUALITY_MOTION_DIRECTION_THRESHOLD", "5.0"))
PLATE_AUTO_ENHANCE_DEFAULT = os.getenv("PLATE_AUTO_ENHANCE_DEFAULT", "true").strip().lower() in {
    "1", "true", "yes", "on"
}
PLATE_TOP_CROPS_PER_TRACK = max(1, int(os.getenv("PLATE_TOP_CROPS_PER_TRACK", "8")))
PLATE_MIN_AGREEING_FRAMES = max(1, int(os.getenv("PLATE_MIN_AGREEING_FRAMES", "2")))
PLATE_ENHANCEMENT_CACHE_DIR = Path(
    os.getenv("PLATE_ENHANCEMENT_CACHE_DIR", str(STORAGE_DIR / "cache" / "enhanced"))
)
PLATE_RETENTION_DAYS = max(1, int(os.getenv("PLATE_RETENTION_DAYS", "30")))
PLATE_FORMAT_PATTERNS = tuple(
    pattern.strip()
    for pattern in os.getenv(
        "PLATE_FORMAT_PATTERNS",
        r"^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}$;^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$",
    ).split(";")
    if pattern.strip()
)

ANPR_VEHICLE_CLASSES = ("car", "motorcycle", "bus", "truck")

# Supported input video formats
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}

# CPU-friendly processing and upload limits
MAX_FRAME_WIDTH = 960
MAX_UPLOAD_SIZE_BYTES = 100 * 1024 * 1024  # 100 MB
MAX_VIDEO_DURATION_SECONDS = float(os.getenv("MAX_VIDEO_DURATION_SECONDS", "120.0"))

# Detection & tracking defaults
DEFAULT_MODEL_NAME = "yolov8n.pt"
DEFAULT_TRACKER = "botsort.yaml"
DEFAULT_CONFIDENCE = 0.25
DEFAULT_IMGSZ = 480
TRAIL_MAX_LENGTH = 30
STATIONARY_DISPLACEMENT_THRESHOLD_PX = 3.0  # Net displacement below this -> "Stationary"
DIRECTION_WINDOW_POINTS = 10                # Recent points window for instantaneous direction

# Target COCO class IDs and names
TARGET_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
}

TARGET_CLASS_IDS = list(TARGET_CLASSES.keys())

# High-level category grouping for summary counts
CLASS_TO_CATEGORY = {
    "person": "humans",
    "bicycle": "vehicles",
    "car": "vehicles",
    "motorcycle": "vehicles",
    "bus": "vehicles",
    "truck": "vehicles",
    "bird": "animals",
    "cat": "animals",
    "dog": "animals",
    "horse": "animals",
    "sheep": "animals",
    "cow": "animals",
}

CATEGORIES = ("humans", "vehicles", "animals")

<<<<<<< HEAD
# AI-Based Multi-Object Detection and Movement Tracking System

Modular Computer Vision + Full-Stack Python system built with **YOLOv8n**, **BoT-SORT**, **OpenCV**, **EasyOCR**, **NumPy**, **Matplotlib**, **FastAPI**, **PostgreSQL**, **ReportLab**, **imageio-ffmpeg**, **HTML/CSS/vanilla JS**, and **Chart.js**.

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Configure PostgreSQL in `.env` (see `.env.example`):
```env
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/object_tracking_db
PG_JOBS_TABLE=jobs
PG_CONNECT_TIMEOUT_SEC=2
```

## Stage 1: AI Engine (CLI)
```powershell
python main.py samples\person-bicycle-car-detection.mp4
```
Optional flags: `--output-dir outputs`, `--frame-skip 1`, `--conf 0.25`.

## Stage 2 & 3: Web App & Analytics Dashboard
```powershell
python run_web.py
```
Open `http://127.0.0.1:8000` in your browser.

### API Endpoints
- `GET /` — Web UI (Home, Upload, Results & Analytics Dashboard, History)
- `GET /api/health` — Server & PostgreSQL health check
- `POST /api/upload` — Upload and validate MP4/AVI/MOV (max 100 MB / 2 min)
- `POST /api/start/{job_id}` — Start background tracking (blocks duplicate runs)
- `GET /api/status/{job_id}` — Real-time progress % and status
- `GET /api/results/{job_id}` — Summary counts, video metadata, and tracked vehicles with ANPR plates
- `GET /api/results/{job_id}/plate-image/{track_id}` — Best cropped license plate thumbnail for a vehicle
- `GET /api/video/{job_id}` — Range-capable H.264 stream (`?download=1` for download)
- `GET /api/history` — Recent jobs from PostgreSQL (with graceful offline fallback)
- `GET /api/analytics/{job_id}` — Full post-processing analytics from saved tracking JSON
- `GET /api/analytics/{job_id}/plates` — Tracked vehicles and per-frame raw/cleaned plate readings
- `GET /api/analytics/{job_id}/report.csv` — Download CSV tracking & number plate report
- `GET /api/analytics/{job_id}/report.json` — Download structured JSON tracking & number plate report
- `GET /api/analytics/{job_id}/snapshot` — Resized clean frame snapshot
- `GET /api/analytics/{job_id}/heatmap` — Gaussian centroid heatmap overlay (`?download=1` for PNG download)
- `POST /api/analytics/{job_id}/entry-exit` — Debounced IN/OUT line-crossing calculation
- `DELETE /api/analytics/{job_id}/entry-exit` — Clear saved entry/exit counting line
- `GET /api/analytics/{job_id}/report.pdf` — Download multi-section PDF analytics report (includes zones, prediction & ANPR)
- `GET /api/analysis/{job_id}/frames` — Per-frame tracking data for video overlay & click-to-seek
- `GET /api/analysis/{job_id}/prediction` — Constant-velocity Kalman trajectory prediction (0.5–5s horizon, pixels)
- `GET /api/analysis/{job_id}/zones` — List saved polygon/rectangle/line zones
- `POST /api/analysis/{job_id}/zones` — Create a zone (coordinates saved in original video resolution)
- `PUT /api/analysis/{job_id}/zones/{zone_id}` — Update an existing zone
- `DELETE /api/analysis/{job_id}/zones/{zone_id}` — Delete a zone (`DELETE /api/analysis/{job_id}/zones` clears all)
- `POST /api/analysis/{job_id}/zones/import` — Import/replace zones from JSON
- `POST /api/analysis/{job_id}/zones/compute` — Compute entry/exit, occupancy, and dwell time stats
- `GET /api/analysis/{job_id}/zones/stats` — Retrieve computed zone statistics & timeline events

## Number Plate Detection (ANPR)

For every tracked motor vehicle (`car`, `motorcycle`, `bus`, `truck`), the pipeline can run Automatic Number Plate Recognition using a second YOLO plate-localization model inside vehicle crops, clear-frame selection scored by plate size (`ANPR_MIN_CROP_WIDTH`, `ANPR_MIN_CROP_HEIGHT`, `ANPR_MIN_CROP_AREA`), blur sharpness (Laplacian variance), and detector confidence, OpenCV crop preprocessing (upscale, grayscale, bilateral denoise, adaptive threshold), **EasyOCR** (swappable via `ANPR_OCR_ENGINE=easyocr|paddleocr`), Indian format validation (`^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}$` and BH series `^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$`) with position-aware OCR confusion correction (`0/O`, `1/I`, `8/B`, `5/S`), timestamped plate crop saving, front and rear plate view tracking (`front`, `rear`, `front+rear`), and multi-frame voting (`frequency x confidence`).

### 1. Where to Get a License Plate YOLO Model
The default `yolov8n.pt` COCO weights do not include a license plate class. Download or train a dedicated YOLO `.pt` model:
- **Roboflow Universe:** Search for `"license plate detection yolov8"` (e.g., *License Plate Recognition* datasets with exported YOLOv8 PyTorch weights or datasets).
- **Kaggle:** Search for `"indian license plate detection yolov8"` or `"vehicle number plate detection"` datasets/models.

### 2. How to Train Your Own Plate Detector
Export a labeled plate dataset in YOLOv8 format (`data.yaml`) from Roboflow Universe or Kaggle and run:
```powershell
yolo detect train model=yolov8n.pt data=path/to/plates/data.yaml imgsz=640 epochs=50 batch=16
```
Your trained weights will be saved at `runs/detect/train/weights/best.pt`.

### 3. Configuring `.env`
Point `PLATE_MODEL_PATH` to your `.pt` weights file (if unset or missing, vehicle tracking runs normally and plate detection is skipped):
```env
PLATE_MODEL_PATH=models/license_plate_detector.pt
ANPR_OCR_ENGINE=easyocr
ANPR_PLATE_CONFIDENCE=0.25
ANPR_FRAME_INTERVAL=3
ANPR_LOW_CONFIDENCE_THRESHOLD=0.60
```

### 4. Accuracy & Known Limitations
OCR accuracy depends heavily on source video resolution, plate pixel size, lighting, and camera angle:
- **Small / distant plates:** Plates smaller than `32x12` px after resizing are skipped because characters lack sufficient pixels for reliable OCR. Use higher-resolution input when plate reading is critical.
- **Motion blur:** Fast-moving vehicles cause smearing; blurry plate crops (low Laplacian variance) are automatically skipped.
- **Night & glare video:** Low light, headlight glare, and IR reflection reduce contrast and cause character misreads.
- **Angled / skewed plates:** Steep perspective angles or partially occluded plates degrade character segmentation.
- **Low-confidence reads:** Plates below `ANPR_LOW_CONFIDENCE_THRESHOLD` or failing Indian format validation are flagged as **uncertain** in the UI and reports rather than presented as verified.
=======
# Project1
>>>>>>> 611825f6ba4a6bbe19bcb10584168ea242aacfb5

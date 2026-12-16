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
- `GET /api/results/{job_id}` — Summary counts, video metadata, and tracked objects
- `GET /api/results/{job_id}/plate-image/{track_id}` — Best cropped license plate thumbnail for a vehicle
- `GET /api/results/{job_id}/plate-detections/{plate_id}/crop` — Latest saved crop for a stable Plate ID
- `GET /api/video/{job_id}` — Range-capable H.264 stream (`?download=1` for download)
- `GET /api/history` — Recent jobs from PostgreSQL (with graceful offline fallback)
- `GET /api/analytics/{job_id}` — Full post-processing analytics from saved tracking JSON
- `GET /api/analytics/{job_id}/plates` — Vehicles, detector-only plate observations, and legacy OCR readings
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

## Number Plate Detection

The pipeline runs a dedicated YOLOv8n plate detector on crops from the OpenCV frames already used by YOLO + BoT-SORT. It samples vehicles using `ANPR_FRAME_INTERVAL`, runs plate inference on CPU at 320px, tracks detections with sequential Plate IDs scoped to each video job, and records the associated vehicle track, frame, timestamp, confidence, bounding box, and saved crop. Cars and motorcycles are included. Plate IDs are a separate namespace from human and vehicle track IDs.

The bundled `models/license_plate_yolov8n.pt` checkpoint is a general license-plate detector published by [Koushim on Hugging Face](https://huggingface.co/Koushim/yolov8-license-plate-detection/tree/9aaa5cd490abe0c165882ba87f4f62658ab54d01) under the MIT license (see [the bundled notice](./models/LICENSE.Koushim.txt)). Its SHA-256 is `2D95861825BB4184404344C9CF809F40FD31DBA785FE54E8BA5B9A3583789822`. It is not documented as India-trained, so Indian-specific accuracy is not claimed. Set `PLATE_MODEL_PATH` in `.env` to use another compatible YOLO plate model. If the configured model is unavailable, existing vehicle tracking continues and the processing summary reports plate detection as unavailable.

OCR and registration-number reading are enabled by the default ANPR processor. Set `ANPR_OCR_ENGINE=easyocr` in `.env` (the default) or use the supported PaddleOCR adapter. Vehicle speed in the dashboard and overlays is an approximate estimate based on tracked pixel movement and `PIXELS_PER_METER` (default `20.0`), not calibrated real-world speed enforcement data.
=======
# Project1
>>>>>>> 611825f6ba4a6bbe19bcb10584168ea242aacfb5

# AI Low-Quality Video Recovery

The recovery flow samples uploaded videos locally, saves a quality report, and
optionally creates adaptive plate-crop variants for OCR. The untouched original
crop is always retained and included as an OCR candidate. Plate text is selected
from observed OCR candidates; temporal voting does not synthesize a new plate
string. Low-confidence, invalid, or insufficiently repeated readings remain
marked for review.

## Setup

1. Copy `.env.example` to `.env` and set `DATABASE_URL` if PostgreSQL is not
   available at its local default.
2. The bundled plate detector is `models/license_plate_yolov8n.pt`. If it is
   missing, put the YOLO license-plate weights file at that exact path or set
   `PLATE_MODEL_PATH` to its local path. No model download URL is provided.
3. Install the existing dependencies with
   `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.
   This feature adds no Python dependencies.
4. Run `.\.venv\Scripts\python.exe run_web.py`. The existing repository
   initialization applies the new idempotent PostgreSQL tables/columns at
   startup; there is no separate migration command.

All video, crop, OCR, and cache processing stays on this machine. PostgreSQL
stores job metadata and plate artifacts when available; local JSON job
artifacts remain the fallback. Deleting a job removes its source, job crops,
readings, database rows, and unshared enhancement cache files. Expired cache
files are pruned on application startup.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `MAX_VIDEO_DURATION_SECONDS` | `120` | Maximum accepted input duration. |
| `VIDEO_QUALITY_SAMPLE_FPS` | `2.0` | Quality-analysis sample rate. |
| `QUALITY_BLUR_THRESHOLD` | `80.0` | Laplacian variance below which a frame is considered blurry. |
| `QUALITY_LOW_LIGHT_THRESHOLD` | `65.0` | Mean brightness below which a frame is considered low-light. |
| `QUALITY_OVEREXPOSURE_THRESHOLD` | `0.12` | Fraction of bright clipped pixels considered overexposed. |
| `QUALITY_NOISE_THRESHOLD` | `14.0` | Robust high-frequency noise threshold. |
| `QUALITY_MOTION_DIRECTION_THRESHOLD` | `5.0` | Directional gradient threshold used with blur to flag motion blur. |
| `PLATE_AUTO_ENHANCE_DEFAULT` | `true` | Default state of adaptive plate-crop enhancement. |
| `PLATE_TOP_CROPS_PER_TRACK` | `8` | Maximum selected plate crops per track. |
| `PLATE_MIN_AGREEING_FRAMES` | `2` | Distinct frames required for a high-confidence vote. |
| `PLATE_ENHANCEMENT_CACHE_DIR` | `storage/cache/enhanced` | Local cache for generated crop variants. |
| `PLATE_RETENTION_DAYS` | `30` | Age after which cached variants are pruned. |
| `PLATE_FORMAT_PATTERNS` | Indian standard and BH patterns | Semicolon-separated regular expressions. |

## Evaluation

Prepare a CSV with `video,vehicle/track,true plate text` columns. The video
column must match a filename in the video folder, and vehicle/track must be the
numeric tracker ID. Run both baseline OCR (original crops only) and enhanced
OCR locally:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_plate_recovery.py `
  --videos C:\path\to\test-videos `
  --ground-truth C:\path\to\ground_truth.csv `
  --output C:\path\to\recovery-metrics.json
```

To generate deterministic degraded copies (downscaling, blur, noise, and
darkening) and evaluate those instead:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_plate_recovery.py `
  --videos C:\path\to\clear-videos `
  --ground-truth C:\path\to\ground_truth.csv `
  --create-degraded-copies `
  --degraded-dir C:\path\to\degraded-videos
```

The report includes exact-match rate, character error rate, Needs review rate,
and Unable to recognize rate for each mode. Results describe only the supplied
videos and ground truth; no accuracy claim is made in advance.

## Current limitations

- Enhancement is local OpenCV (LAB CLAHE, denoising, mild sharpening, gamma
  correction, and cubic upscaling). Real-ESRGAN inference is not integrated;
  the repository contains no Real-ESRGAN weights. No external weights are
  downloaded.
- Full enhanced-video rendering and explicit cross-track ID-switch merging are
  not implemented. Existing tracker IDs are preserved and plate voting is
  currently scoped to each tracker ID.
- Severe blur, very small plates, night glare, occlusion, or poor plate-model
  detections can still cause missing or incorrect OCR. AI-assisted variants may
  introduce artifacts; verify the untouched original crop.

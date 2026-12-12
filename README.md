# Aerial Guardian

[![CI](https://github.com/RoushanRaj-cmd/Aerial-Guardian/actions/workflows/ci.yml/badge.svg)](https://github.com/RoushanRaj-cmd/Aerial-Guardian/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Edge-oriented multi-object tracking (MOT) pipeline built for high-altitude UAV video streams (VisDrone). Engineered specifically for CPU-only hardware where standard full-frame neural detectors fail on 10–15 px targets, drone pan/rotation breaks tracker associations, and per-frame inference collapses below 1 FPS.

Sample tracked output videos: [Google Drive](https://drive.google.com/drive/folders/1HvsfIYDQLJFm8PuLxsavAKMFKYiBnaUD?usp=sharing)

---

## System Architecture

```mermaid
flowchart TB
    IN["1. Raw UAV Frame Sequence<br/>(VisDrone JPG Frames)"] --> RESIZE["2. 720p Normalization<br/>Resize to 1280 x 720"]

    RESIZE --> CMC["3. Camera Motion Compensation<br/>OpenCV Keypoints + Homography"]
    RESIZE --> GATE{"4. Frame Stride Gate<br/>idx % 4 == 0 ?"}

    GATE -->|Yes - Inference Frame| SAHI["5a. SAHI 4-Tile Slicer<br/>4 x 640x640 Patches"]
    SAHI --> YOLO["YOLOv11n ONNX / OpenVINO<br/>(~6 MB Edge Runtime)"]
    YOLO --> FILTER["Class Filter<br/>Person & Vehicle IDs"]

    GATE -->|No - Skipped Frame| SKIP["5b. Bypass Detector<br/>Kalman Extrapolation"]

    FILTER --> TRACK["6. Norfair Kalman Tracker<br/>Mean Euclidean Association"]
    SKIP --> TRACK
    CMC --> TRACK

    TRACK --> TELEM["7. Telemetry & Overlay<br/>Speed px/s + Thermal Heatmap"]
    TELEM --> OUT["8. Annotated MP4 Video"]
```

---

## Step-by-Step Pipeline Walkthrough (From Scratch)

### Step 1 — Model Compilation for Edge CPUs (`src/aerial_guardian/export.py`)
Running raw PyTorch `.pt` weights on low-power CPUs incurs heavy Python/dispatch overhead. Before running inference, the pipeline compiles `yolo11n.pt` (~6 MB) at `imgsz=640` into C++ execution graphs:
- **ONNX (`yolo11n.onnx`)** via `onnxruntime` for cross-platform CPU execution.
- **OpenVINO IR (`yolo11n_openvino_model/`)** for Intel/AMD AVX vectorization.

### Step 2 — 720p Frame Normalization (`src/aerial_guardian/pipeline.py`)
Every incoming frame is resized to **`1280 x 720`**. This exact resolution is deliberate:
- A `640 x 640` SAHI tile divides `1280` into exactly **2 columns** (`2 * 640 = 1280`) and covers `720` in **2 rows** with zero redundant border overlap (`overlap_ratio = 0.0`).
- Result: **exactly 4 inference patches per keyframe** instead of 9–12 overlapping patches on raw 1080p/4K video, preserving 10–15 px pedestrians and cars without multiplying CPU cost.

### Step 3 — Homography Ego-Motion Compensation (CMC)
UAVs constantly pitch, yaw, pan, and zoom. Without compensating for camera drift, stationary cars appear to move across pixel space, triggering tracker ID switches and smeared trajectory tails.
- On **every frame** (both inference and skipped frames), `MotionEstimator` with `HomographyTransformationGetter` detects up to `500` background features (`min_distance=15`) and estimates a frame-to-frame projective homography `H`.
- Passing `coord_transformations` into Norfair transforms prior track estimates into the new frame's coordinate system before matching or extrapolating.

### Step 4 — Interleaved SAHI Detection (`src/aerial_guardian/detector.py`)
- **On keyframes (`idx % inference_interval == 0`, default every 4th frame):**
  1. `get_sliced_prediction()` slices the 720p frame into 4 `640 x 640` patches and runs YOLOv11n (`confidence_threshold=0.45`).
  2. `extract_filtered_detections()` retains only aerial surveillance classes (`0: person`, `1: bicycle`, `2: car`, `3: motorcycle`, `5: bus`, `7: truck`), discarding irrelevant COCO labels.
  3. `sahi_to_norfair()` converts each bounding box `(x1, y1, x2, y2)` into its center point `(cx, cy)` for Norfair tracking while attaching original box dimensions inside `Detection.data` so box proportions remain consistent across frames.

### Step 5 — Kalman Interpolation & Hit-Counter Preservation
- **On skipped frames (`idx % 4 != 0`):**
  1. YOLO inference is bypassed completely (`detections=[]`), and Norfair advances each active object's position using its constant-velocity Kalman filter combined with the Step 3 homography transform.
  2. Normally, Norfair decrements `obj.hit_counter` by 1 on every frame without a detection, which would prematurely kill valid tracks during a 3-frame skip window. To prevent this, the loop increments `obj.hit_counter += 1` on skipped frames ("artificial life support"), keeping tracks stable while achieving **>120 FPS** on interpolated frames.

### Step 6 — Speed Estimation & Glitch-Jump Guard (`src/aerial_guardian/analytics.py`)
- `TrajectoryAnalytics` stores the last `15` ego-motion-stabilized centers per `track_id`.
- Per-frame pixel displacement $\Delta d = \sqrt{\Delta x^2 + \Delta y^2}$ is converted into physical pixel speed `speed_px_per_sec = delta_d * fps`.
- If a single-frame jump exceeds `150 px/frame` (indicating an occlusion snap or ID switch), the trajectory tail is cleared automatically so visual artifacts never streak across the frame.

### Step 7 — Decaying Traffic Density Heatmap (`src/aerial_guardian/analytics.py`)
- `TrafficHeatmap` maintains a `720 x 1280` `float32` accumulation buffer.
- Each active tracked object stamps a filled disk (`radius=12`, intensity `255.0`) at its center.
- After every frame, the entire buffer cools exponentially (`layer *= 0.80`), is clipped to `uint8`, mapped through `cv2.COLORMAP_JET`, and alpha-blended (`alpha=0.40`) only onto non-zero pixels so clear background roads stay crisp.

### Step 8 — Headless Video Encoding & Telemetry HUD
- Frames are annotated with bounding boxes, `ID | px/s` labels, trajectory polylines, live FPS, and written via `cv2.VideoWriter` (`mp4v`) to `output_videos/sahi_output_<sequence>.mp4`.
- Runs **headless by default** (`headless=True`) so it works safely inside Docker containers and remote servers; pass `--display` on a desktop to open a live OpenCV preview window.

---

## Measured Configuration & Performance

| Parameter | Value |
|---|---|
| Target Hardware | CPU-only edge device (Ryzen 3, 8 GB RAM) |
| Detector Footprint | Ultralytics YOLOv11 Nano (~6 MB) compiled to ONNX / OpenVINO |
| Normalized Frame Size | `1280 x 720` (4 non-overlapping `640 x 640` SAHI tiles) |
| Inference Stride | 1 detection pass every 4 frames (`--interval 4`) |
| Interpolated Frame Speed | >120 FPS on non-inference frames |
| Tracker Settings | Norfair `mean_euclidean`, `distance_threshold=85`, `hit_counter_max=30` |
| Tracked Classes | Person (0), Bicycle (1), Car (2), Motorcycle (3), Bus (5), Truck (7) |

---

## Project Structure

```text
.
├── src/aerial_guardian/
│   ├── analytics.py      # TrajectoryAnalytics (speed + jump guard) & TrafficHeatmap
│   ├── cli.py            # `aerial-guardian` CLI (`export` and `run` subcommands)
│   ├── config.py         # Validated PipelineConfig dataclass
│   ├── detector.py       # SAHI model loader, class filter & Norfair adapter
│   ├── export.py         # YOLOv11 -> ONNX / OpenVINO export helper
│   └── pipeline.py       # End-to-end interleaved tracking & video rendering loop
├── tests/                # Unit tests for config, filtering, kinematics, heatmap & CLI
├── export_model.py       # Thin wrapper -> `aerial-guardian export`
├── sahi_pipeline.py      # Thin wrapper -> `aerial-guardian run`
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

---

## Quickstart (From Scratch)

### Option A — Local Python Environment

```bash
# 1. Clone and install
git clone https://github.com/RoushanRaj-cmd/Aerial-Guardian.git
cd Aerial-Guardian
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. Export YOLOv11n weights to ONNX and OpenVINO (auto-downloads yolo11n.pt)
aerial-guardian export --formats onnx openvino --output-dir models

# 3. Download VisDrone2019-MOT-val frame sequences
pip install gdown
gdown 1rqnKe9IgU_crMaxRoel9_nuUsMEBBVQu
unzip VisDrone2019-MOT-val.zip

# 4. Run tracking (headless by default; add --display for live desktop window)
aerial-guardian run \
  --input-dir VisDrone2019-MOT-val/sequences \
  --output-dir output_videos \
  --model models/yolo11n.onnx \
  --interval 4 \
  --conf 0.45
```

### Option B — Docker

```bash
docker compose run --rm aerial-guardian export --formats onnx --output-dir models
docker compose up --build
```

## CLI Reference

| Command | Key Flags |
|---|---|
| `aerial-guardian export` | `--weights yolo11n.pt`, `--formats onnx openvino`, `--imgsz 640`, `--output-dir models` |
| `aerial-guardian run` | `--input-dir`, `--output-dir`, `--model`, `--interval 4`, `--conf 0.45`, `--device cpu`, `--display` |

## Testing & Linting

```bash
ruff check src tests export_model.py sahi_pipeline.py
pytest -v
```

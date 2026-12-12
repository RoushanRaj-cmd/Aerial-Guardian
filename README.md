# Aerial Guardian

[![CI](https://github.com/RoushanRaj-cmd/Aerial-Guardian/actions/workflows/ci.yml/badge.svg)](https://github.com/RoushanRaj-cmd/Aerial-Guardian/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Edge-oriented multi-object tracking (MOT) pipeline built for high-altitude UAV video streams (VisDrone). Addresses three coupled failure modes on airborne platforms: 10–15 px targets lost under naive downscaling, severe camera pan/rotation (ego-motion), and CPU-only inference budgets.

Sample tracked output videos: [Google Drive](https://drive.google.com/drive/folders/1HvsfIYDQLJFm8PuLxsavAKMFKYiBnaUD?usp=sharing)

## Architecture

```mermaid
flowchart LR
    F["720p UAV Frame"] --> S["SAHI Slicer\n4 x 640x640 Patches"]
    F --> CMC["Homography MotionEstimator\n(Camera Ego-Motion)"]
    S -->|Every 4th Frame| Y["YOLOv11n ONNX / OpenVINO\n(~6 MB Footprint)"]
    Y --> T["Norfair Kalman Tracker"]
    CMC --> T
    F -->|Skipped Frames| T
    T --> H["Decaying Traffic Heatmap\n& Speed Estimator (px/s)"]
    H --> OUT["Annotated MP4 Output"]
```

## Engineering Notes

- **4-Patch SAHI Tiling:** Resizing inputs to `1280x720` allows `640x640` non-overlapping SAHI slices to cover the frame in exactly four tiles without redundant border overlap, preserving small pedestrian and vehicle features.
- **Interleaved Inference + Kalman Extrapolation:** Running full SAHI detection on every frame on a Ryzen 3 CPU drops throughput below 1 FPS. Running detection every 4th frame and propagating tracks with Norfair's Kalman filter (offsetting the missed-frame `hit_counter` decay on non-inference frames) reaches >120 FPS on interpolated frames.
- **Homography Ego-Motion Compensation:** OpenCV keypoint homography (`HomographyTransformationGetter`) anchors track predictions against camera pan, tilt, and zoom so static vehicles do not drift or trigger ID switches.
- **Telemetry Overlay:** Computes ego-motion-isolated target speed (`px/s`), resets glitch jumps (>150 px/frame), and maintains an exponentially decaying density heatmap (`decay = 0.80`).

## Measured Setup & Metrics

| Parameter | Value |
|---|---|
| Target Hardware | CPU-only edge host (Ryzen 3, 8 GB RAM) |
| Detector | Ultralytics YOLOv11 Nano (~6 MB) compiled to ONNX / OpenVINO |
| Base Resolution | `1280x720` (4 non-overlapping `640x640` SAHI tiles) |
| Inference Stride | 1 detection per 4 frames |
| Non-Inference Frame Speed | >120 FPS (Kalman interpolation) |
| Tracked Classes | Person, Bicycle, Car, Motorcycle, Bus, Truck |

## Project Structure

```text
.
├── src/aerial_guardian/
│   ├── analytics.py      # Trajectory speed estimation & decaying heatmap
│   ├── cli.py            # `aerial-guardian` CLI (export & run subcommands)
│   ├── config.py         # Typed PipelineConfig dataclass
│   ├── detector.py       # SAHI model loader & Norfair detection adapter
│   ├── export.py         # YOLOv11 -> ONNX / OpenVINO compiler
│   └── pipeline.py       # Interleaved tracking & video annotation loop
├── tests/                # Unit tests for analytics, filtering, config, CLI
├── export_model.py       # Convenience wrapper -> `aerial-guardian export`
├── sahi_pipeline.py      # Convenience wrapper -> `aerial-guardian run`
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

## Quickstart

### Local

```bash
pip install -e ".[dev]"

# 1. Export YOLOv11n weights to ONNX and OpenVINO (downloads yolo11n.pt automatically)
aerial-guardian export --formats onnx openvino --output-dir models

# 2. Download VisDrone2019-MOT-val sequences
pip install gdown
gdown 1rqnKe9IgU_crMaxRoel9_nuUsMEBBVQu
unzip VisDrone2019-MOT-val.zip

# 3. Run tracking (headless by default; pass --display for a live window)
aerial-guardian run \
  --input-dir VisDrone2019-MOT-val/sequences \
  --output-dir output_videos \
  --model models/yolo11n.onnx \
  --interval 4
```

### Docker

```bash
docker compose run --rm aerial-guardian export --formats onnx --output-dir models
docker compose up --build
```

## Testing & Linting

```bash
ruff check src tests
pytest -v
```

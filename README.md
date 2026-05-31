# 🚦 Urban Traffic Anomaly Detection

> **Production-grade dashcam footage analysis pipeline**  
> YOLOv8 · DeepSORT · Isolation Forest · Streamlit · Plotly

---

## 📋 Table of Contents

- [Overview](#overview)
- [Detected Anomalies](#detected-anomalies)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [CLI Reference](#cli-reference)
- [Dashboard](#dashboard)
- [Configuration](#configuration)
- [Pipeline Internals](#pipeline-internals)
- [Optimization Guide](#optimization-guide)
- [Deployment](#deployment)
- [Testing](#testing)

---

## Overview

This system detects anomalous traffic events in dashcam footage using a **dual-layer detection engine**:

| Layer | Method | Strength |
|-------|--------|----------|
| Rule-Based | Domain thresholds | Zero training data; interpretable; real-time |
| ML-Based | Isolation Forest | Catches unknown patterns; statistical; post-processing |

---

## Detected Anomalies

| Anomaly | Detection Method | Description |
|---------|-----------------|-------------|
| 🔴 Wrong-way driving | Rule + IF | Object moving >150° from dominant traffic flow |
| 🟠 Sudden stopping | Rule + IF | Deceleration > 20 km/h within 5 frames |
| 🟡 Abnormal speed | Rule + IF | Speed > 120 km/h OR <2 km/h for vehicles |
| 🟣 Crowd gathering | Rule + IF | ≥8 persons within 150px radius |
| 🔵 Lane deviation | Rule + IF | Lateral drift > 60px from own trajectory |
| ⚪ Statistical anomaly | IF only | Multivariate outlier not matching known patterns |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   INFERENCE PIPELINE                         │
│                                                             │
│  VideoReader ──► YOLOv8 ──► DeepSORT ──► FeatureExtractor  │
│       │           (detect)   (track)      (speed, dir, etc) │
│       │                                          │           │
│       │                               AnomalyDetector       │
│       │                               ┌──────────┴────────┐ │
│       │                               │   Rule-Based      │ │
│       │                               │   (per-frame)     │ │
│       │                               └───────────────────┘ │
│       ▼                                          │           │
│  FrameAnnotator ◄────────────────────────────────┘           │
│       │                                                      │
│  VideoWriter                                                 │
└─────────────────────────────────────────────────────────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
     POST-PROCESSING:   CSV Export      Model Save
     Isolation Forest   (tracks +       (.pkl)
     fit() + predict()   anomalies)
              │
              ▼
     Streamlit Dashboard
     (Plotly charts, heatmaps,
      timeline, speed graphs)
```

---

## Project Structure

```
urban_traffic_anomaly/
├── config/
│   └── config.yaml              ← All hyperparameters & thresholds
├── data/
│   ├── raw/                     ← Input dashcam videos
│   └── processed/               ← Intermediate processed data
├── models/
│   ├── pretrained/              ← YOLOv8 .pt weights
│   └── custom/                  ← Trained Isolation Forest models
├── outputs/
│   ├── videos/                  ← Annotated output videos
│   ├── csv/                     ← tracks.csv + anomalies.csv
│   ├── plots/                   ← Exported chart images
│   └── reports/                 ← Summary reports
├── scripts/
│   └── generate_demo_video.py   ← Synthetic test video generator
├── src/
│   ├── detection/
│   │   └── yolo_detector.py     ← YOLOv8 wrapper
│   ├── tracking/
│   │   └── deepsort_tracker.py  ← DeepSORT wrapper + trajectory history
│   ├── features/
│   │   └── feature_extractor.py ← Speed, direction, density, curvature
│   ├── anomaly/
│   │   └── anomaly_detector.py  ← Rule-based + Isolation Forest
│   ├── utils/
│   │   ├── config_loader.py     ← YAML config management
│   │   ├── logger.py            ← Loguru console + file logging
│   │   └── video_utils.py       ← OpenCV VideoReader / VideoWriter
│   ├── visualization/
│   │   ├── frame_annotator.py   ← On-frame rendering (boxes, trails, HUD)
│   │   └── dashboard.py         ← Streamlit + Plotly dashboard
│   └── pipeline.py              ← Main orchestrator (Phase 1-4)
├── tests/
│   └── test_pipeline.py         ← 23 unit tests (100% pass rate)
├── main.py                      ← CLI entry point (Click)
├── setup.py                     ← Package install
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## Quick Start

### 1. Install

```bash
git clone https://github.com/yourname/urban_traffic_anomaly.git
cd urban_traffic_anomaly

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                # Install as editable package
```

### 2. Generate a demo video (no real footage needed)

```bash
python scripts/generate_demo_video.py --frames 500
# Creates: data/raw/demo_traffic.mp4
```

### 3. Run the pipeline

```bash
python main.py process --input data/raw/demo_traffic.mp4
# Outputs:
#   outputs/videos/demo_traffic_annotated.mp4
#   outputs/csv/demo_traffic_tracks.csv
#   outputs/csv/demo_traffic_anomalies.csv
#   models/custom/demo_traffic_model.pkl
```

### 4. Launch the dashboard

```bash
python main.py dashboard
# Open: http://localhost:8501
```

---

## CLI Reference

```
python main.py [COMMAND] [OPTIONS]

Commands:
  process    Process a dashcam video through the full pipeline
  dashboard  Launch the Streamlit analytics dashboard
  test       Run the unit test suite

process options:
  --input  / -i   PATH    Input video file            [required]
  --output / -o   PATH    Output annotated video      [auto-named]
  --config / -c   PATH    YAML config override        [config/config.yaml]
  --skip   / -s   INT     Skip every Nth frame        [0]
  --verbose / -v          Enable DEBUG logging

Examples:
  python main.py process -i dashcam.mp4
  python main.py process -i dashcam.mp4 --skip 1 --verbose
  python main.py dashboard --port 8502
  python main.py test --coverage
```

---

## Dashboard

The Streamlit dashboard provides 7 interactive charts:

| Chart | Description |
|-------|-------------|
| Anomaly Timeline | Frame-indexed scatter of all anomaly events |
| Speed Distribution | Histogram with anomaly speed threshold line |
| Anomaly Type Breakdown | Donut chart of event proportions |
| Track Heatmap | 2D density map of all object positions |
| Speed Over Time | Per-track speed line chart (top 10 tracks) |
| Severity by Type | Bar chart of average severity per anomaly type |
| Raw Data Tables | Filterable data tables + CSV download buttons |

### Dashboard modes

**Upload Video** — Upload a dashcam video and click "Run Pipeline" to process and display.  
**Load Existing Results** — Specify paths to existing `tracks.csv` and `anomalies.csv` files.

---

## Configuration

All parameters live in `config/config.yaml`. Key sections:

```yaml
detection:
  model_path: "yolov8n.pt"          # yolov8n/s/m/l/x for accuracy/speed tradeoff
  confidence_threshold: 0.40
  device: "cpu"                     # "cuda:0" for GPU

anomaly:
  thresholds:
    wrong_way:
      angle_deviation_deg: 150      # Lower = more sensitive
    abnormal_speed:
      max_speed_kmh: 120            # Raise for motorway footage
    crowd_gathering:
      density_threshold: 8          # Lower for pedestrian-heavy scenes

features:
  pixels_per_meter: 8.0             # Calibrate to your camera/scene
  fps: 25                           # Overridden by actual video FPS
```

---

## Pipeline Internals

### Feature Engineering

Per-track features computed each frame:

| Feature | Formula | Unit |
|---------|---------|------|
| `speed_smooth_kmh` | `||Δpos|| × fps × mpp × 3.6` (EMA smoothed) | km/h |
| `acceleration_kmh_s` | `Δspeed × fps` | km/h/s |
| `direction_smooth_deg` | `atan2(Δy, Δx)` over window (circular EMA) | degrees |
| `lateral_deviation_px` | Point-to-line distance from own trajectory | pixels |
| `local_density` | Count of objects within 150px radius | count |
| `curvature` | Menger curvature of last 3 positions | 1/px |

### Isolation Forest

- Trained **after all frames** using the full feature matrix
- `contamination=0.05` → assumes 5% of data is anomalous
- `RobustScaler` normalization (resistant to speed outliers)
- Anomaly score mapped to [0,1] severity

### Dominant Flow Detection

Traffic flow direction is estimated by circular mean of all direction observations
where `speed > 3 km/h`. Used as baseline for wrong-way detection.

---

## Optimization Guide

### Speed improvements

| Technique | Speedup | How |
|-----------|---------|-----|
| Use `yolov8n` | 2-4× | Smallest model; minimal accuracy loss |
| `--skip 1` flag | 2× | Process every other frame |
| GPU inference | 5-15× | Set `device: "cuda:0"` in config |
| Batch detection | 1.5-3× | Use `YOLODetector.batch_detect()` |
| Reduce `image_size` to 416 | 1.3× | Config: `image_size: 416` |

### Accuracy improvements

- Use `yolov8l` or `yolov8x` for dense scenes
- Lower `confidence_threshold` to 0.30 for distant objects
- Increase `min_track_length` to 15 for smoother feature estimates
- Tune `pixels_per_meter` for your specific camera + scene geometry
- Increase `n_estimators` in Isolation Forest for more stable scores

---

## Deployment

### Docker (recommended)

```bash
# Build
docker-compose build

# Start dashboard
docker-compose up dashboard

# Process a video
docker-compose run pipeline \
  python main.py process --input /app/data/raw/video.mp4
```

### Cloud deployment options

**AWS**: ECS Fargate (CPU) or EC2 with GPU for real-time  
**GCP**: Cloud Run for dashboard; Vertex AI for batch inference  
**Azure**: Container Instances for dashboard; AKS for scaled processing  

### Production checklist

- [ ] Set `device: "cuda:0"` in config for GPU server
- [ ] Calibrate `pixels_per_meter` for your camera/mounting position
- [ ] Set `contamination` in Isolation Forest based on expected anomaly rate
- [ ] Configure log rotation (`config.yaml → logging → rotation`)
- [ ] Mount `outputs/` to persistent storage (S3, GCS, Azure Blob)
- [ ] Set `PYTHONPATH=/app` in all deployment environments

---

## Testing

```bash
# Run all 23 unit tests
python main.py test

# With coverage report
python main.py test --coverage

# Direct pytest
python -m pytest tests/ -v

# Specific test class
python -m pytest tests/test_pipeline.py::TestAnomalyDetector -v
```

### Test coverage

| Module | Tests | Status |
|--------|-------|--------|
| `Detection` dataclass | 4 | ✅ |
| `Track` dataclass | 3 | ✅ |
| `FeatureExtractor` | 4 | ✅ |
| `AnomalyDetector` rules | 8 | ✅ |
| `AnomalyDetector` IF | 1 | ✅ |
| `AnomalyEvent` | 1 | ✅ |
| `ConfigLoader` | 3 | ✅ |
| **Total** | **23** | **100% pass** |

---

## License

MIT License. See `LICENSE` for details.

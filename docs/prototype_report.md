# SAFEGAP AI — Prototype Architecture, Test Results & Limitations

## 1. Overview
**SAFEGAP AI** (*Smart AI-Based Blind-Spot and Collision Risk Prediction System for Two-Wheelers and Pedestrians*) is an independent software prototype built for the **Road Safety Hackathon 2027** on a `₹0` laptop-only budget.

## 2. Pipeline Architecture
1. **Video / Webcam Input (`src/visualization/video_reader.py`):** Reads frames from prerecorded videos (`data/input_videos/`) or webcam (`0`) via OpenCV (`cv2`).
2. **Object Detection (`src/detection/detector.py`):** Detects `person`, `car`, `motorcycle`, `bus`, and `truck` using Ultralytics YOLO (`models/yolo26n.pt`) with automatic GPU (`cuda` / `"0"`) selection when available and `cpu` fallback.
3. **Multi-Object Tracking (`src/tracking/tracker.py`):** Assigns persistent track IDs across frames using ByteTrack (`bytetrack.yaml` + `lap`).
4. **Trajectory Analysis (`src/trajectory/analyzer.py`):** Tracks pixel-space positions, displacement, velocity, acceleration, relative velocity, and short-horizon projected paths.
5. **Conflict-Zone & Blind-Spot Analysis (`src/risk_analysis/conflict_zones.py`):** Checks current and predicted pixel positions against image-space polygons and pairwise pixel proximity.
6. **Collision-Risk Estimation (`src/risk_analysis/risk_estimator.py`):** Computes a heuristic pixel-space closing speed and Time-to-Collision (`TTC_px`) proxy and classifies risk into `GREEN`, `BLUE`, `YELLOW`, or `RED`.
7. **Alerts & Streamlit Dashboard (`src/visualization/alerts.py`, `app.py`):** Displays visual warning banners, optional cooldown-guarded Windows audio alerts, live metrics, and annotated frames.

## 3. Prototype Test Results (Stage 16)
- **Test Command:** `python tests\test_pipeline_smoke.py`
- **Input Source:** `webcam:0` (`640x480 @ 30.0 FPS`)
- **Execution Device:** `cpu`
- **Frames Processed:** `30` frames in `4.62s` (`6.49` average loop FPS)
- **Unique Track IDs Observed:** `[1]`
- **Risk Occurrences Across Frames:** `GREEN: 30`, `BLUE: 0`, `YELLOW: 0`, `RED: 0`
- **Sample Output Artifact:** `data/output_videos/stage16_last_frame.jpg`

*(Note: Additional testing on recorded road traffic clips with two-wheelers, cars, buses, trucks, and pedestrians is recommended before final submission to observe multi-object interactions and `BLUE`/`YELLOW`/`RED` transitions.)*

## 4. Critical Limitations & Safety Disclaimer
- **Uncalibrated Image-Space Prototype:** All positions, speeds, accelerations, distances, and TTC values are computed in **2D image (pixel) space**, not calibrated real-world meters or `m/s`.
- **No Real-World Collision Guarantee:** Because there is no camera calibration, ground-truth collision dataset, or real-world safety validation, this prototype **does not** provide reliable real-world collision prediction or guarantee road safety.
- **Perspective & Depth Ambiguity:** 2D pixel proximity and projected paths are affected by camera mounting height, tilt, lens distortion, occlusion, and monocular depth ambiguity.

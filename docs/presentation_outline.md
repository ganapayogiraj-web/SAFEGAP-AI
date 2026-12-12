# SAFEGAP AI — Hackathon Presentation Guide (Road Safety Hackathon 2027)

## Slide 1: Title & Core Premise
- **Project:** SAFEGAP AI — Smart AI-Based Blind-Spot and Collision Risk Prediction System for Two-Wheelers and Pedestrians
- **Format:** Solo student prototype built on a ₹0 laptop-only budget (Dell Alienware 16, Intel Core 7 240H, 16 GB RAM, NVIDIA RTX 5050 8 GB, Windows 11)
- **Spoken Key Point:** Focus on vulnerable road users—two-wheelers and pedestrians—using an accessible, modular computer-vision pipeline.

## Slide 2: The Road Safety Problem
- Two-wheelers and pedestrians face high exposure in dense traffic, intersections, and blind spots.
- High-cost sensor suites (multi-camera rigs, LiDAR, radar) are not always accessible during rapid prototyping or low-budget deployments.
- **Spoken Key Point:** SAFEGAP AI explores how a single camera feed and lightweight tracking + risk heuristics can flag potential conflicts visually in a prototype dashboard.

## Slide 3: System Architecture (End-to-End Pipeline)
1. **Input (`video_reader.py`):** Prerecorded road video or webcam (`0`) via OpenCV.
2. **Detection (`detector.py`):** Ultralytics YOLO (`yolo26n.pt`) filtering `person`, `car`, `motorcycle`, `bus`, and `truck`.
3. **Tracking (`tracker.py`):** ByteTrack (`bytetrack.yaml` + `lap`) for persistent track IDs across frames.
4. **Trajectory Analysis (`analyzer.py`):** Pixel position, displacement, velocity, acceleration, relative velocity, and short-horizon projected paths.
5. **Conflict Zones & Risk (`conflict_zones.py`, `risk_estimator.py`):** Image-space conflict/blind-spot polygons, pairwise pixel proximity, pixel-space closing speed & `TTC_px`, and `GREEN` / `BLUE` / `YELLOW` / `RED` levels.
6. **Dashboard & Alerts (`alerts.py`, `app.py`):** Streamlit UI, top risk banner, optional cooldown-guarded Windows beep alerts, and live tables.

## Slide 4: Motion & Risk Heuristics (Image Space)
- **Kinematics in Pixels:** Position `(u, v)`, displacement, velocity (`px/s`), acceleration (`px/s^2`), and relative velocity `v_A - v_B`.
- **Pixel TTC Proxy:** When two tracks approach in image space (`closing_speed > 0`), `TTC_px = distance_px / closing_speed_px_per_s` provides a rough relative time-to-close estimate.
- **Risk Tiers:** `GREEN` (baseline), `BLUE` (blind-spot/zone advisory), `YELLOW` (elevated conflict/TTC), `RED` (urgent prototype alert).

## Slide 5: Prototype Testing & Live Demo Flow
- **Smoke Test (`tests/test_pipeline_smoke.py`):** Verified 30 frames on `640x480` webcam input (`6.49` avg loop FPS on CPU, consistent Track ID `[1]`, `GREEN: 30`, output saved to `data/output_videos/stage16_last_frame.jpg`).
- **Demo Plan:** Launch `streamlit run app.py`, walk through sidebar controls, show live overlays/metrics/banner, and explain each module cleanly.

## Slide 6: Honest Limitations & Future Work
- **Limitations:** Uncalibrated 2D pixel space (not real-world meters or `m/s`), perspective/depth ambiguity, occlusion, and **no guarantee of real-world collision safety** without camera calibration, ground-truth data, and real-world validation.
- **Future Work:** Camera calibration / homography for ground-plane estimation, multi-vehicle/pedestrian traffic benchmark testing, threshold tuning, and hardware/edge profiling.

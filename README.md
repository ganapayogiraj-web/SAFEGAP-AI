# SAFEGAP AI
**Smart AI-Based Blind-Spot and Collision Risk Prediction System for Two-Wheelers and Pedestrians**

- **Competition:** Road Safety Hackathon 2027
- **Theme:** Two-Wheeler and Pedestrian Safety
- **Project Type:** Laptop-only software prototype (`₹0` budget)

## Planned Pipeline
1. Video / webcam input (`OpenCV`)
2. Object detection for motorcycles, cars, buses, trucks, and pedestrians (`Ultralytics YOLO`)
3. Multi-object tracking (`ByteTrack`)
4. Trajectory analysis and conflict-zone / blind-spot assessment (`NumPy`)
5. Risk level classification (`GREEN`, `BLUE`, `YELLOW`, `RED`) with visual and optional audio warnings
6. Interactive dashboard (`Streamlit`)

## Important Limitations
This is an early laptop-based software prototype. It **does not** provide reliable real-world collision prediction without proper camera calibration, suitable ground-truth data, and thorough validation. Measurements computed in image space (pixels) are affected by camera perspective, lens distortion, and depth ambiguity and must not be treated as calibrated real-world physical distances or speeds.

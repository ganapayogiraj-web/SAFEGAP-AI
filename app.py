"""Streamlit dashboard for the SAFEGAP AI prototype."""

from pathlib import Path
import sys
import time
import cv2
import numpy as np
import streamlit as st

# Ensure project root is importable when Streamlit runs app.py
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.risk_analysis.conflict_zones import (
    ConflictZoneDetector,
    default_zones_for_resolution,
    draw_conflict_zones,
)
from src.risk_analysis.risk_estimator import CollisionRiskEstimator, draw_risk_overlays
from src.tracking.tracker import ByteTrackRoadTracker, draw_tracks
from src.trajectory.analyzer import TrajectoryAnalyzer, draw_trajectories
from src.visualization.alerts import (
    AudioAlertPlayer,
    build_alert_summary,
    draw_warning_banner,
)
from src.visualization.video_reader import get_stream_info, open_capture


def list_input_videos(input_dir: Path) -> list[Path]:
    """Return sorted video files available in data/input_videos."""
    if not input_dir.exists():
        return []
    exts = {".mp4", ".avi", ".mov", ".mkv"}
    return sorted([p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])


def main() -> None:
    """Render the SAFEGAP AI Streamlit dashboard and run the frame pipeline."""
    st.set_page_config(page_title="SAFEGAP AI Dashboard", layout="wide")
    st.title("SAFEGAP AI — Blind-Spot & Collision Risk Prototype")
    st.caption(
        "Road Safety Hackathon 2027 | Two-Wheeler & Pedestrian Safety | Laptop-Only Image-Space Prototype"
    )

    with st.expander("Important Prototype Limitations (Read Before Interpreting Results)", expanded=False):
        st.write(
            "- This software is an uncalibrated **2D image-space (pixel) prototype** and **does not** provide "
            "reliable real-world collision prediction without camera calibration, ground-truth data, and validation.\n"
            "- Pixel distances, pixel speeds, and pixel-space Time-to-Collision (TTC) estimates are affected by "
            "camera perspective, depth ambiguity, and lens distortion—they are not calibrated real-world meters or m/s."
        )

    input_dir = PROJECT_ROOT / "data" / "input_videos"
    output_dir = PROJECT_ROOT / "data" / "output_videos"
    output_dir.mkdir(parents=True, exist_ok=True)
    videos = list_input_videos(input_dir)

    st.sidebar.header("Input & Pipeline Controls")
    source_mode = st.sidebar.radio(
        "Input Source",
        options=["Prerecorded Video", "Webcam (Index 0)"],
        index=0 if videos else 1,
    )

    selected_video: Path | None = None
    if source_mode == "Prerecorded Video":
        if videos:
            video_names = [v.name for v in videos]
            chosen_name = st.sidebar.selectbox("Select Video from data/input_videos", options=video_names)
            selected_video = input_dir / chosen_name
        else:
            st.sidebar.warning("No videos found in data/input_videos/. Add an .mp4/.avi/.mov/.mkv file or switch to Webcam.")

    conf_threshold = st.sidebar.slider("YOLO Confidence Threshold", min_value=0.15, max_value=0.85, value=0.35, step=0.05)
    max_frames = st.sidebar.number_input("Max Frames to Process (0 = all/until stop)", min_value=0, max_value=5000, value=150, step=10)
    show_zones = st.sidebar.checkbox("Show Conflict & Blind-Spot Zones", value=True)
    show_trajectories = st.sidebar.checkbox("Show Trajectories & Predictions", value=True)
    enable_audio = st.sidebar.checkbox("Enable Audio Alerts (Windows Beep)", value=False)
    audio_cooldown_s = st.sidebar.slider("Audio Cooldown (seconds)", min_value=0.5, max_value=10.0, value=2.0, step=0.5)
    save_output = st.sidebar.checkbox("Save Annotated Output Video", value=False)

    run_clicked = st.button("Run SAFEGAP AI Pipeline", type="primary")

    banner_placeholder = st.empty()
    frame_placeholder = st.empty()
    metrics_placeholder = st.empty()
    table_placeholder = st.empty()
    status_placeholder = st.empty()

    if not run_clicked:
        status_placeholder.info("Configure settings in the sidebar and click **Run SAFEGAP AI Pipeline** to process frames.")
        return

    source: str | int | None = None
    if source_mode == "Prerecorded Video":
        if selected_video is None:
            st.error("Please place a video in `data/input_videos/` or choose **Webcam (Index 0)**.")
            return
        source = str(selected_video)
    else:
        source = 0

    try:
        cap = open_capture(source)
    except Exception as exc:
        st.error(f"Could not open source ({source}): {exc}")
        return

    info = get_stream_info(cap)
    width = int(info["width"]) or 640
    height = int(info["height"]) or 480
    fps = float(info["fps"]) or 30.0

    tracker = ByteTrackRoadTracker(conf_threshold=float(conf_threshold))
    tracker.reset()
    analyzer = TrajectoryAnalyzer(fps=fps, history_len=30, horizon_s=1.0, horizon_steps=10)
    analyzer.reset()
    zones = default_zones_for_resolution(width, height)
    conflict_detector = ConflictZoneDetector(zones=zones)
    risk_estimator = CollisionRiskEstimator()
    audio_player = AudioAlertPlayer(enabled=bool(enable_audio), cooldown_s=float(audio_cooldown_s))

    writer: cv2.VideoWriter | None = None
    out_path = output_dir / "safegap_output.mp4"
    if save_output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    processed = 0
    start_time = time.perf_counter()

    try:
        while True:
            if max_frames > 0 and processed >= int(max_frames):
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            tracks = tracker.update(frame)
            states = analyzer.update(tracks, frame_index=processed)
            cinfos = conflict_detector.evaluate(states)
            risks = risk_estimator.assess(states, cinfos)
            alert = build_alert_summary(risks)

            if alert.trigger_audio:
                audio_player.play_for_level(alert.highest_level)

            vis = draw_tracks(frame, tracks)
            if show_zones:
                vis = draw_conflict_zones(vis, zones, infos=None)
            if show_trajectories:
                vis = draw_trajectories(vis, states, draw_predictions=True)
            vis = draw_risk_overlays(vis, states, risks)
            vis = draw_warning_banner(vis, alert)

            if writer is not None:
                writer.write(vis)

            if alert.highest_level == "RED":
                banner_placeholder.error(alert.banner_text)
            elif alert.highest_level == "YELLOW":
                banner_placeholder.warning(alert.banner_text)
            elif alert.highest_level == "BLUE":
                banner_placeholder.info(alert.banner_text)
            else:
                banner_placeholder.success(alert.banner_text)

            vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(vis_rgb, channels="RGB", width="stretch")

            level_counts = {"GREEN": 0, "BLUE": 0, "YELLOW": 0, "RED": 0}
            rows: list[dict[str, str]] = []
            for tid, r in risks.items():
                if r.risk_level in level_counts:
                    level_counts[r.risk_level] += 1
                rows.append(
                    {
                        "Track ID": str(tid),
                        "Class": r.class_name,
                        "Risk Level": r.risk_level,
                        "Min Dist (px)": f"{r.min_pair_distance_px:.1f}" if r.min_pair_distance_px is not None else "N/A",
                        "Closing (px/s)": f"{r.closing_speed_px_per_s:.1f}",
                        "TTC_px (s)": f"{r.ttc_px_s:.2f}" if r.ttc_px_s is not None else "N/A",
                        "Reason": r.reason,
                    }
                )

            elapsed = max(time.perf_counter() - start_time, 1e-6)
            eff_fps = (processed + 1) / elapsed
            with metrics_placeholder.container():
                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("Active Tracks", len(tracks))
                c2.metric("GREEN", level_counts["GREEN"])
                c3.metric("BLUE", level_counts["BLUE"])
                c4.metric("YELLOW", level_counts["YELLOW"])
                c5.metric("RED / Loop FPS", f"{level_counts['RED']} / {eff_fps:.1f}")

            if rows:
                table_placeholder.dataframe(rows, width="stretch")
            else:
                table_placeholder.empty()

            processed += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    msg = f"Completed processing {processed} frame(s) on device `{tracker.device}`."
    if save_output and out_path.exists():
        msg += f" Saved output video to `{out_path}`."
    status_placeholder.success(msg)


if __name__ == "__main__":
    main()

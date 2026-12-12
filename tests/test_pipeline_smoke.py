"""End-to-end prototype test script for SAFEGAP AI (Stage 16)."""

from pathlib import Path
import sys
import time
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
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


def find_sample_video(input_dir: Path) -> Path | None:
    """Return the first video file in data/input_videos if one exists."""
    if not input_dir.exists():
        return None
    exts = {".mp4", ".avi", ".mov", ".mkv"}
    files = sorted([p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])
    return files[0] if files else None


def run_test(max_frames: int = 30) -> None:
    """Run full pipeline over a sample video or webcam and print a concise test report."""
    input_dir = PROJECT_ROOT / "data" / "input_videos"
    output_dir = PROJECT_ROOT / "data" / "output_videos"
    output_dir.mkdir(parents=True, exist_ok=True)

    sample_video = find_sample_video(input_dir)
    if sample_video is not None:
        source: str | int = str(sample_video)
        source_desc = f"video:{sample_video.name}"
    else:
        source = 0
        source_desc = "webcam:0"

    try:
        cap = open_capture(source)
    except Exception as exc:
        print(f"[SKIP/WARN] Could not open {source_desc}: {exc}")
        print("Place a short road video in data/input_videos/ and re-run to test on recorded footage.")
        return

    info = get_stream_info(cap)
    width = int(info["width"]) or 640
    height = int(info["height"]) or 480
    fps = float(info["fps"]) or 30.0

    tracker = ByteTrackRoadTracker(conf_threshold=0.35)
    tracker.reset()
    analyzer = TrajectoryAnalyzer(fps=fps, history_len=30, horizon_s=1.0, horizon_steps=10)
    analyzer.reset()
    zones = default_zones_for_resolution(width, height)
    conflict_detector = ConflictZoneDetector(zones=zones)
    risk_estimator = CollisionRiskEstimator()
    audio_player = AudioAlertPlayer(enabled=False, cooldown_s=2.0)

    level_totals = {"GREEN": 0, "BLUE": 0, "YELLOW": 0, "RED": 0}
    unique_ids: set[int] = set()
    frames_done = 0
    sample_annotated: np.ndarray | None = None

    t0 = time.perf_counter()
    try:
        while frames_done < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            tracks = tracker.update(frame)
            states = analyzer.update(tracks, frame_index=frames_done)
            cinfos = conflict_detector.evaluate(states)
            risks = risk_estimator.assess(states, cinfos)
            alert = build_alert_summary(risks)
            if alert.trigger_audio:
                audio_player.play_for_level(alert.highest_level)

            for obj in tracks:
                unique_ids.add(obj.track_id)
            for r in risks.values():
                if r.risk_level in level_totals:
                    level_totals[r.risk_level] += 1

            vis = draw_tracks(frame, tracks)
            vis = draw_conflict_zones(vis, zones, infos=None)
            vis = draw_trajectories(vis, states, draw_predictions=True)
            vis = draw_risk_overlays(vis, states, risks)
            vis = draw_warning_banner(vis, alert)
            sample_annotated = vis

            frames_done += 1
    finally:
        cap.release()

    elapsed = max(time.perf_counter() - t0, 1e-6)
    avg_fps = frames_done / elapsed

    preview_path = output_dir / "stage16_last_frame.jpg"
    if sample_annotated is not None:
        cv2.imwrite(str(preview_path), sample_annotated)

    print("=== SAFEGAP AI Stage 16 Prototype Test Summary ===")
    print(f"Source: {source_desc} ({width}x{height} @ {fps:.1f} FPS)")
    print(f"Device: {tracker.device} | Frames Processed: {frames_done} | Elapsed: {elapsed:.2f}s | Avg Loop FPS: {avg_fps:.2f}")
    print(f"Unique Track IDs Observed: {sorted(unique_ids)}")
    print(f"Risk Occurrences Across Frames: {level_totals}")
    print(f"Saved Sample Annotated Frame: {preview_path}")


if __name__ == "__main__":
    run_test(max_frames=30)

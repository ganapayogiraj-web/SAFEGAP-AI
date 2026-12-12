"""Trajectory analysis and short-horizon pixel-space path projection for SAFEGAP AI."""

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import sys
import cv2
import numpy as np

# Ensure project root is importable when running this script directly
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tracking.tracker import ByteTrackRoadTracker, TrackedObject


@dataclass
class TrajectoryPoint:
    """Single recorded position in pixel coordinates with timestamp in seconds."""

    u: float
    v: float
    timestamp_s: float
    frame_index: int


@dataclass
class TrajectoryState:
    """Motion state and projected future path (in pixels) for one tracked object."""

    track_id: int
    class_name: str
    points: list[TrajectoryPoint] = field(default_factory=list)
    displacement_px: tuple[float, float] = (0.0, 0.0)
    velocity_px_per_s: tuple[float, float] = (0.0, 0.0)
    speed_px_per_s: float = 0.0
    acceleration_px_per_s2: tuple[float, float] = (0.0, 0.0)
    predicted_points_px: list[tuple[float, float]] = field(default_factory=list)


def compute_relative_velocity(
    vel_a_px_per_s: tuple[float, float],
    vel_b_px_per_s: tuple[float, float],
) -> tuple[float, float]:
    """Compute velocity of object A relative to object B in pixels/s: v_A - v_B."""
    return (
        float(vel_a_px_per_s[0] - vel_b_px_per_s[0]),
        float(vel_a_px_per_s[1] - vel_b_px_per_s[1]),
    )


class TrajectoryAnalyzer:
    """Maintains per-ID history and estimates kinematic quantities in image space."""

    def __init__(
        self,
        fps: float = 30.0,
        history_len: int = 30,
        horizon_s: float = 1.0,
        horizon_steps: int = 10,
    ) -> None:
        self.fps = fps if fps > 0.0 else 30.0
        self.history_len = max(history_len, 5)
        self.horizon_s = max(horizon_s, 0.1)
        self.horizon_steps = max(horizon_steps, 1)
        self._histories: dict[int, deque[TrajectoryPoint]] = {}
        self._classes: dict[int, str] = {}
        self._prev_velocities: dict[int, tuple[float, float, float]] = {}  # vx, vy, time_s

    def reset(self) -> None:
        """Clear all stored trajectories before processing a new stream."""
        self._histories.clear()
        self._classes.clear()
        self._prev_velocities.clear()

    def update(self, tracks: list[TrackedObject], frame_index: int) -> dict[int, TrajectoryState]:
        """Update histories for current frame tracks and compute motion + prediction."""
        timestamp_s = frame_index / self.fps
        states: dict[int, TrajectoryState] = {}

        for obj in tracks:
            tid = obj.track_id
            self._classes[tid] = obj.class_name

            if tid not in self._histories:
                self._histories[tid] = deque(maxlen=self.history_len)

            # Use bottom-center (ground-contact approximation in image space)
            pt = TrajectoryPoint(
                u=float(obj.bottom_center_x),
                v=float(obj.bottom_center_y),
                timestamp_s=float(timestamp_s),
                frame_index=int(frame_index),
            )
            self._histories[tid].append(pt)

            pts = list(self._histories[tid])
            state = self._compute_state_for_track(tid, obj.class_name, pts, timestamp_s)
            states[tid] = state

        return states

    def _compute_state_for_track(
        self,
        track_id: int,
        class_name: str,
        pts: list[TrajectoryPoint],
        current_time_s: float,
    ) -> TrajectoryState:
        """Compute displacement, velocity, acceleration, and predicted pixel points."""
        if len(pts) < 2:
            return TrajectoryState(
                track_id=track_id,
                class_name=class_name,
                points=pts,
                predicted_points_px=[(pts[-1].u, pts[-1].v)] if pts else [],
            )

        # Compare against a point a few steps back (or oldest available) to smooth pixel jitter
        lookback_idx = max(0, len(pts) - 6)
        p_start = pts[lookback_idx]
        p_end = pts[-1]

        du = p_end.u - p_start.u
        dv = p_end.v - p_start.v
        dt = p_end.timestamp_s - p_start.timestamp_s

        if dt > 1e-6:
            vx = du / dt
            vy = dv / dt
        else:
            vx = 0.0
            vy = 0.0

        speed = float(np.hypot(vx, vy))

        ax = 0.0
        ay = 0.0
        if track_id in self._prev_velocities:
            prev_vx, prev_vy, prev_t = self._prev_velocities[track_id]
            dt_acc = current_time_s - prev_t
            if dt_acc > 1e-6:
                ax = (vx - prev_vx) / dt_acc
                ay = (vy - prev_vy) / dt_acc

        self._prev_velocities[track_id] = (vx, vy, current_time_s)

        # Short-horizon constant-velocity projection in pixel space with mild damping
        predicted_pts: list[tuple[float, float]] = []
        step_dt = self.horizon_s / self.horizon_steps
        damping = 0.92
        cur_u, cur_v = p_end.u, p_end.v
        cur_vx, cur_vy = vx, vy

        for _ in range(self.horizon_steps):
            cur_u += cur_vx * step_dt
            cur_v += cur_vy * step_dt
            cur_vx *= damping
            cur_vy *= damping
            predicted_pts.append((float(cur_u), float(cur_v)))

        return TrajectoryState(
            track_id=track_id,
            class_name=class_name,
            points=pts,
            displacement_px=(float(du), float(dv)),
            velocity_px_per_s=(float(vx), float(vy)),
            speed_px_per_s=speed,
            acceleration_px_per_s2=(float(ax), float(ay)),
            predicted_points_px=predicted_pts,
        )


def draw_trajectories(
    frame_bgr: np.ndarray,
    states: dict[int, TrajectoryState],
    draw_predictions: bool = True,
) -> np.ndarray:
    """Draw historical paths and projected short-horizon paths in pixel space."""
    annotated = frame_bgr.copy()
    for state in states.values():
        if len(state.points) >= 2:
            hist_arr = np.array(
                [[int(round(p.u)), int(round(p.v))] for p in state.points],
                dtype=np.int32,
            ).reshape((-1, 1, 2))
            cv2.polylines(annotated, [hist_arr], isClosed=False, color=(0, 255, 255), thickness=2)

        if draw_predictions and state.points and state.predicted_points_px:
            last_pt = (int(round(state.points[-1].u)), int(round(state.points[-1].v)))
            pred_chain = [last_pt] + [
                (int(round(u)), int(round(v))) for u, v in state.predicted_points_px
            ]
            pred_arr = np.array(pred_chain, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(annotated, [pred_arr], isClosed=False, color=(255, 100, 255), thickness=2)

        if state.points:
            last_u = int(round(state.points[-1].u))
            last_v = int(round(state.points[-1].v))
            info_txt = f"ID {state.track_id}: {state.speed_px_per_s:.1f} px/s"
            cv2.putText(
                annotated,
                info_txt,
                (last_u + 6, max(last_v - 6, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
            )
    return annotated


def main() -> None:
    """Smoke-test TrajectoryAnalyzer with ByteTrack over up to 15 frames."""
    tracker = ByteTrackRoadTracker(conf_threshold=0.35)
    tracker.reset()
    analyzer = TrajectoryAnalyzer(fps=30.0, history_len=30, horizon_s=1.0, horizon_steps=10)
    analyzer.reset()

    input_dir = Path("data") / "input_videos"
    video_files = sorted(
        [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}]
    ) if input_dir.exists() else []

    if video_files:
        cap = cv2.VideoCapture(str(video_files[0]))
        frames_to_read = 15
    else:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(0)
        frames_to_read = 10

    if not cap.isOpened():
        print("No video file or webcam available for Stage 11 smoke test; analyzer module imported cleanly.")
        return

    processed = 0
    latest_states: dict[int, TrajectoryState] = {}
    try:
        while processed < frames_to_read:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            tracks = tracker.update(frame)
            latest_states = analyzer.update(tracks, frame_index=processed)
            processed += 1
    finally:
        cap.release()

    print(f"Analyzed {processed} frame(s) | Active tracked trajectories: {len(latest_states)}")
    for tid, st in latest_states.items():
        vx, vy = st.velocity_px_per_s
        ax, ay = st.acceleration_px_per_s2
        print(
            f"  - ID {tid} ({st.class_name}): speed={st.speed_px_per_s:.1f} px/s, "
            f"vel=({vx:.1f}, {vy:.1f}) px/s, acc=({ax:.1f}, {ay:.1f}) px/s^2, "
            f"pred_pts={len(st.predicted_points_px)}"
        )


if __name__ == "__main__":
    main()

"""Collision-risk estimation module (GREEN, BLUE, YELLOW, RED) in image space for SAFEGAP AI."""

from dataclasses import dataclass
from pathlib import Path
import sys
import cv2
import numpy as np

# Ensure project root is importable when running this script directly
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.risk_analysis.conflict_zones import (
    ConflictZoneDetector,
    TrackConflictInfo,
    default_zones_for_resolution,
)
from src.tracking.tracker import ByteTrackRoadTracker
from src.trajectory.analyzer import TrajectoryAnalyzer, TrajectoryState

RISK_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "GREEN": (0, 200, 0),
    "BLUE": (255, 140, 0),
    "YELLOW": (0, 220, 255),
    "RED": (0, 0, 240),
}


@dataclass
class RiskAssessment:
    """Image-space collision risk assessment for a single tracked road user."""

    track_id: int
    class_name: str
    risk_level: str  # "GREEN", "BLUE", "YELLOW", "RED"
    risk_score: float  # 0.0 to 1.0 heuristic score
    min_pair_distance_px: float | None
    closing_speed_px_per_s: float
    ttc_px_s: float | None
    reason: str


class CollisionRiskEstimator:
    """Computes heuristic pixel-space TTC and classifies risk into GREEN/BLUE/YELLOW/RED."""

    def __init__(
        self,
        red_ttc_s: float = 1.0,
        yellow_ttc_s: float = 2.2,
        red_dist_px: float = 55.0,
        yellow_dist_px: float = 110.0,
        blue_dist_px: float = 175.0,
    ) -> None:
        self.red_ttc_s = red_ttc_s
        self.yellow_ttc_s = yellow_ttc_s
        self.red_dist_px = red_dist_px
        self.yellow_dist_px = yellow_dist_px
        self.blue_dist_px = blue_dist_px

    def estimate_pair_ttc_px(
        self,
        state_a: TrajectoryState,
        state_b: TrajectoryState,
    ) -> tuple[float, float, float | None]:
        """Return (distance_px, closing_speed_px_per_s, ttc_px_s) between two tracks."""
        if not state_a.points or not state_b.points:
            return (float("inf"), 0.0, None)

        pa = np.array([state_a.points[-1].u, state_a.points[-1].v], dtype=float)
        pb = np.array([state_b.points[-1].u, state_b.points[-1].v], dtype=float)
        r_ab = pb - pa
        dist_px = float(np.linalg.norm(r_ab))
        if dist_px <= 1e-6:
            return (0.0, 0.0, 0.0)

        va = np.array(state_a.velocity_px_per_s, dtype=float)
        vb = np.array(state_b.velocity_px_per_s, dtype=float)
        v_rel = va - vb

        unit_dir = r_ab / dist_px
        closing_speed = float(np.dot(v_rel, unit_dir))

        if closing_speed > 1e-3:
            ttc_s: float | None = dist_px / closing_speed
        else:
            ttc_s = None

        return (dist_px, closing_speed, ttc_s)

    def assess(
        self,
        states: dict[int, TrajectoryState],
        conflict_infos: dict[int, TrackConflictInfo],
    ) -> dict[int, RiskAssessment]:
        """Produce a RiskAssessment for every active tracked object."""
        assessments: dict[int, RiskAssessment] = {}
        track_ids = list(states.keys())

        for tid in track_ids:
            st = states[tid]
            cinfo = conflict_infos.get(tid, TrackConflictInfo(track_id=tid, class_name=st.class_name))

            best_dist: float | None = None
            best_closing: float = 0.0
            best_ttc: float | None = None

            for other_id in track_ids:
                if other_id == tid:
                    continue
                dist_px, closing_spd, ttc_s = self.estimate_pair_ttc_px(st, states[other_id])
                if best_dist is None or dist_px < best_dist:
                    best_dist = dist_px
                if closing_spd > best_closing:
                    best_closing = closing_spd
                if ttc_s is not None and (best_ttc is None or ttc_s < best_ttc):
                    best_ttc = ttc_s

            in_zone = bool(cinfo.in_zones)
            pred_zone = bool(cinfo.predicted_in_zones)
            blind_spot = bool(cinfo.blind_spot_flagged)

            level = "GREEN"
            score = 0.10
            reasons: list[str] = []

            # Classify risk heuristically (image-space prototype rules)
            if (best_ttc is not None and best_ttc <= self.red_ttc_s and (in_zone or pred_zone or blind_spot or (best_dist is not None and best_dist <= self.yellow_dist_px))) or (
                best_dist is not None and best_dist <= self.red_dist_px and (in_zone or blind_spot or best_closing > 10.0)
            ):
                level = "RED"
                score = 0.90
                if best_ttc is not None and best_ttc <= self.red_ttc_s:
                    reasons.append(f"low_px_ttc={best_ttc:.2f}s")
                if best_dist is not None and best_dist <= self.red_dist_px:
                    reasons.append(f"close_px_dist={best_dist:.0f}px")
                if in_zone or blind_spot:
                    reasons.append("zone/blind_spot")
            elif (
                (best_ttc is not None and best_ttc <= self.yellow_ttc_s)
                or (best_dist is not None and best_dist <= self.yellow_dist_px)
                or (in_zone and st.speed_px_per_s > 20.0)
                or pred_zone
            ):
                level = "YELLOW"
                score = 0.65
                if best_ttc is not None and best_ttc <= self.yellow_ttc_s:
                    reasons.append(f"moderate_px_ttc={best_ttc:.2f}s")
                if best_dist is not None and best_dist <= self.yellow_dist_px:
                    reasons.append(f"near_px_dist={best_dist:.0f}px")
                if pred_zone or in_zone:
                    reasons.append("conflict_zone_activity")
            elif blind_spot or in_zone or (best_dist is not None and best_dist <= self.blue_dist_px):
                level = "BLUE"
                score = 0.38
                if blind_spot:
                    reasons.append("blind_spot_advisory")
                elif in_zone:
                    reasons.append("inside_zone_low_speed")
                else:
                    reasons.append("advisory_proximity")
            else:
                level = "GREEN"
                score = 0.12
                reasons.append("baseline_motion")

            assessments[tid] = RiskAssessment(
                track_id=tid,
                class_name=st.class_name,
                risk_level=level,
                risk_score=score,
                min_pair_distance_px=best_dist,
                closing_speed_px_per_s=best_closing,
                ttc_px_s=best_ttc,
                reason=", ".join(reasons),
            )

        return assessments


def draw_risk_overlays(
    frame_bgr: np.ndarray,
    states: dict[int, TrajectoryState],
    assessments: dict[int, RiskAssessment],
) -> np.ndarray:
    """Draw color-coded risk markers and concise status labels on the frame."""
    annotated = frame_bgr.copy()
    for tid, risk in assessments.items():
        st = states.get(tid)
        if st is None or not st.points:
            continue
        u = int(round(st.points[-1].u))
        v = int(round(st.points[-1].v))
        color = RISK_COLORS_BGR.get(risk.risk_level, (0, 200, 0))

        cv2.circle(annotated, (u, v), 9, color, -1)
        ttc_txt = f"TTC~{risk.ttc_px_s:.1f}s" if risk.ttc_px_s is not None else "TTC:--"
        tag = f"ID {tid} [{risk.risk_level}] {ttc_txt}"
        cv2.putText(
            annotated,
            tag,
            (u + 10, max(v - 14, 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )
    return annotated


def main() -> None:
    """Smoke-test CollisionRiskEstimator across up to 15 frames."""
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
        print("No video file or webcam available for Stage 13 smoke test; module imported cleanly.")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    zones = default_zones_for_resolution(width, height)
    conflict_detector = ConflictZoneDetector(zones=zones)
    risk_estimator = CollisionRiskEstimator()

    processed = 0
    latest_risks: dict[int, RiskAssessment] = {}
    try:
        while processed < frames_to_read:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            tracks = tracker.update(frame)
            states = analyzer.update(tracks, frame_index=processed)
            cinfos = conflict_detector.evaluate(states)
            latest_risks = risk_estimator.assess(states, cinfos)
            processed += 1
    finally:
        cap.release()

    print(f"Assessed {processed} frame(s) | Active risk assessments: {len(latest_risks)}")
    for tid, r in latest_risks.items():
        dist_str = f"{r.min_pair_distance_px:.1f} px" if r.min_pair_distance_px is not None else "N/A"
        ttc_str = f"{r.ttc_px_s:.2f} s" if r.ttc_px_s is not None else "N/A"
        print(
            f"  - ID {tid} ({r.class_name}): level={r.risk_level} (score={r.risk_score:.2f}), "
            f"min_dist={dist_str}, closing_spd={r.closing_speed_px_per_s:.1f} px/s, "
            f"ttc_px={ttc_str}, reason=[{r.reason}]"
        )


if __name__ == "__main__":
    main()

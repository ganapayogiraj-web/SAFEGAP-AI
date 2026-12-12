"""Conflict-zone and blind-spot region analysis in 2D image space for SAFEGAP AI."""

from dataclasses import dataclass, field
from pathlib import Path
import sys
import cv2
import numpy as np

# Ensure project root is importable when running this script directly
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.trajectory.analyzer import TrajectoryAnalyzer, TrajectoryState
from src.tracking.tracker import ByteTrackRoadTracker


@dataclass
class ConflictZone:
    """Polygon region in 2D pixel coordinates representing a conflict or blind-spot area."""

    name: str
    zone_type: str  # e.g., "intersection", "crosswalk", "blind_spot"
    polygon_px: list[tuple[float, float]]
    color_bgr: tuple[int, int, int] = (0, 165, 255)

    def to_contour(self) -> np.ndarray:
        """Return polygon as an OpenCV contour array of shape (N, 1, 2)."""
        pts = np.array(
            [[int(round(x)), int(round(y))] for x, y in self.polygon_px],
            dtype=np.int32,
        )
        return pts.reshape((-1, 1, 2))

    def contains_point(self, u: float, v: float) -> bool:
        """Check whether a 2D pixel point (u, v) lies inside or on the polygon boundary."""
        if len(self.polygon_px) < 3:
            return False
        contour = self.to_contour()
        dist = cv2.pointPolygonTest(contour, (float(u), float(v)), measureDist=False)
        return dist >= 0.0


@dataclass
class TrackConflictInfo:
    """Conflict and blind-spot status for a single tracked object."""

    track_id: int
    class_name: str
    in_zones: list[str] = field(default_factory=list)
    predicted_in_zones: list[str] = field(default_factory=list)
    blind_spot_flagged: bool = False
    min_pair_pixel_dist: float | None = None
    conflicting_track_ids: list[int] = field(default_factory=list)


def default_zones_for_resolution(width: int, height: int) -> list[ConflictZone]:
    """Create sensible default image-space zones scaled to frame width and height."""
    w = max(float(width), 1.0)
    h = max(float(height), 1.0)

    # Central intersection / conflict zone (middle lower-mid region of frame)
    intersection = ConflictZone(
        name="Intersection_Zone",
        zone_type="intersection",
        polygon_px=[
            (0.25 * w, 0.45 * h),
            (0.75 * w, 0.45 * h),
            (0.88 * w, 0.90 * h),
            (0.12 * w, 0.90 * h),
        ],
        color_bgr=(0, 165, 255),
    )

    # Left/right blind-spot / side-approach regions in image space
    left_blind_spot = ConflictZone(
        name="Left_BlindSpot_Zone",
        zone_type="blind_spot",
        polygon_px=[
            (0.02 * w, 0.35 * h),
            (0.24 * w, 0.35 * h),
            (0.18 * w, 0.92 * h),
            (0.02 * w, 0.92 * h),
        ],
        color_bgr=(0, 0, 255),
    )

    right_blind_spot = ConflictZone(
        name="Right_BlindSpot_Zone",
        zone_type="blind_spot",
        polygon_px=[
            (0.76 * w, 0.35 * h),
            (0.98 * w, 0.35 * h),
            (0.98 * w, 0.92 * h),
            (0.82 * w, 0.92 * h),
        ],
        color_bgr=(0, 0, 255),
    )

    return [intersection, left_blind_spot, right_blind_spot]


class ConflictZoneDetector:
    """Evaluates zone occupancy, predicted zone entry, and pairwise pixel proximity."""

    def __init__(
        self,
        zones: list[ConflictZone],
        proximity_threshold_px: float = 90.0,
        blind_spot_min_speed_px_s: float = 25.0,
    ) -> None:
        self.zones = zones
        self.proximity_threshold_px = proximity_threshold_px
        self.blind_spot_min_speed_px_s = blind_spot_min_speed_px_s

    def evaluate(self, states: dict[int, TrajectoryState]) -> dict[int, TrackConflictInfo]:
        """Compute conflict info for every active tracked object in the current frame."""
        infos: dict[int, TrackConflictInfo] = {}
        track_ids = list(states.keys())

        # Current point per track (u, v)
        current_pts: dict[int, tuple[float, float]] = {}

        for tid, st in states.items():
            info = TrackConflictInfo(track_id=tid, class_name=st.class_name)

            if st.points:
                cur_u, cur_v = st.points[-1].u, st.points[-1].v
                current_pts[tid] = (cur_u, cur_v)

                for zone in self.zones:
                    if zone.contains_point(cur_u, cur_v):
                        info.in_zones.append(zone.name)
                        if zone.zone_type == "blind_spot":
                            info.blind_spot_flagged = True

            for pu, pv in st.predicted_points_px:
                for zone in self.zones:
                    if zone.contains_point(pu, pv) and zone.name not in info.predicted_in_zones:
                        info.predicted_in_zones.append(zone.name)
                        if zone.zone_type == "blind_spot" and st.speed_px_per_s >= self.blind_spot_min_speed_px_s:
                            info.blind_spot_flagged = True

            infos[tid] = info

        # Pairwise 2D pixel distance check between active tracked objects
        for i, id_a in enumerate(track_ids):
            if id_a not in current_pts:
                continue
            ua, va = current_pts[id_a]
            best_dist: float | None = None

            for j, id_b in enumerate(track_ids):
                if i == j or id_b not in current_pts:
                    continue
                ub, vb = current_pts[id_b]
                dist_px = float(np.hypot(ua - ub, va - vb))
                if best_dist is None or dist_px < best_dist:
                    best_dist = dist_px
                if dist_px <= self.proximity_threshold_px:
                    infos[id_a].conflicting_track_ids.append(id_b)

            infos[id_a].min_pair_pixel_dist = best_dist

        return infos


def draw_conflict_zones(
    frame_bgr: np.ndarray,
    zones: list[ConflictZone],
    infos: dict[int, TrackConflictInfo] | None = None,
) -> np.ndarray:
    """Draw conflict/blind-spot polygons and optional per-track conflict tags."""
    annotated = frame_bgr.copy()
    overlay = annotated.copy()

    for zone in zones:
        contour = zone.to_contour()
        cv2.fillPoly(overlay, [contour], zone.color_bgr)
        cv2.polylines(annotated, [contour], isClosed=True, color=zone.color_bgr, thickness=2)
        if len(zone.polygon_px) > 0:
            x0, y0 = int(round(zone.polygon_px[0][0])), int(round(zone.polygon_px[0][1]))
            cv2.putText(
                annotated,
                zone.name,
                (x0 + 4, max(y0 + 18, 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                zone.color_bgr,
                2,
            )

    # Blend semi-transparent zone fill
    cv2.addWeighted(overlay, 0.15, annotated, 0.85, 0.0, dst=annotated)

    if infos:
        for tid, info in infos.items():
            flags: list[str] = []
            if info.in_zones:
                flags.append(f"IN:{','.join(info.in_zones)}")
            if info.predicted_in_zones:
                flags.append(f"PRED:{','.join(info.predicted_in_zones)}")
            if info.blind_spot_flagged:
                flags.append("BLIND_SPOT")
            if info.conflicting_track_ids:
                flags.append(f"NEAR:{info.conflicting_track_ids}")
            if flags:
                print(f"[Conflict Flag] ID {tid} ({info.class_name}): {' | '.join(flags)}")

    return annotated


def main() -> None:
    """Smoke-test ConflictZoneDetector with ByteTrack and TrajectoryAnalyzer."""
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
        print("No video file or webcam available for Stage 12 smoke test; module imported cleanly.")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    zones = default_zones_for_resolution(width, height)
    conflict_detector = ConflictZoneDetector(zones=zones)

    processed = 0
    latest_infos: dict[int, TrackConflictInfo] = {}
    try:
        while processed < frames_to_read:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            tracks = tracker.update(frame)
            states = analyzer.update(tracks, frame_index=processed)
            latest_infos = conflict_detector.evaluate(states)
            processed += 1
    finally:
        cap.release()

    print(f"Evaluated {processed} frame(s) across {len(zones)} zones | Active tracks: {len(latest_infos)}")
    for tid, info in latest_infos.items():
        dist_str = f"{info.min_pair_pixel_dist:.1f} px" if info.min_pair_pixel_dist is not None else "N/A"
        print(
            f"  - ID {tid} ({info.class_name}): in_zones={info.in_zones}, "
            f"pred_zones={info.predicted_in_zones}, blind_spot={info.blind_spot_flagged}, "
            f"min_pair_dist={dist_str}"
        )


if __name__ == "__main__":
    main()

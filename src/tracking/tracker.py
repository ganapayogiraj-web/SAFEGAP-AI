"""Multi-object tracking module using ByteTrack via Ultralytics for SAFEGAP AI."""

from dataclasses import dataclass
from pathlib import Path
import sys
import cv2
import numpy as np

# Ensure project root is importable when running this script directly
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detection.detector import TARGET_CLASS_IDS, RoadObjectDetector, select_device


@dataclass
class TrackedObject:
    """Single tracked road object across video frames in pixel coordinates."""

    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str

    @property
    def center_x(self) -> float:
        """Horizontal center (u) of the bounding box in pixels."""
        return 0.5 * (self.x1 + self.x2)

    @property
    def center_y(self) -> float:
        """Vertical center (v) of the bounding box in pixels."""
        return 0.5 * (self.y1 + self.y2)

    @property
    def bottom_center_x(self) -> float:
        """Bottom-center horizontal pixel coordinate (closer to ground contact)."""
        return 0.5 * (self.x1 + self.x2)

    @property
    def bottom_center_y(self) -> float:
        """Bottom-center vertical pixel coordinate (base of bounding box)."""
        return self.y2


class ByteTrackRoadTracker:
    """Tracks target road users across frames using ByteTrack."""

    def __init__(
        self,
        model_name: str = "yolo26n.pt",
        models_dir: str = "models",
        conf_threshold: float = 0.35,
        tracker_config: str = "bytetrack.yaml",
        device: str | None = None,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.tracker_config = tracker_config
        self.device = device if device is not None else select_device()
        self.detector = RoadObjectDetector(
            model_name=model_name,
            models_dir=models_dir,
            conf_threshold=conf_threshold,
            device=self.device,
        )

    def reset(self) -> None:
        """Reset tracker state before starting a new video or camera stream."""
        if hasattr(self.detector.model, "predictor") and self.detector.model.predictor is not None:
            self.detector.model.predictor = None

    def update(self, frame_bgr: np.ndarray) -> list[TrackedObject]:
        """Run ByteTrack on one BGR frame and return active tracked road objects."""
        results = self.detector.model.track(
            source=frame_bgr,
            conf=self.conf_threshold,
            classes=TARGET_CLASS_IDS,
            tracker=self.tracker_config,
            persist=True,
            device=self.device,
            verbose=False,
        )

        tracked_objects: list[TrackedObject] = []
        if not results:
            return tracked_objects

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0 or boxes.id is None:
            return tracked_objects

        xyxy = boxes.xyxy.cpu().numpy()
        track_ids = boxes.id.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        names = results[0].names

        for (x1, y1, x2, y2), track_id, conf, cls_id in zip(xyxy, track_ids, confs, cls_ids):
            class_name = str(names.get(int(cls_id), cls_id))
            tracked_objects.append(
                TrackedObject(
                    track_id=int(track_id),
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    confidence=float(conf),
                    class_id=int(cls_id),
                    class_name=class_name,
                )
            )

        return tracked_objects


def draw_tracks(frame_bgr: np.ndarray, tracks: list[TrackedObject]) -> np.ndarray:
    """Draw bounding boxes, track IDs, and center points onto a copy of the frame."""
    annotated = frame_bgr.copy()
    for obj in tracks:
        pt1 = (int(round(obj.x1)), int(round(obj.y1)))
        pt2 = (int(round(obj.x2)), int(round(obj.y2)))
        cx = int(round(obj.center_x))
        cy = int(round(obj.center_y))

        cv2.rectangle(annotated, pt1, pt2, (255, 180, 0), 2)
        cv2.circle(annotated, (cx, cy), 4, (0, 255, 255), -1)

        label = f"ID {obj.track_id} | {obj.class_name} {obj.confidence:.2f}"
        text_y = max(pt1[1] - 8, 15)
        cv2.putText(
            annotated,
            label,
            (pt1[0], text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 180, 0),
            2,
        )
    return annotated


def main() -> None:
    """Smoke-test ByteTrackRoadTracker over up to 20 frames."""
    tracker = ByteTrackRoadTracker(conf_threshold=0.35)
    tracker.reset()
    print(f"Tracker initialized | Model: {tracker.detector.model_path} | Device: {tracker.device}")

    input_dir = Path("data") / "input_videos"
    video_files = sorted(
        [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}]
    ) if input_dir.exists() else []

    if video_files:
        cap = cv2.VideoCapture(str(video_files[0]))
        source_label = str(video_files[0])
        frames_to_read = 20
    else:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(0)
        source_label = "webcam_0"
        frames_to_read = 10

    if not cap.isOpened():
        print("No video file or webcam available for Stage 10 smoke test; tracker module imported cleanly.")
        return

    seen_ids: set[int] = set()
    processed = 0
    try:
        while processed < frames_to_read:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            tracks = tracker.update(frame)
            for obj in tracks:
                seen_ids.add(obj.track_id)
            print(f"Frame {processed}: {len(tracks)} tracked object(s)")
            processed += 1
    finally:
        cap.release()

    print(f"Processed {processed} frame(s) from {source_label} | Unique Track IDs seen: {sorted(seen_ids)}")


if __name__ == "__main__":
    main()

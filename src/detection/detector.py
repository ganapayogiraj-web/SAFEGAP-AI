"""YOLO object detection module for SAFEGAP AI target road classes."""

from dataclasses import dataclass
from pathlib import Path
import shutil
import cv2
import numpy as np
from ultralytics import YOLO

# COCO class IDs for SAFEGAP AI target road users:
# 0: person, 2: car, 3: motorcycle, 5: bus, 7: truck
TARGET_CLASS_IDS: list[int] = [0, 2, 3, 5, 7]


@dataclass
class Detection:
    """Single detected road object in image (pixel) coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str


def select_device() -> str:
    """Select CUDA GPU if PyTorch reports one available; otherwise fall back to CPU."""
    try:
        import torch

        if torch.cuda.is_available():
            return "0"
    except Exception:
        pass
    return "cpu"


def resolve_model_path(model_name: str = "yolo26n.pt", models_dir: str = "models") -> Path:
    """Resolve model path inside models/, moving a downloaded weight file there if needed."""
    target_dir = Path(models_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / Path(model_name).name

    if target_path.exists():
        return target_path

    # Let Ultralytics download/resolve if not already in models/
    temp_model = YOLO(model_name)
    del temp_model

    cwd_candidate = Path(Path(model_name).name)
    if cwd_candidate.exists() and not target_path.exists():
        shutil.move(str(cwd_candidate), str(target_path))
        return target_path

    return target_path if target_path.exists() else cwd_candidate


class RoadObjectDetector:
    """Wrapper around Ultralytics YOLO for detecting target road users."""

    def __init__(
        self,
        model_name: str = "yolo26n.pt",
        models_dir: str = "models",
        conf_threshold: float = 0.35,
        device: str | None = None,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.device = device if device is not None else select_device()
        self.model_path = resolve_model_path(model_name=model_name, models_dir=models_dir)
        self.model = YOLO(str(self.model_path))

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Run detection on one BGR frame and return filtered target road objects."""
        results = self.model.predict(
            source=frame_bgr,
            conf=self.conf_threshold,
            classes=TARGET_CLASS_IDS,
            device=self.device,
            verbose=False,
        )

        detections: list[Detection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        names = results[0].names

        for (x1, y1, x2, y2), conf, cls_id in zip(xyxy, confs, cls_ids):
            class_name = str(names.get(int(cls_id), cls_id))
            detections.append(
                Detection(
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    confidence=float(conf),
                    class_id=int(cls_id),
                    class_name=class_name,
                )
            )

        return detections


def draw_detections(frame_bgr: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Draw bounding boxes and labels onto a copy of the frame."""
    annotated = frame_bgr.copy()
    for det in detections:
        pt1 = (int(round(det.x1)), int(round(det.y1)))
        pt2 = (int(round(det.x2)), int(round(det.y2)))
        cv2.rectangle(annotated, pt1, pt2, (0, 200, 0), 2)
        label = f"{det.class_name} {det.confidence:.2f}"
        text_y = max(pt1[1] - 8, 15)
        cv2.putText(
            annotated,
            label,
            (pt1[0], text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 200, 0),
            2,
        )
    return annotated


def main() -> None:
    """Smoke-test RoadObjectDetector on a blank test image (or first video frame if present)."""
    detector = RoadObjectDetector(conf_threshold=0.35)
    print(f"Loaded model: {detector.model_path} | Device: {detector.device}")

    input_dir = Path("data") / "input_videos"
    video_files = sorted(
        [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}]
    ) if input_dir.exists() else []

    if video_files:
        cap = cv2.VideoCapture(str(video_files[0]))
        ok, frame = cap.read()
        cap.release()
        source_label = str(video_files[0])
        if not ok or frame is None:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            source_label = "synthetic_640x480_black_frame"
    else:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        source_label = "synthetic_640x480_black_frame"

    detections = detector.detect(frame)
    print(f"Tested on {source_label} -> Detections found: {len(detections)}")
    for det in detections[:10]:
        print(
            f"  - {det.class_name} (id={det.class_id}), conf={det.confidence:.2f}, "
            f"box=({det.x1:.1f}, {det.y1:.1f}, {det.x2:.1f}, {det.y2:.1f})"
        )


if __name__ == "__main__":
    main()

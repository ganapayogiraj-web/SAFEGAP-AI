"""Video file and webcam reader helpers using OpenCV for SAFEGAP AI."""

from collections.abc import Iterator
from pathlib import Path
import cv2
import numpy as np


def open_capture(source: str | int) -> cv2.VideoCapture:
    """Open a video file path or webcam index and verify it is readable."""
    if isinstance(source, str):
        video_path = Path(source)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        cap = cv2.VideoCapture(str(video_path))
    elif isinstance(source, int):
        # CAP_DSHOW works reliably for webcams on Windows 11
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(source)
    else:
        raise TypeError("source must be a file path (str) or camera index (int).")

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to open video source: {source}")

    return cap


def get_stream_info(cap: cv2.VideoCapture) -> dict[str, float | int]:
    """Read width, height, FPS, and total frame count from an open capture."""
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0.0:
        fps = 30.0
    return {
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": frame_count,
    }


def iter_frames(source: str | int, max_frames: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_index, frame_bgr) pairs and always release the capture."""
    cap = open_capture(source)
    frame_index = 0
    try:
        while True:
            if max_frames is not None and frame_index >= max_frames:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            yield frame_index, frame
            frame_index += 1
    finally:
        cap.release()


def main() -> None:
    """Test video input using a sample file in data/input_videos or webcam 0."""
    input_dir = Path("data") / "input_videos"
    video_files = sorted(
        [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}]
    ) if input_dir.exists() else []

    if video_files:
        chosen_source: str | int = str(video_files[0])
    else:
        print("No video found in data\\input_videos. Testing webcam index 0 for up to 15 frames...")
        chosen_source = 0

    try:
        cap = open_capture(chosen_source)
        info = get_stream_info(cap)
        cap.release()
        print(
            f"Source: {chosen_source} | Resolution: {info['width']}x{info['height']} | "
            f"FPS: {info['fps']:.2f} | Frames: {info['frame_count']}"
        )

        read_count = 0
        for idx, frame in iter_frames(chosen_source, max_frames=15):
            read_count += 1
            if idx == 0:
                print(f"First frame shape (H, W, C): {frame.shape}")
        print(f"Successfully read {read_count} frame(s).")
    except Exception as exc:
        print(f"Stage 8 check note: {exc}")


if __name__ == "__main__":
    main()

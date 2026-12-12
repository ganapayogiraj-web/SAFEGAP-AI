"""Visual banner and optional Windows audio alert helpers for SAFEGAP AI."""

from dataclasses import dataclass
from pathlib import Path
import sys
import time
import cv2
import numpy as np

# Ensure project root is importable when running this script directly
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.risk_analysis.risk_estimator import RISK_COLORS_BGR, RiskAssessment

RISK_PRIORITY: dict[str, int] = {
    "GREEN": 1,
    "BLUE": 2,
    "YELLOW": 3,
    "RED": 4,
}


@dataclass
class AlertSummary:
    """Highest active risk level and warning message for the current frame."""

    highest_level: str
    banner_text: str
    trigger_audio: bool


class AudioAlertPlayer:
    """Optional non-blocking/cooldown-guarded Windows audio beeper for alerts."""

    def __init__(self, enabled: bool = False, cooldown_s: float = 2.0) -> None:
        self.enabled = enabled
        self.cooldown_s = max(cooldown_s, 0.2)
        self._last_alert_time: float = 0.0

    def play_for_level(self, level: str) -> bool:
        """Play a short tone on Windows if enabled, level warrants it, and cooldown passed."""
        if not self.enabled:
            return False
        if level not in {"YELLOW", "RED"}:
            return False

        now = time.monotonic()
        if (now - self._last_alert_time) < self.cooldown_s:
            return False

        try:
            import winsound

            freq_hz = 1100 if level == "RED" else 750
            duration_ms = 220 if level == "RED" else 130
            winsound.Beep(freq_hz, duration_ms)
            self._last_alert_time = now
            return True
        except Exception:
            return False


def build_alert_summary(assessments: dict[int, RiskAssessment]) -> AlertSummary:
    """Determine the highest risk level across active tracks and build a banner string."""
    if not assessments:
        return AlertSummary(
            highest_level="GREEN",
            banner_text="SAFEGAP AI STATUS: GREEN (No active tracked road users)",
            trigger_audio=False,
        )

    counts = {"GREEN": 0, "BLUE": 0, "YELLOW": 0, "RED": 0}
    highest_level = "GREEN"
    highest_rank = 1

    for risk in assessments.values():
        lvl = risk.risk_level if risk.risk_level in counts else "GREEN"
        counts[lvl] += 1
        rank = RISK_PRIORITY.get(lvl, 1)
        if rank > highest_rank:
            highest_rank = rank
            highest_level = lvl

    summary_counts = (
        f"RED:{counts['RED']} YELLOW:{counts['YELLOW']} "
        f"BLUE:{counts['BLUE']} GREEN:{counts['GREEN']}"
    )

    if highest_level == "RED":
        banner = f"ALERT [RED]: High prototype risk detected | {summary_counts}"
        audio = True
    elif highest_level == "YELLOW":
        banner = f"WARNING [YELLOW]: Elevated conflict/TTC risk | {summary_counts}"
        audio = True
    elif highest_level == "BLUE":
        banner = f"NOTICE [BLUE]: Blind-spot / zone advisory | {summary_counts}"
        audio = False
    else:
        banner = f"STATUS [GREEN]: Normal baseline motion | {summary_counts}"
        audio = False

    return AlertSummary(highest_level=highest_level, banner_text=banner, trigger_audio=audio)


def draw_warning_banner(frame_bgr: np.ndarray, alert: AlertSummary) -> np.ndarray:
    """Draw a top warning banner on a copy of the frame."""
    annotated = frame_bgr.copy()
    h, w = annotated.shape[:2]
    banner_h = max(36, min(52, int(0.08 * h)))
    color = RISK_COLORS_BGR.get(alert.highest_level, (0, 200, 0))

    cv2.rectangle(annotated, (0, 0), (w, banner_h), color, -1)
    text_color = (0, 0, 0) if alert.highest_level == "YELLOW" else (255, 255, 255)
    font_scale = 0.65 if w >= 640 else 0.5
    text_y = int(0.65 * banner_h)

    cv2.putText(
        annotated,
        alert.banner_text,
        (12, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        text_color,
        2,
    )
    return annotated


def main() -> None:
    """Smoke-test visual banner drawing and optional audio alert logic."""
    sample_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    sample_assessments = {
        1: RiskAssessment(
            track_id=1,
            class_name="motorcycle",
            risk_level="YELLOW",
            risk_score=0.65,
            min_pair_distance_px=95.0,
            closing_speed_px_per_s=42.0,
            ttc_px_s=2.1,
            reason="moderate_px_ttc=2.10s",
        )
    }

    alert = build_alert_summary(sample_assessments)
    banner_frame = draw_warning_banner(sample_frame, alert)
    alerter = AudioAlertPlayer(enabled=False, cooldown_s=2.0)
    played = alerter.play_for_level(alert.highest_level)

    print(f"Highest Level: {alert.highest_level}")
    print(f"Banner Text: {alert.banner_text}")
    print(f"Banner Frame Shape: {banner_frame.shape} | Audio Played (enabled=False): {played}")


if __name__ == "__main__":
    main()

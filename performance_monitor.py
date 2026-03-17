"""Performance metrics and HUD rendering."""

import cv2

from utils import FPSCounter


class PerformanceMonitor:
    def __init__(self, avg_frames: int = 30):
        self._fps = FPSCounter(avg_frames=avg_frames)
        self.current_fps = 0.0

    def tick(self) -> float:
        self.current_fps = self._fps.tick()
        return self.current_fps

    def draw(self, frame, right_gesture: str, left_gesture: str, mode_text: str):
        cv2.putText(
            frame,
            f"FPS: {self.current_fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            f"Right: {right_gesture}",
            (10, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            f"Left: {left_gesture}",
            (10, 92),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 200, 100),
            2,
        )
        cv2.putText(
            frame,
            f"Mode: {mode_text}",
            (10, 122),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (200, 200, 255),
            2,
        )

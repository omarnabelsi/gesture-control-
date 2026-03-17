"""Dual-hand tracker using MediaPipe Tasks HandLandmarker.

Compatible with mediapipe builds that do not expose mp.solutions.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker
from mediapipe.tasks.python.vision import HandLandmarkerOptions
from mediapipe.tasks.python.vision import RunningMode

import config

_DEFAULT_MODEL = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")

# Standard MediaPipe hand skeleton connections.
_HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


@dataclass
class HandObservation:
    handedness: str
    landmarks_norm: np.ndarray  # shape (21, 3), x/y/z normalized
    landmarks_px: np.ndarray  # shape (21, 2), x/y pixels in process frame
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2 in process frame
    depth: float  # mean z (normalized)


class HandTracker:
    """Detect up to 2 hands and return structured observations."""

    def __init__(self, zoom_crop: bool | None = None):
        self._zoom_crop = config.ZOOM_CROP if zoom_crop is None else zoom_crop
        self._zoom_ratio = config.ZOOM_CROP_RATIO
        self._start_ms = int(time.perf_counter() * 1000)

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_DEFAULT_MODEL),
            running_mode=RunningMode.VIDEO,
            num_hands=config.MAX_NUM_HANDS,
            min_hand_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        )
        self._landmarker = HandLandmarker.create_from_options(options)

    def _apply_zoom_crop(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        rw = int(w * self._zoom_ratio)
        rh = int(h * self._zoom_ratio)
        x1 = (w - rw) // 2
        y1 = (h - rh) // 2
        crop = frame[y1:y1 + rh, x1:x1 + rw]
        return cv2.resize(crop, (w, h))

    @staticmethod
    def _handedness_label(results, idx: int) -> str:
        if not getattr(results, "handedness", None):
            return "Unknown"
        if idx >= len(results.handedness):
            return "Unknown"
        labels = results.handedness[idx]
        if not labels:
            return "Unknown"
        cat = labels[0]
        for attr in ("category_name", "display_name", "label"):
            value = getattr(cat, attr, None)
            if value:
                label = str(value)
                if config.SWAP_HANDEDNESS_ON_MIRROR:
                    if label == "Left":
                        return "Right"
                    if label == "Right":
                        return "Left"
                return label
        return "Unknown"

    def process(self, frame: np.ndarray) -> list[HandObservation]:
        """Run tracking and return list of HandObservation objects."""
        if self._zoom_crop:
            frame = self._apply_zoom_crop(frame)

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int(time.perf_counter() * 1000) - self._start_ms
        results = self._landmarker.detect_for_video(mp_image, ts_ms)

        observations: list[HandObservation] = []
        if not results or not getattr(results, "hand_landmarks", None):
            return observations

        for idx, hand_lms in enumerate(results.hand_landmarks):
            pts_norm = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms], dtype=np.float32)
            pts_px = np.array(
                [[int(lm.x * w), int(lm.y * h)] for lm in hand_lms], dtype=np.int32
            )
            x1 = int(np.clip(np.min(pts_px[:, 0]), 0, w - 1))
            y1 = int(np.clip(np.min(pts_px[:, 1]), 0, h - 1))
            x2 = int(np.clip(np.max(pts_px[:, 0]), 0, w - 1))
            y2 = int(np.clip(np.max(pts_px[:, 1]), 0, h - 1))
            observations.append(
                HandObservation(
                    handedness=self._handedness_label(results, idx),
                    landmarks_norm=pts_norm,
                    landmarks_px=pts_px,
                    bbox=(x1, y1, x2, y2),
                    depth=float(np.mean(pts_norm[:, 2])),
                )
            )

        return observations

    # Backward-compatible helpers for recorder/training scripts.
    def get_landmarks(self, observations: list[HandObservation]) -> np.ndarray | None:
        if not observations:
            return None
        return observations[0].landmarks_norm[:, :2].reshape(-1).astype(np.float32)

    def get_pixel_landmarks(
        self, observations: list[HandObservation], frame_w: int, frame_h: int
    ) -> np.ndarray | None:
        del frame_w, frame_h
        if not observations:
            return None
        return observations[0].landmarks_px

    def draw(
        self,
        frame: np.ndarray,
        observations: list[HandObservation],
        debug: bool = True,
    ):
        if not debug:
            return frame

        disp_h, disp_w = frame.shape[:2]
        sx = disp_w / float(config.PROCESS_WIDTH)
        sy = disp_h / float(config.PROCESS_HEIGHT)

        for obs in observations:
            pts = [(int(x * disp_w), int(y * disp_h)) for x, y, _ in obs.landmarks_norm]
            for i, j in _HAND_CONNECTIONS:
                cv2.line(frame, pts[i], pts[j], (0, 255, 0), 2)
            for p in pts:
                cv2.circle(frame, p, 3, (0, 120, 255), -1)

            x1, y1, x2, y2 = obs.bbox
            cv2.rectangle(
                frame,
                (int(x1 * sx), int(y1 * sy)),
                (int(x2 * sx), int(y2 * sy)),
                (60, 220, 255),
                1,
            )
            cv2.putText(
                frame,
                obs.handedness,
                (int(x1 * sx), max(15, int(y1 * sy) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )
        return frame

    def close(self):
        self._landmarker.close()

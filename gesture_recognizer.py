"""Gesture recognition stack: model prediction + custom template matching."""

from __future__ import annotations

import json
import math
import time
from collections import Counter, deque

import numpy as np

import config
from calibration_manager import normalize_landmarks_xyz
from gesture_classifier import GestureClassifier
from utils import GESTURE_LABELS


class GestureRecognizer:
    def __init__(self, user: str = "default", smooth_window: int = 5):
        self._classifier = GestureClassifier()
        self._history = {
            "Left": deque(maxlen=smooth_window),
            "Right": deque(maxlen=smooth_window),
        }
        self._templates = self._load_custom_templates(user)
        self._last_dual = None
        self._last_zoom_dist = None
        self._zoom_history: deque[float] = deque(maxlen=config.DUAL_ZOOM_SMOOTH_WINDOW)
        self._last_zoom_event_time = 0.0

    def _load_custom_templates(self, user: str) -> dict[str, list[np.ndarray]]:
        if not config.CALIBRATION_FILE.exists():
            return {}
        try:
            data = json.loads(config.CALIBRATION_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
        user_data = data.get("users", {}).get(user, {})
        raw = user_data.get("gestures", {})
        templates: dict[str, list[np.ndarray]] = {}
        for name, vectors in raw.items():
            templates[name] = [np.array(v, dtype=np.float32) for v in vectors]
        return templates

    def _majority(self, side: str, gesture: str) -> str:
        hist = self._history[side]
        hist.append(gesture)
        return Counter(hist).most_common(1)[0][0]

    def _match_custom(self, vec: np.ndarray) -> tuple[str | None, float]:
        best_name = None
        best_dist = float("inf")
        for name, templates in self._templates.items():
            if not templates:
                continue
            dists = [float(np.linalg.norm(vec - t) / math.sqrt(vec.size)) for t in templates]
            d = min(dists)
            if d < best_dist:
                best_dist = d
                best_name = name
        if best_name is None or best_dist > config.CUSTOM_MATCH_THRESHOLD:
            return None, 0.0
        conf = max(0.0, 1.0 - (best_dist / config.CUSTOM_MATCH_THRESHOLD))
        return best_name, conf

    def recognize(self, hand_obs) -> tuple[str, float]:
        """Return best gesture for one hand observation."""
        vec_xyz = normalize_landmarks_xyz(hand_obs.landmarks_norm)
        custom_name, custom_conf = self._match_custom(vec_xyz)
        if custom_name is not None:
            smoothed = self._majority(hand_obs.handedness, custom_name)
            return smoothed, custom_conf

        # Fallback to model classifier (x, y only) to preserve existing behavior.
        xy_flat = hand_obs.landmarks_norm[:, :2].reshape(-1).astype(np.float32)
        label_id, _, conf = self._classifier.predict(xy_flat)
        gesture = GESTURE_LABELS[label_id]
        smoothed = self._majority(hand_obs.handedness, gesture)
        return smoothed, conf

    @staticmethod
    def is_fist(hand_obs) -> bool:
        lms = hand_obs.landmarks_norm
        return (
            lms[8, 1] > lms[6, 1]
            and lms[12, 1] > lms[10, 1]
            and lms[16, 1] > lms[14, 1]
            and lms[20, 1] > lms[18, 1]
        )

    @staticmethod
    def pinch_distance(hand_obs) -> float:
        lms = hand_obs.landmarks_norm
        return float(np.linalg.norm(lms[4, :2] - lms[8, :2]))

    @staticmethod
    def index_distance(left_hand, right_hand) -> float:
        """Distance between the two index fingertips (landmark 8)."""
        li = left_hand.landmarks_norm[8, :2]
        ri = right_hand.landmarks_norm[8, :2]
        return float(np.linalg.norm(li - ri))

    def detect_dual_from_observations(self, observations) -> str | None:
        """Run dual-hand detection using any two visible hands.

        This avoids failures when handedness labels are noisy.
        """
        if not observations or len(observations) < 2:
            self._last_dual = None
            self._last_zoom_dist = None
            self._zoom_history.clear()
            return None

        pair = sorted(observations, key=lambda h: float(h.landmarks_norm[0, 0]))[:2]
        left_like, right_like = pair[0], pair[1]
        return self.detect_dual(left_like, right_like)

    def detect_dual(self, left_hand, right_hand) -> str | None:
        if left_hand is None or right_hand is None:
            self._last_dual = None
            self._last_zoom_dist = None
            self._zoom_history.clear()
            return None

        # Default mode: zoom from two-hand index fingertip distance.
        dist = self.index_distance(left_hand, right_hand)
        self._zoom_history.append(dist)
        dist_smooth = float(np.mean(self._zoom_history))

        dual = None
        if self._last_zoom_dist is not None:
            delta = dist_smooth - self._last_zoom_dist
            now = time.perf_counter()
            if (
                now - self._last_zoom_event_time >= config.DUAL_ZOOM_EVENT_COOLDOWN
                and delta >= config.DUAL_ZOOM_DELTA_THRESHOLD
            ):
                dual = "zoom_in"
                self._last_zoom_event_time = now
            elif (
                now - self._last_zoom_event_time >= config.DUAL_ZOOM_EVENT_COOLDOWN
                and delta <= -config.DUAL_ZOOM_DELTA_THRESHOLD
            ):
                dual = "zoom_out"
                self._last_zoom_event_time = now

        # Always update baseline for next frame.
        self._last_zoom_dist = dist_smooth

        self._last_dual = dual
        return dual

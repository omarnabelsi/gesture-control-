"""Calibration workflow for custom gesture templates."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

import config


def normalize_landmarks_xyz(landmarks_xyz: np.ndarray) -> np.ndarray:
    """Normalize 21x3 landmarks to translation + scale invariant vector."""
    centered = landmarks_xyz - landmarks_xyz[0]
    scale = np.linalg.norm(centered, axis=1).max()
    if scale <= 1e-6:
        return centered.reshape(-1)
    return (centered / scale).reshape(-1)


class CalibrationManager:
    def __init__(self, file_path: Path | None = None):
        self._file_path = file_path or config.CALIBRATION_FILE

    def _load(self) -> dict:
        if not self._file_path.exists():
            return {"users": {}}
        try:
            return json.loads(self._file_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {"users": {}}

    def _save(self, data: dict) -> None:
        self._file_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def list_gestures(self, user: str = "default") -> list[str]:
        """List gesture names for a user profile."""
        data = self._load()
        users = data.get("users", {})
        user_obj = users.get(user, {})
        gestures = user_obj.get("gestures", {})
        return sorted(list(gestures.keys()))

    def delete_gesture(self, user: str, gesture_name: str) -> bool:
        """Delete one gesture from a user profile.

        Returns True when a gesture was deleted.
        """
        data = self._load()
        users = data.get("users", {})
        user_obj = users.get(user, {})
        gestures = user_obj.get("gestures", {})
        if gesture_name not in gestures:
            return False
        gestures.pop(gesture_name, None)
        self._save(data)
        return True

    @staticmethod
    def _merged_gesture_list(gestures: dict) -> list[str]:
        """Return sorted unique list from defaults + existing user gestures."""
        merged = list(dict.fromkeys(config.CALIBRATION_GESTURES + list(gestures.keys())))
        return merged

    @staticmethod
    def _select_by_indices(options: list[str], text: str) -> list[str]:
        """Parse comma-separated 1-based indices and return chosen names."""
        picks: list[str] = []
        for tok in text.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if tok.isdigit():
                idx = int(tok)
                if 1 <= idx <= len(options):
                    picks.append(options[idx - 1])
        # Keep order and deduplicate
        return list(dict.fromkeys(picks))

    def _menu(self, gestures: dict) -> list[str] | None:
        """Interactive terminal menu for calibration management.

        Returns:
            list[str]: gesture names to calibrate now.
            None: user chose to exit.
        """
        while True:
            all_names = self._merged_gesture_list(gestures)
            print("\n=== Calibration Menu ===")
            print("Current gestures:")
            for i, name in enumerate(all_names, start=1):
                count = len(gestures.get(name, []))
                print(f"  {i}. {name} (samples: {count})")
            print("\nOptions:")
            print("  1) Calibrate all listed gestures")
            print("  2) Calibrate selected gestures")
            print("  3) Add a new gesture")
            print("  4) Rename a gesture")
            print("  5) Delete a gesture")
            print("  6) Exit")

            choice = input("Choose option [1-6]: ").strip()

            if choice == "1":
                return all_names

            if choice == "2":
                sel = input("Enter gesture numbers (e.g. 1,3,5): ").strip()
                picked = self._select_by_indices(all_names, sel)
                if picked:
                    return picked
                print("No valid selection. Try again.")
                continue

            if choice == "3":
                new_name = input("New gesture name: ").strip()
                if not new_name:
                    print("Gesture name cannot be empty.")
                    continue
                if new_name not in gestures:
                    gestures[new_name] = []
                print(f"Added '{new_name}'.")
                return [new_name]

            if choice == "4":
                sel = input("Enter number of gesture to rename: ").strip()
                picked = self._select_by_indices(all_names, sel)
                if not picked:
                    print("Invalid selection.")
                    continue
                old_name = picked[0]
                new_name = input(f"Rename '{old_name}' to: ").strip()
                if not new_name:
                    print("New name cannot be empty.")
                    continue
                if new_name in gestures and new_name != old_name:
                    print("That gesture already exists.")
                    continue
                gestures[new_name] = gestures.pop(old_name, [])
                print(f"Renamed '{old_name}' -> '{new_name}'.")
                return [new_name]

            if choice == "5":
                sel = input("Enter number(s) of gestures to delete: ").strip()
                picked = self._select_by_indices(all_names, sel)
                if not picked:
                    print("No valid selection.")
                    continue
                confirm = input(f"Delete {picked}? [y/N]: ").strip().lower()
                if confirm != "y":
                    print("Delete cancelled.")
                    continue
                for name in picked:
                    gestures.pop(name, None)
                print("Deleted selected gesture(s).")
                continue

            if choice == "6":
                return None

            print("Unknown option. Please choose 1-6.")

    def run(self, camera, tracker, user: str = "default", debug: bool = True):
        """Guide the user through gesture calibration and save templates."""
        data = self._load()
        users = data.setdefault("users", {})
        user_obj = users.setdefault(user, {"gestures": {}})
        gestures = user_obj.setdefault("gestures", {})

        to_calibrate = self._menu(gestures)
        if to_calibrate is None:
            self._save(data)
            print("Calibration cancelled.")
            return

        cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL)
        if config.FULLSCREEN:
            cv2.setWindowProperty(
                config.WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
            )

        for gesture_name in to_calibrate:
            samples: list[list[float]] = []
            phase_start = time.perf_counter()

            # Countdown before capture.
            while True:
                frame, proc = camera.read()
                if frame is None:
                    break
                observations = tracker.process(proc)
                now = time.perf_counter()
                remain = config.CALIBRATION_COUNTDOWN_SEC - (now - phase_start)
                frame = cv2.resize(frame, (config.CAPTURE_WIDTH, config.CAPTURE_HEIGHT))

                if debug:
                    tracker.draw(frame, observations, debug=True)

                cv2.putText(
                    frame,
                    f"Prepare: {gesture_name}",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 220, 255),
                    2,
                )
                cv2.putText(
                    frame,
                    f"Starting in: {max(0.0, remain):.1f}s",
                    (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 255, 255),
                    2,
                )
                cv2.imshow(config.WINDOW_NAME, frame)
                if (cv2.waitKey(1) & 0xFF) == 27:
                    return
                if remain <= 0:
                    break

            while len(samples) < config.CALIBRATION_SAMPLES_PER_GESTURE:
                frame, proc = camera.read()
                if frame is None:
                    break
                observations = tracker.process(proc)
                frame = cv2.resize(frame, (config.CAPTURE_WIDTH, config.CAPTURE_HEIGHT))

                right_hand = next((h for h in observations if h.handedness == "Right"), None)
                hand_for_capture = right_hand or (observations[0] if observations else None)
                if hand_for_capture is not None:
                    vec = normalize_landmarks_xyz(hand_for_capture.landmarks_norm)
                    samples.append(vec.tolist())

                if debug:
                    tracker.draw(frame, observations, debug=True)

                cv2.putText(
                    frame,
                    f"Capture: {gesture_name}",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (50, 255, 80),
                    2,
                )
                cv2.putText(
                    frame,
                    f"Samples: {len(samples)}/{config.CALIBRATION_SAMPLES_PER_GESTURE}",
                    (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 255, 255),
                    2,
                )
                cv2.imshow(config.WINDOW_NAME, frame)
                if (cv2.waitKey(1) & 0xFF) == 27:
                    return

            gestures[gesture_name] = samples

        self._save(data)
        print(f"Calibration saved to {self._file_path}")

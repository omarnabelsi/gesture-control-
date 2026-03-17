"""Camera manager for high-FPS capture + resized processing frames."""

import os

import cv2
import numpy as np

import config


class CameraManager:
    """Capture at high resolution and provide a small processing frame."""

    def __init__(self):
        self._cap = self._open_camera()
        self._read_fail_count = 0

    def _configure(self, cap: cv2.VideoCapture) -> None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAPTURE_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAPTURE_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, config.TARGET_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if config.AUTOFOCUS:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)

    def _open_camera(self) -> cv2.VideoCapture:
        # On Windows, DirectShow is usually more stable than MSMF for OpenCV.
        backends = []
        if os.name == "nt":
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF]
        backends.append(0)

        for backend in backends:
            cap = cv2.VideoCapture(config.CAMERA_INDEX, backend)
            self._configure(cap)
            if cap.isOpened():
                return cap
            cap.release()

        raise RuntimeError(
            "Cannot open webcam device. Close other camera apps and try again."
        )

    @property
    def process_size(self) -> tuple[int, int]:
        return config.PROCESS_WIDTH, config.PROCESS_HEIGHT

    def read(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        ret, frame = self._cap.read()
        if not ret:
            self._read_fail_count += 1
            if self._read_fail_count == 1:
                print("Camera read failed. The camera may be in use by another app.")
            return None, None
        self._read_fail_count = 0
        frame = cv2.flip(frame, 1)
        proc = cv2.resize(frame, (config.PROCESS_WIDTH, config.PROCESS_HEIGHT))
        return frame, proc

    def release(self):
        self._cap.release()

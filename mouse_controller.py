"""OS control layer with side-specific actions and smooth cursor behavior."""

from __future__ import annotations

import math
import time

import numpy as np
import pyautogui

import config
from utils import get_screen_size

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0


class MouseController:
    def __init__(self, cooldown: float | None = None, draw_mode: bool = False):
        self._screen_w, self._screen_h = get_screen_size()
        self._cooldown = (
            config.DISCRETE_ACTION_COOLDOWN if cooldown is None else float(cooldown)
        )
        self._last_action = 0.0
        self._dragging = False
        self._draw_mode = bool(draw_mode)
        self._prev_x: float | None = None
        self._prev_y: float | None = None

    def get_interaction_box(self, cam_w: int, cam_h: int) -> tuple[int, int, int, int]:
        x1 = int(cam_w * config.INTERACTION_MARGIN_X)
        y1 = int(cam_h * config.INTERACTION_MARGIN_Y)
        x2 = int(cam_w * (1.0 - config.INTERACTION_MARGIN_X))
        y2 = int(cam_h * (1.0 - config.INTERACTION_MARGIN_Y))
        return x1, y1, x2, y2

    def execute_right(self, gesture: str, hand_obs, cam_w: int, cam_h: int):
        if gesture == "move" and hand_obs is not None:
            self._move_cursor(hand_obs, cam_w, cam_h)
            return
        if not self._allow_action():
            return
        if gesture == "click":
            self._end_drag()
            pyautogui.click()
        elif gesture == "tab_next":
            pyautogui.hotkey("ctrl", "tab")
        elif gesture == "tab_prev":
            pyautogui.hotkey("ctrl", "shift", "tab")

    def execute_left(self, gesture: str):
        if not self._allow_action():
            return
        if gesture == "drag":
            self._start_drag()
        elif gesture == "drop":
            self._end_drag()
        elif gesture == "scroll":
            pyautogui.scroll(config.SCROLL_AMOUNT)
        elif gesture == "scroll_down":
            pyautogui.scroll(-config.SCROLL_AMOUNT)
        elif gesture == "volume_up":
            pyautogui.press("volumeup")
        elif gesture == "volume_down":
            pyautogui.press("volumedown")
        elif gesture == "tab_next":
            pyautogui.hotkey("alt", "tab")

    def execute_dual(self, gesture: str | None):
        if gesture is None:
            return
        if gesture == "zoom_in":
            # Ctrl+'=' is more reliable than Ctrl+'+' across keyboard layouts.
            pyautogui.hotkey("ctrl", "=")
        elif gesture == "zoom_out":
            pyautogui.hotkey("ctrl", "-")

    @property
    def draw_mode(self) -> bool:
        return self._draw_mode

    @property
    def mode_text(self) -> str:
        return "Draw" if self._draw_mode else "Active"

    def _allow_action(self) -> bool:
        now = time.time()
        if now - self._last_action < self._cooldown:
            return False
        self._last_action = now
        return True

    def _depth_multiplier(self, depth: float) -> float:
        if not config.USE_DEPTH_SCALING:
            return 1.0
        t = float(
            np.interp(
                depth,
                [config.DEPTH_NEAR, config.DEPTH_FAR],
                [0.0, 1.0],
            )
        )
        return float(
            np.interp(
                t,
                [0.0, 1.0],
                [config.DEPTH_MULTIPLIER_NEAR, config.DEPTH_MULTIPLIER_FAR],
            )
        )

    def _move_cursor(self, hand_obs, cam_w: int, cam_h: int):
        ix, iy = float(hand_obs.landmarks_px[8][0]), float(hand_obs.landmarks_px[8][1])
        x1, y1, x2, y2 = self.get_interaction_box(cam_w, cam_h)

        target_x = float(np.interp(ix, [x1, x2], [0.0, self._screen_w]))
        target_y = float(np.interp(iy, [y1, y2], [0.0, self._screen_h]))

        gain = config.SENSITIVITY_MULTIPLIER * self._depth_multiplier(hand_obs.depth)
        center_x, center_y = self._screen_w * 0.5, self._screen_h * 0.5
        target_x = center_x + (target_x - center_x) * gain
        target_y = center_y + (target_y - center_y) * gain
        target_x = max(0.0, min(self._screen_w - 1.0, target_x))
        target_y = max(0.0, min(self._screen_h - 1.0, target_y))

        if self._prev_x is not None:
            dx = target_x - self._prev_x
            dy = target_y - self._prev_y
            speed = math.hypot(dx, dy)
            alpha = float(
                np.interp(
                    speed,
                    [0.0, config.SMOOTH_SPEED_SCALE],
                    [config.SMOOTH_ALPHA_SLOW, config.SMOOTH_ALPHA_FAST],
                )
            )
            step_x = max(-config.MAX_CURSOR_STEP, min(config.MAX_CURSOR_STEP, alpha * dx))
            step_y = max(-config.MAX_CURSOR_STEP, min(config.MAX_CURSOR_STEP, alpha * dy))
            target_x = self._prev_x + step_x
            target_y = self._prev_y + step_y

        self._prev_x, self._prev_y = target_x, target_y
        pyautogui.moveTo(int(target_x), int(target_y), _pause=False)

    def _toggle_drag(self):
        if self._dragging:
            pyautogui.mouseUp()
            self._dragging = False
        else:
            pyautogui.mouseDown()
            self._dragging = True

    def _start_drag(self):
        if not self._dragging:
            pyautogui.mouseDown()
            self._dragging = True

    def _end_drag(self):
        if self._dragging:
            pyautogui.mouseUp()
            self._dragging = False

    def release(self):
        self._end_drag()

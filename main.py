"""Hand Gesture Computer Control entry point.

Modes:
    python main.py                    -> dual-hand real-time control
    python main.py --calibrate        -> record custom gestures to gestures.json
    python main.py --record           -> dataset recorder
    python main.py --train            -> model trainer
"""

from __future__ import annotations

import argparse

import config


def _draw_3d_stroke(canvas, p1: tuple[int, int], p2: tuple[int, int], hue: float, speed: float):
    import cv2
    import numpy as np

    hue_u8 = int(hue % 180)
    hsv = np.uint8([[[hue_u8, 230, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    color = (int(bgr[0]), int(bgr[1]), int(bgr[2]))
    shadow = (max(0, color[0] - 150), max(0, color[1] - 150), max(0, color[2] - 150))

    # Faster motion produces thicker strokes for a paint-like feel.
    thickness = max(3, min(14, int(3 + speed * 0.045)))

    # Pseudo-3D effect: drop shadow + colored core + highlight ridge.
    cv2.line(canvas, (p1[0] + 3, p1[1] + 3), (p2[0] + 3, p2[1] + 3), shadow, thickness + 4)
    cv2.line(canvas, p1, p2, color, thickness)
    cv2.line(canvas, (p1[0] - 1, p1[1] - 1), (p2[0] - 1, p2[1] - 1), (245, 245, 245), max(1, thickness // 3))


def _draw_interaction_box(frame, controller, proc_w: int, proc_h: int):
    import cv2

    if not config.SHOW_INTERACTION_BOX:
        return
    x1, y1, x2, y2 = controller.get_interaction_box(proc_w, proc_h)
    disp_h, disp_w = frame.shape[:2]
    sx = disp_w / float(proc_w)
    sy = disp_h / float(proc_h)
    cv2.rectangle(
        frame,
        (int(x1 * sx), int(y1 * sy)),
        (int(x2 * sx), int(y2 * sy)),
        (0, 165, 255),
        2,
    )


def _pick_hands(observations):
    left = next((h for h in observations if h.handedness == "Left"), None)
    right = next((h for h in observations if h.handedness == "Right"), None)

    # Keep unknown-labeled detections for fallback assignment.
    unknown = [h for h in observations if h.handedness not in {"Left", "Right"}]

    # If both sides are unknown, use horizontal position fallback.
    if left is None and right is None and observations:
        sorted_hands = sorted(observations, key=lambda o: float(o.landmarks_px[:, 0].mean()))
        if len(sorted_hands) == 1:
            right = sorted_hands[0]
        else:
            left, right = sorted_hands[0], sorted_hands[-1]
        return left, right

    # Fill only truly missing side(s) from unknown detections.
    if right is None and unknown:
        right = unknown[0]
    if left is None and len(unknown) > 1:
        left = unknown[1]

    # Prevent assigning the same observation object to both sides.
    if left is right:
        left = None

    return left, right


def run_inference(
    debug: bool = False,
    zoom: bool = False,
    user: str = "default",
    draw_mode: bool = False,
):
    import cv2
    import numpy as np
    import pyautogui

    from camera_manager import CameraManager
    from gesture_recognizer import GestureRecognizer
    from hand_tracker import HandTracker
    from mouse_controller import MouseController
    from performance_monitor import PerformanceMonitor

    camera = CameraManager()
    tracker = HandTracker(zoom_crop=zoom)
    recognizer = GestureRecognizer(user=user)
    controller = MouseController(draw_mode=draw_mode)
    monitor = PerformanceMonitor()

    proc_w, proc_h = camera.process_size
    screen_w, screen_h = pyautogui.size()

    cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL)
    if config.FULLSCREEN:
        cv2.setWindowProperty(
            config.WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
        )

    frame_idx = 0
    latest_observations = []
    right_gesture = "No hand"
    left_gesture = "No hand"
    draw_canvas = np.full((screen_h, screen_w, 3), 255, dtype=np.uint8)
    draw_prev_pt = None
    draw_hue = 0.0

    print("Running dual-hand control. Press ESC to exit.")

    while True:
        frame, proc = camera.read()
        if frame is None:
            print("Stopping: no camera frame available.")
            break
        display = cv2.resize(frame, (screen_w, screen_h))
        frame_idx += 1

        # Run MediaPipe every Nth frame for performance.
        if frame_idx % max(1, config.FRAME_SKIP) == 0:
            latest_observations = tracker.process(proc)

        left_hand, right_hand = _pick_hands(latest_observations)

        right_conf = 0.0
        left_conf = 0.0
        if right_hand is not None:
            right_gesture, right_conf = recognizer.recognize(right_hand)
            if controller.draw_mode:
                right_gesture = "draw"
            else:
                if right_gesture not in {"move", "click"}:
                    right_gesture = "move"
                controller.execute_right(right_gesture, right_hand, proc_w, proc_h)
        else:
            right_gesture = "No hand"

        if left_hand is not None:
            left_gesture, left_conf = recognizer.recognize(left_hand)
            if left_gesture in {"drag", "drop", "scroll", "scroll_down", "volume_up", "volume_down"}:
                controller.execute_left(left_gesture)
        else:
            left_gesture = "No hand"

        dual_gesture = recognizer.detect_dual_from_observations(latest_observations)
        controller.execute_dual(dual_gesture)

        if controller.draw_mode and right_hand is not None:
            ix, iy = right_hand.landmarks_px[8]
            draw_x = int((float(ix) / float(proc_w)) * float(screen_w))
            draw_y = int((float(iy) / float(proc_h)) * float(screen_h))
            draw_x = max(0, min(screen_w - 1, draw_x))
            draw_y = max(0, min(screen_h - 1, draw_y))
            if draw_prev_pt is not None:
                dx = draw_x - draw_prev_pt[0]
                dy = draw_y - draw_prev_pt[1]
                speed = float((dx * dx + dy * dy) ** 0.5)
                _draw_3d_stroke(draw_canvas, draw_prev_pt, (draw_x, draw_y), draw_hue, speed)
                draw_hue = (draw_hue + 2.8 + min(8.0, speed * 0.04)) % 180.0
            draw_prev_pt = (draw_x, draw_y)
        else:
            draw_prev_pt = None

        if controller.draw_mode:
            display = draw_canvas.copy()
            cv2.putText(
                display,
                "Draw Mode: move right index finger to draw | Press 2 to clear",
                (12, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (40, 40, 40),
                2,
            )
        else:
            # Landmarks are shown by default; debug enables extra diagnostics text.
            tracker.draw(display, latest_observations, debug=config.SHOW_LANDMARKS_DEFAULT)
            _draw_interaction_box(display, controller, proc_w, proc_h)
            display = cv2.addWeighted(display, 1.0, draw_canvas, 0.3, 0.0)

        if debug:
            y = 154
            for obs in latest_observations:
                cv2.putText(
                    display,
                    f"{obs.handedness} z={obs.depth:.3f}",
                    (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (220, 220, 220),
                    2,
                )
                y += 30
            cv2.putText(
                display,
                f"Conf R/L: {right_conf:.2f}/{left_conf:.2f}",
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (220, 220, 220),
                2,
            )
            if dual_gesture:
                cv2.putText(
                    display,
                    f"Dual: {dual_gesture}",
                    (10, y + 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (120, 250, 255),
                    2,
                )

        monitor.tick()
        monitor.draw(display, right_gesture, left_gesture, controller.mode_text)

        cv2.imshow(config.WINDOW_NAME, display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("2") and controller.draw_mode:
            draw_canvas.fill(255)
            draw_prev_pt = None
        if key == 27:
            break

    controller.release()
    tracker.close()
    camera.release()
    cv2.destroyAllWindows()


def run_calibration(user: str, debug: bool, zoom: bool):
    import cv2

    from calibration_manager import CalibrationManager
    from camera_manager import CameraManager
    from hand_tracker import HandTracker

    camera = CameraManager()
    tracker = HandTracker(zoom_crop=zoom)
    calibration = CalibrationManager()
    print("Calibration mode. Press ESC any time to stop.")
    try:
        calibration.run(camera, tracker, user=user, debug=debug)
    finally:
        tracker.close()
        camera.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Dual-hand gesture control")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--record", action="store_true", help="Open dataset recorder")
    group.add_argument("--train", action="store_true", help="Train gesture model")
    group.add_argument("--from-images", action="store_true", help="Extract landmarks from image dataset")
    group.add_argument("--from-hagrid-json", action="store_true", help="Extract landmarks from HaGRID JSON")
    group.add_argument("--calibrate", action="store_true", help="Calibrate custom gestures")
    group.add_argument("--run-control", action="store_true", help="Run control loop directly")

    parser.add_argument("--images-root", default=None)
    parser.add_argument("--json-dir", default=None)
    parser.add_argument("--max-per-class", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--zoom", action="store_true")
    parser.add_argument("--draw-mode", action="store_true", help="Start in hand-draw mode")
    parser.add_argument("--user", default="default", help="Profile name for gestures.json")
    args = parser.parse_args()

    if args.record:
        from dataset_recorder import record

        record()
    elif args.train:
        from train_model import train

        train(epochs=args.epochs, lr=args.lr, batch_size=args.batch)
    elif args.from_images:
        if not args.images_root:
            parser.error("--from-images requires --images-root PATH")
        from image_dataset_to_csv import extract_landmarks_from_images

        extract_landmarks_from_images(root=args.images_root, max_per_class=args.max_per_class)
    elif args.from_hagrid_json:
        if not args.json_dir:
            parser.error("--from-hagrid-json requires --json-dir PATH")
        from hagrid_json_to_csv import extract_landmarks_from_json

        extract_landmarks_from_json(json_dir=args.json_dir, max_per_class=args.max_per_class)
    elif args.calibrate:
        run_calibration(user=args.user, debug=args.debug, zoom=args.zoom)
    elif args.run_control:
        run_inference(debug=args.debug, zoom=args.zoom, user=args.user, draw_mode=args.draw_mode)
    else:
        from launcher_ui import run_launcher

        run_launcher()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Exited by user.")

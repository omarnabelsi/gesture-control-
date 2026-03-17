"""Central configuration for gesture control runtime tuning."""

from pathlib import Path

# Camera / processing
CAMERA_INDEX = 0
CAPTURE_WIDTH = 1280
CAPTURE_HEIGHT = 720
PROCESS_WIDTH = 640
PROCESS_HEIGHT = 480
TARGET_FPS = 60
AUTOFOCUS = True
FULLSCREEN = True

# Tracking
MAX_NUM_HANDS = 2
MODEL_COMPLEXITY = 0
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5
FRAME_SKIP = 2
ZOOM_CROP = False
ZOOM_CROP_RATIO = 0.80
# Webcam frames are mirrored for user-friendly control.
# MediaPipe handedness can appear inverted on mirrored input, so swap labels.
SWAP_HANDEDNESS_ON_MIRROR = True

# Cursor behavior
SENSITIVITY_MULTIPLIER = 1.15
INTERACTION_MARGIN_X = 0.0
INTERACTION_MARGIN_Y = 0.0
SMOOTH_ALPHA_SLOW = 0.10
SMOOTH_ALPHA_FAST = 0.80
SMOOTH_SPEED_SCALE = 360.0
MAX_CURSOR_STEP = 80.0
DISCRETE_ACTION_COOLDOWN = 0.25
SCROLL_AMOUNT = 55

# Optional depth-based speed scaling
USE_DEPTH_SCALING = True
DEPTH_NEAR = -0.12
DEPTH_FAR = -0.02
DEPTH_MULTIPLIER_NEAR = 1.35
DEPTH_MULTIPLIER_FAR = 0.85

# Gesture calibration / matching
CALIBRATION_FILE = Path(__file__).with_name("gestures.json")
CALIBRATION_GESTURES = [
    "click",
    "drag",
    "drop",
    "scroll",
    "scroll_down",
    "volume_up",
    "volume_down",
]
CALIBRATION_COUNTDOWN_SEC = 2.0
CALIBRATION_SAMPLES_PER_GESTURE = 30
CUSTOM_MATCH_THRESHOLD = 0.18

# Dual-hand zoom gesture tuning
# New default: no pinch required. Keep both hands visible and move them
# apart/together to zoom using index-fingertip distance.
DUAL_ZOOM_GESTURE = "index_distance"
DUAL_ZOOM_DELTA_THRESHOLD = 0.010
DUAL_ZOOM_SMOOTH_WINDOW = 4
DUAL_ZOOM_EVENT_COOLDOWN = 0.16

# UI
WINDOW_NAME = "Gesture Control"
SHOW_INTERACTION_BOX = True
SHOW_LANDMARKS_DEFAULT = True

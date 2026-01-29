# config.py
# =========================
# User-tunable parameters
# =========================
VIDEO_PATH = "test_video8.mp4"
MODEL_PATH = "yolo11n.pt"
CUDA_DEVICE = 0

# MediaPipe PoseLandmarker model (Tasks API)
POSE_MODEL_PATH = "pose_landmarker_full.task"
POSE_PAD_FRACTION = 0.2
POSE_VIS_THRESH = 0.40
POSE_EVERY_N_FRAMES = 2  # run pose every N frames

# Drawing controls
DRAW_POSE = True
SHOW = True
SAVE_OUT = True
OUT_PATH = "gesture_recognition.mp4"

# OPTIONAL: canonical debug window (we are switching to normalized for logic)
SHOW_CANONICAL_VIEW = False

# YOLO detection thresholds
CONF_MATCH = 0.25
CONF_SPAWN = 0.60
IOU_NMS = 0.5

# Person filtering
PERSON_CLASS_ID = 0
MIN_BOX_AREA = 1200
MIN_H = 40

# ByteTrack tuning
TRACK_BUFFER_FRAMES = 60
MIN_MATCHING_THRESHOLD = 0.80
TRACK_ACTIVATION_THRESHOLD = CONF_SPAWN

# Track age + pose-locking
MIN_TRACK_AGE_FOR_POSE = 5
SMOOTHING_ALPHA = 0.5

# Gesture-relevant indices (upper body)
UPPER_BODY_LANDMARKS = {11, 12, 13, 14, 15, 16, 23, 24}

POSE_CONNECTIONS_UPPER = [
    (11, 13), (13, 15),  # left arm
    (12, 14), (14, 16),  # right arm
    (11, 12),            # shoulders
    (11, 23), (12, 24),  # torso reference
    (23, 24),            # hips
]

# =========================
# Gesture feature extraction (normalized-only)
# =========================
FEATURE_DT_EPS = 1e-6
FEATURE_VEL_CLIP = None
FEATURE_REQUIRE_NOSE_FOR_HEAD_TESTS = True

# =========================
# Gesture buffering (temporal window)
# =========================
GESTURE_WINDOW_SEC = 1.2
GESTURE_BUFFER_MARGIN = 0.30  # extra margin to avoid edge effects
GESTURE_MIN_SAMPLES = 6

# =========================
# Gesture grammar defaults
# =========================
GRAMMAR_MOST_OF_RATIO = 0.70
GRAMMAR_STABLE_TOL = 0.06
GRAMMAR_STABLE_REF = "median"
GRAMMAR_DT_EPS = 1e-6

# =========================
# Reversal tuning (slower waving support)
# =========================
GRAMMAR_REVERSAL_MIN_STEP = 0.003
GRAMMAR_REVERSAL_MIN_AMP = 0.06
GRAMMAR_MIN_RANGE_FOR_REVERSALS = 0.08
GRAMMAR_REVERSAL_SMOOTH_K = 2

GRAMMAR_TREND_MIN_DELTA = 0.005
GRAMMAR_TREND_RATIO = 0.45
GRAMMAR_TREND_NET_DELTA = 0.08
# Trend mutual exclusivity gates
GRAMMAR_TREND_NET_MIN = 0.03     # minimum |net| over window to call a trend (norm units)
GRAMMAR_TREND_MARGIN_MIN = 0.20  # minimum dominance between rise vs fall fractions
GRAMMAR_TREND_LOOKBACK_SEC = 0.4

# =========================
# Grammar testing / printing
# =========================
TEST_PRINT_EVERY_POSE = True
TEST_PRINT_PERIOD_SEC = 0.25

# =========================
# HELP (waving) thresholds
# =========================
HELP_ABOVE_RATIO = 0.6              # MOST_OF ratio to consider "up"
HELP_ABOVE_SHOULDER_MARGIN = 0.5    # in normalized y units (y_down), wrist_y_rel_sh < -margin
HELP_REVERSALS_MIN = 2
HELP_REVERSALS_STRONG = 3

# =========================
# POINTING thresholds
# =========================
POINT_STRAIGHT_ERR_MAX_DEG = 22.0
POINT_STRAIGHT_RATIO = 0.75          # MOST_OF the window straight
POINT_DIR_MIN_MAG = 0.06             # median |dx| must exceed this
POINT_REQUIRE_ELBOW_STABLE = True
POINT_ELBOW_STABLE_TOL_DEG = 4.5
POINT_ELBOW_STABLE_RATIO = 0.8     # fraction of window that must be “stable enough”
POINT_DIR_SIGN_RATIO = 0.70     # 70% of valid frames must agree on sign
POINT_MIN_VALID = 6             # keep

# =========================
# Gesture state (latching)
# =========================
GESTURE_HOLD_SEC = 0.15
GESTURE_LATCH_SEC = 0.6              # keep a detected gesture visible for at least this long
GESTURE_COOLDOWN_SEC = 0.35           # block switching to other gestures during this time
GESTURE_PRINT_ON_CHANGE = True


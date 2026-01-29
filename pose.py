# pose.py
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Tune these safely without changing the pipeline behavior
_MAX_CROP_SIDE = 320          # downscale big crops to speed up pose
_MIN_CROP_SIDE = 40           # ignore tiny crops (usually useless / noisy)


def create_pose_landmarker(model_path: str):
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,  # per-person crops
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


def _maybe_downscale(crop_bgr: np.ndarray, max_side: int):
    """Downscale crop to max_side (keeping aspect). Returns resized crop (BGR)."""
    h, w = crop_bgr.shape[:2]
    if max(h, w) <= max_side:
        return crop_bgr
    scale = float(max_side) / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(crop_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)


def detect_pose_on_crop(landmarker, crop_bgr: np.ndarray):
    """
    Returns normalized landmarks in the *crop reference frame*:
      norm = [(x,y,vis)] where x,y in [0..1]

    Faster version:
      - downscales large crops
      - avoids cv2.cvtColor (often faster to slice + contiguous copy)
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return None

    h, w = crop_bgr.shape[:2]
    if h < _MIN_CROP_SIDE or w < _MIN_CROP_SIDE:
        return None

    crop_bgr = _maybe_downscale(crop_bgr, _MAX_CROP_SIDE)

    # BGR -> RGB (fast) + ensure contiguous memory for MediaPipe
    crop_rgb = np.ascontiguousarray(crop_bgr[..., ::-1])

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb)
    result = landmarker.detect(mp_image)
    if not result.pose_landmarks:
        return None

    lms = result.pose_landmarks[0]
    # build list without extra overhead
    return [(float(lm.x), float(lm.y), float(getattr(lm, "visibility", 1.0))) for lm in lms]


def norm_to_frame_pixels(norm_pts, xyxy_crop, crop_shape):
    if norm_pts is None:
        return None
    x1, y1, x2, y2 = map(int, xyxy_crop)
    ch, cw = crop_shape[:2]
    out = []
    for (nx, ny, vis) in norm_pts:
        fx = int(nx * cw) + x1
        fy = int(ny * ch) + y1
        out.append((fx, fy, vis))
    return out


def canonicalize_body_frame(norm_pts, left_shoulder=11, right_shoulder=12, eps=1e-6):
    if norm_pts is None:
        return None

    pL = np.array(norm_pts[left_shoulder][:2], dtype=np.float32)
    pR = np.array(norm_pts[right_shoulder][:2], dtype=np.float32)
    mid = 0.5 * (pL + pR)
    d = np.linalg.norm(pR - pL) + eps

    v = (pR - pL) / d
    ang = np.arctan2(v[1], v[0])
    c, s = np.cos(-ang), np.sin(-ang)
    R = np.array([[c, -s], [s, c]], dtype=np.float32)

    out = []
    for (nx, ny, vis) in norm_pts:
        p = np.array([nx, ny], dtype=np.float32)
        p = (p - mid) / d
        p = R @ p
        out.append((float(p[0]), float(p[1]), float(vis)))
    return out

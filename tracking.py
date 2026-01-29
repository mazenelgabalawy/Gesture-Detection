# tracking.py
import inspect
from collections import defaultdict
import numpy as np
import supervision as sv

from config import (
    TRACK_BUFFER_FRAMES,
    MIN_MATCHING_THRESHOLD,
    TRACK_ACTIVATION_THRESHOLD,
    PERSON_CLASS_ID,
    CONF_MATCH,
    MIN_BOX_AREA,
    MIN_H,
)

def make_tracker():
    """
    Create a supervision ByteTrack tracker with tunable params *if supported*.
    """
    try:
        sig = inspect.signature(sv.ByteTrack)
        kwargs = {}

        for name, val in [
            ("lost_track_buffer", TRACK_BUFFER_FRAMES),
            ("track_buffer", TRACK_BUFFER_FRAMES),
            ("minimum_matching_threshold", MIN_MATCHING_THRESHOLD),
            ("matching_threshold", MIN_MATCHING_THRESHOLD),
            ("track_activation_threshold", TRACK_ACTIVATION_THRESHOLD),
            ("activation_threshold", TRACK_ACTIVATION_THRESHOLD),
            ("frame_rate", 30),
        ]:
            if name in sig.parameters:
                kwargs[name] = val

        if kwargs:
            print(f"[INFO] Creating sv.ByteTrack with args: {kwargs}")
            return sv.ByteTrack(**kwargs)

        print("[INFO] sv.ByteTrack init has no recognized tunable args in this version. Using defaults.")
        return sv.ByteTrack()

    except Exception as e:
        print(f"[WARN] Could not introspect sv.ByteTrack signature ({e}). Using defaults.")
        return sv.ByteTrack()


def filter_person_detections(boxes, conf, cls):
    """
    Even if YOLO is restricted to classes=[0], keep this as a cheap guardrail.
    """
    if len(boxes) == 0:
        return boxes, conf

    m = (cls == PERSON_CLASS_ID) & (conf >= CONF_MATCH)
    boxes, conf = boxes[m], conf[m]
    if len(boxes) == 0:
        return boxes, conf

    w = (boxes[:, 2] - boxes[:, 0]).clip(min=1.0)
    h = (boxes[:, 3] - boxes[:, 1]).clip(min=1.0)
    area = w * h

    m2 = (area >= MIN_BOX_AREA) & (h >= MIN_H)
    return boxes[m2], conf[m2]


def smooth_bbox(prev_xyxy, new_xyxy, alpha=0.75):
    if prev_xyxy is None:
        return new_xyxy.astype(np.float32)
    return (alpha * prev_xyxy + (1.0 - alpha) * new_xyxy).astype(np.float32)


def clamp_xyxy(xyxy, W, H):
    x1, y1, x2, y2 = xyxy
    x1 = float(np.clip(x1, 0, W - 1))
    y1 = float(np.clip(y1, 0, H - 1))
    x2 = float(np.clip(x2, 0, W - 1))
    y2 = float(np.clip(y2, 0, H - 1))
    x1, x2 = (x1, x2) if x1 <= x2 else (x2, x1)
    y1, y2 = (y1, y2) if y1 <= y2 else (y2, y1)
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def pad_xyxy(xyxy, W, H, pad_frac=0.2):
    x1, y1, x2, y2 = xyxy.astype(np.float32)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = bw * pad_frac
    py = bh * pad_frac
    return clamp_xyxy(np.array([x1 - px, y1 - py, x2 + px, y2 + py], dtype=np.float32), W, H)


def update_track_state(tracked, frame_idx, W, H, locked_bbox, last_seen_frame, track_age, track_missed, smoothing_alpha):
    """
    Updates:
      - locked_bbox (smoothed bbox)
      - track_age (consecutive seen frames)
      - track_missed (consecutive missed frames)
      - last_seen_frame
    Returns:
      - seen_tids (set)
    """
    seen_tids = set()

    if tracked is not None and tracked.tracker_id is not None and len(tracked) > 0:
        for xyxy, tid in zip(tracked.xyxy, tracked.tracker_id):
            tid = int(tid)
            seen_tids.add(tid)

            xyxy = clamp_xyxy(xyxy.astype(np.float32), W, H)

            if last_seen_frame.get(tid, None) == frame_idx - 1:
                track_age[tid] += 1
            else:
                track_age[tid] = 1

            track_missed[tid] = 0
            last_seen_frame[tid] = frame_idx

            locked_bbox[tid] = smooth_bbox(locked_bbox.get(tid, None), xyxy, alpha=smoothing_alpha)

    for tid in list(last_seen_frame.keys()):
        if tid not in seen_tids:
            track_missed[tid] += 1

    return seen_tids

# main_test.py
import cv2
import numpy as np
from collections import defaultdict

from ultralytics import YOLO
import supervision as sv

import config as cfg
from tracking import make_tracker, filter_person_detections, pad_xyxy, update_track_state
from pose import create_pose_landmarker, detect_pose_on_crop
from features import extract_feature_vector
from gesture_buffer import GestureBuffer
from grammar import STABLE, COUNT_REVERSALS, RISING, FALLING, TREND_DECIDE


def _bool_str(v):
    if v is None:
        return "-"
    return "True" if bool(v) else "False"

def _fmt(v, width=12):
    return str(v).ljust(width)

def _stable(window, key):
    return STABLE(window, lambda f: f.get(key, None))

def _reversals(window, key):
    return COUNT_REVERSALS(window, lambda f: f.get(key, None))

# For y_down signals (image coords): up => y decreases => FALLING
def _rising_up_y(window, key):
    return FALLING(window, lambda f: f.get(key, None))

def _falling_down_y(window, key):
    return RISING(window, lambda f: f.get(key, None))


def run():
    model = YOLO(cfg.MODEL_PATH)
    tracker = make_tracker()
    pose_landmarker = create_pose_landmarker(cfg.POSE_MODEL_PATH)

    cap = cv2.VideoCapture(cfg.VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {cfg.VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    track_age = defaultdict(int)
    track_missed = defaultdict(int)
    locked_bbox = {}
    last_seen_frame = {}

    last_pose_norm = {}

    gbuf = GestureBuffer(fps=float(fps), pose_every_n_frames=int(cfg.POSE_EVERY_N_FRAMES))

    frame_idx = 0
    last_print_t = defaultdict(lambda: 0.0)

    print("=== main_test.py: normalized-only grammar debug ===")
    print(f"Video: {cfg.VIDEO_PATH} | FPS: {fps:.2f} | Pose every N frames: {cfg.POSE_EVERY_N_FRAMES}")
    print(f"Window: {cfg.GESTURE_WINDOW_SEC}s | Min samples: {cfg.GESTURE_MIN_SAMPLES}")
    print("Press 'q' to quit.\n")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        # video timestamp (seconds)
        video_t = cap.get(cv2.CAP_PROP_POS_MSEC) * 1e-3

        res = model.predict(
            frame,
            device=cfg.CUDA_DEVICE,
            conf=cfg.CONF_MATCH,
            iou=cfg.IOU_NMS,
            classes=[cfg.PERSON_CLASS_ID],
            verbose=False
        )[0]

        if res.boxes is None or len(res.boxes) == 0:
            det = sv.Detections(
                xyxy=np.zeros((0, 4), dtype=np.float32),
                confidence=np.zeros((0,), dtype=np.float32),
                class_id=np.zeros((0,), dtype=int),
            )
            tracked = tracker.update_with_detections(det)
        else:
            boxes = res.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
            conf = res.boxes.conf.detach().cpu().numpy().astype(np.float32)
            cls  = res.boxes.cls.detach().cpu().numpy().astype(int)
            boxes, conf = filter_person_detections(boxes, conf, cls)

            det = sv.Detections(
                xyxy=boxes,
                confidence=conf,
                class_id=np.zeros(len(boxes), dtype=int),
            )
            tracked = tracker.update_with_detections(det)

        seen_tids = update_track_state(
            tracked=tracked,
            frame_idx=frame_idx,
            W=W,
            H=H,
            locked_bbox=locked_bbox,
            last_seen_frame=last_seen_frame,
            track_age=track_age,
            track_missed=track_missed,
            smoothing_alpha=cfg.SMOOTHING_ALPHA,
        )

        # cleanup long-gone tracks
        for tid in list(last_pose_norm.keys()):
            if tid not in seen_tids and track_missed.get(tid, 0) > cfg.TRACK_BUFFER_FRAMES:
                last_pose_norm.pop(tid, None)
                gbuf.clear_track(tid)

        do_pose = (frame_idx % cfg.POSE_EVERY_N_FRAMES) == 0
        if not do_pose:
            if cfg.SHOW:
                cv2.imshow("main_test (press q)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            continue

        for tid in sorted(seen_tids):
            if track_age.get(tid, 0) < cfg.MIN_TRACK_AGE_FOR_POSE:
                continue

            xyxy = locked_bbox.get(tid, None)
            if xyxy is None:
                continue

            xyxy_pose = pad_xyxy(xyxy, W, H, pad_frac=cfg.POSE_PAD_FRACTION)
            x1, y1, x2, y2 = map(int, xyxy_pose)
            crop = frame[y1:y2, x1:x2]

            norm_pts = detect_pose_on_crop(pose_landmarker, crop)
            if norm_pts is None:
                continue

            last_pose_norm[tid] = norm_pts

            prev = gbuf.last_feat(tid)
            feat = extract_feature_vector(
                t=video_t,
                frame_idx=frame_idx,
                norm_pts=norm_pts,
                prev_feat=prev,
            )
            gbuf.push(tid, feat)

            window = gbuf.window(tid)
            if len(window) < cfg.GESTURE_MIN_SAMPLES:
                continue

            # optional print rate-limit
            if not getattr(cfg, "TEST_PRINT_EVERY_POSE", True):
                period = float(getattr(cfg, "TEST_PRINT_PERIOD_SEC", 0.25))
                if (video_t - last_print_t[tid]) < period:
                    continue
                last_print_t[tid] = video_t

            span = window[-1]["t"] - window[0]["t"]
            
            lookback = cfg.GRAMMAR_TREND_LOOKBACK_SEC
            t_end = window[-1]["t"]
            win_trend = [f for f in window if f["t"] >= (t_end - lookback)]

            trendL = TREND_DECIDE(win_trend, lambda f: f.get("wrist_y_L", None))
            trendR = TREND_DECIDE(win_trend, lambda f: f.get("wrist_y_R", None))
            
            # y_down convention: UP => y decreases => trend label "falling"
            rising_up_L = (trendL["label"] == "falling")
            falling_dn_L = (trendL["label"] == "rising")

            rising_up_R = (trendR["label"] == "falling")
            falling_dn_R = (trendR["label"] == "rising")


            print("\n" + "=" * 86)
            print(f"[tid={tid}] video_t={video_t:.2f}s   window_span={span:.2f}s   n={len(window)}")
            print("=" * 86)
            print(
                _fmt("joint", 14) +
                _fmt("stable") +
                _fmt("rising_up") +
                _fmt("falling_dn") +
                _fmt("above_nose") +
                _fmt("reversals")
            )
            print("-" * 86)

            # wrists (y predicates)
            
            
            print(
                _fmt("wrist_l", 14) +
                _fmt(_bool_str(_stable(window, "wrist_y_L"))) +
                _fmt(_bool_str(rising_up_L)) +
                _fmt(_bool_str(falling_dn_L)) +
                _fmt(_bool_str(window[-1].get("wrist_above_nose_L", None))) +
                _fmt(_reversals(window, "wrist_y_L"))
            )
            print(
                _fmt("wrist_r", 14) +
                _fmt(_bool_str(_stable(window, "wrist_y_R"))) +
                _fmt(_bool_str(rising_up_R)) +
                _fmt(_bool_str(falling_dn_R)) +
                _fmt(_bool_str(window[-1].get("wrist_above_nose_R", None))) +
                _fmt(_reversals(window, "wrist_y_R"))
            )

            # elbows (angle stability)
            print(
                _fmt("elbow_l", 14) +
                _fmt(_bool_str(_stable(window, "elbow_angle_deg_L"))) +
                _fmt("-") + _fmt("-") + _fmt("-") + _fmt("-")
            )
            print(
                _fmt("elbow_r", 14) +
                _fmt(_bool_str(_stable(window, "elbow_angle_deg_R"))) +
                _fmt("-") + _fmt("-") + _fmt("-") + _fmt("-")
            )

            # shoulders (use norm_xy y as stable check)
            print(
                _fmt("shoulder_l", 14) +
                _fmt(_bool_str(STABLE(window, lambda f: f["norm_xy"]["l_sh"][1]))) +
                _fmt("-") + _fmt("-") + _fmt("-") + _fmt("-")
            )
            print(
                _fmt("shoulder_r", 14) +
                _fmt(_bool_str(STABLE(window, lambda f: f["norm_xy"]["r_sh"][1]))) +
                _fmt("-") + _fmt("-") + _fmt("-") + _fmt("-")
            )

        if cfg.SHOW:
            cv2.imshow("main_test (press q)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("\nDone.")


if __name__ == "__main__":
    run()

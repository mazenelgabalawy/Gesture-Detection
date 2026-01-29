# main.py
import cv2
import numpy as np
from collections import defaultdict

from ultralytics import YOLO
import supervision as sv

import config as cfg
from tracking import make_tracker, filter_person_detections, pad_xyxy, update_track_state
from pose import create_pose_landmarker, detect_pose_on_crop
from features import extract_feature_vector
from gesture_pipeline import GesturePipeline
from labels import LABEL_COLORS_BGR, UNKNOWN


def draw_gesture(frame, xyxy, tid: int, label: str):
    x1, y1, x2, y2 = xyxy
    color = LABEL_COLORS_BGR.get(label, (255, 255, 255))
    cv2.putText(frame, f"ID {tid}", (x1, max(0, y1 - 28)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, label, (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


def run():
    # OpenCV small speed boost (harmless)
    try:
        cv2.setUseOptimized(True)
    except Exception:
        pass

    model = YOLO(cfg.MODEL_PATH)
    tracker = make_tracker()
    pose_landmarker = create_pose_landmarker(cfg.POSE_MODEL_PATH)

    cap = cv2.VideoCapture(cfg.VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {cfg.VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = None
    if cfg.SAVE_OUT:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(cfg.OUT_PATH, fourcc, float(fps), (W, H))

    pipeline = GesturePipeline(fps=float(fps), pose_every_n_frames=int(cfg.POSE_EVERY_N_FRAMES))

    track_age = defaultdict(int)
    track_missed = defaultdict(int)
    locked_bbox = {}
    last_seen_frame = {}

    last_label = defaultdict(lambda: UNKNOWN)

    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_idx += 1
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
            cls = res.boxes.cls.detach().cpu().numpy().astype(int)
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

        # cleanup
        for tid in list(last_label.keys()):
            if tid not in seen_tids and track_missed.get(tid, 0) > cfg.TRACK_BUFFER_FRAMES:
                last_label.pop(tid, None)
                pipeline.clear_track(tid)
                locked_bbox.pop(tid, None)

        do_pose = (frame_idx % cfg.POSE_EVERY_N_FRAMES) == 0

        for tid in sorted(seen_tids):
            xyxy_f = locked_bbox.get(tid)
            if xyxy_f is None:
                continue

            # convert bbox once
            x1, y1, x2, y2 = map(int, xyxy_f)
            xyxy_i = (x1, y1, x2, y2)

            # draw bbox + current label (once)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            draw_gesture(frame, xyxy_i, tid, last_label[tid])

            if track_age[tid] < cfg.MIN_TRACK_AGE_FOR_POSE:
                continue
            if not do_pose:
                continue

            # pose on padded crop
            xyxy_pose = pad_xyxy(xyxy_f, W, H, pad_frac=cfg.POSE_PAD_FRACTION)
            x1p, y1p, x2p, y2p = map(int, xyxy_pose)
            if x2p <= x1p or y2p <= y1p:
                continue

            crop = frame[y1p:y2p, x1p:x2p]
            norm_pts = detect_pose_on_crop(pose_landmarker, crop)
            if norm_pts is None:
                continue

            prev_feat = pipeline.buf.last_feat(tid)
            feat = extract_feature_vector(
                t=float(video_t),
                frame_idx=int(frame_idx),
                norm_pts=norm_pts,
                prev_feat=prev_feat,
            )

            outp = pipeline.update_track(tid, feat)
            label = outp.label

            if label != last_label[tid]:
                last_label[tid] = label
                print(f"[t={video_t:7.2f}s] tid={tid:2d} -> {label}")

            # IMPORTANT: no second draw call needed (already drawn above)

        if out is not None:
            out.write(frame)

        if cfg.SHOW:
            cv2.imshow("Gesture Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if out is not None:
        out.release()
    cv2.destroyAllWindows()
    print(f"Saved: {cfg.OUT_PATH}" if cfg.SAVE_OUT else "Done.")


if __name__ == "__main__":
    run()

# main.py
import cv2
import numpy as np
from collections import defaultdict

from ultralytics import YOLO
import supervision as sv

import config as cfg
from tracking import make_tracker, filter_person_detections, pad_xyxy, update_track_state
from pose import create_pose_landmarker, detect_pose_on_crop, norm_to_frame_pixels
from draw import (
    draw_bbox_and_id,
    draw_pose_upper_body,
    fps_overlay_init,
    draw_fps_top_right
)

def run():
    model = YOLO(cfg.MODEL_PATH)
    tracker = make_tracker()
    pose_landmarker = create_pose_landmarker(cfg.POSE_MODEL_PATH)

    cap = cv2.VideoCapture(cfg.VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {cfg.VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = None
    if cfg.SAVE_OUT:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(cfg.OUT_PATH, fourcc, fps, (W, H))

    track_age = defaultdict(int)
    track_missed = defaultdict(int)
    locked_bbox = {}
    last_seen_frame = {}

    last_pose_norm = {}  # tid -> [(x,y,vis)] in crop-normalized coords
    last_pose_pix = {}   # tid -> [(x,y,vis)] full-frame pixels for drawing

    frame_idx = 0
    fps_state = fps_overlay_init()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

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

        # cleanup pose caches for long-gone tracks
        for tid in list(last_pose_norm.keys()):
            if tid not in seen_tids and track_missed.get(tid, 0) > cfg.TRACK_BUFFER_FRAMES:
                last_pose_norm.pop(tid, None)
                last_pose_pix.pop(tid, None)

        # draw + pose
        for tid in sorted(seen_tids):
            xyxy = locked_bbox.get(tid, None)
            if xyxy is None:
                continue

            mature = track_age[tid] >= cfg.MIN_TRACK_AGE_FOR_POSE
            draw_bbox_and_id(frame, xyxy, tid, mature)

            if not mature:
                continue

            do_pose = (frame_idx % cfg.POSE_EVERY_N_FRAMES) == 0
            if do_pose:
                xyxy_pose = pad_xyxy(xyxy, W, H, pad_frac=cfg.POSE_PAD_FRACTION)
                x1, y1, x2, y2 = map(int, xyxy_pose)
                crop = frame[y1:y2, x1:x2]

                norm_pts = detect_pose_on_crop(pose_landmarker, crop)
                if norm_pts is not None:
                    last_pose_norm[tid] = norm_pts
                    last_pose_pix[tid] = norm_to_frame_pixels(norm_pts, xyxy_pose, crop.shape)

            if cfg.DRAW_POSE:
                draw_pose_upper_body(frame, last_pose_pix.get(tid, None), vis_thresh=cfg.POSE_VIS_THRESH)

        draw_fps_top_right(frame, W, fps_state)

        if out is not None:
            out.write(frame)

        if cfg.SHOW:
            cv2.imshow("Tracking + Pose (normalized landmarks for logic)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    if out is not None:
        out.release()
    cv2.destroyAllWindows()
    print(f"Saved: {cfg.OUT_PATH}" if cfg.SAVE_OUT else "Done.")

if __name__ == "__main__":
    run()

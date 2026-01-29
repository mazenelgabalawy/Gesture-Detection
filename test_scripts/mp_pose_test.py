import argparse
import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# MediaPipe Pose landmark indices (33 total)
# We'll draw a light upper-body skeleton.
UPPER_BODY_CONNECTIONS = [
    (11, 12),  # shoulders
    (11, 13), (13, 15),  # left arm
    (12, 14), (14, 16),  # right arm
    (11, 23), (12, 24),  # shoulder to hips
    (23, 24),            # hips
]

UPPER_BODY_POINTS = set([11,12,13,14,15,16,23,24,0])  # include nose(0) as reference

def clamp_box(x1, y1, x2, y2, w, h):
    x1 = max(0, min(w - 1, int(x1)))
    y1 = max(0, min(h - 1, int(y1)))
    x2 = max(0, min(w - 1, int(x2)))
    y2 = max(0, min(h - 1, int(y2)))
    if x2 <= x1: x2 = min(w - 1, x1 + 1)
    if y2 <= y1: y2 = min(h - 1, y1 + 1)
    return x1, y1, x2, y2

def yolo_to_sv_detections(result):
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return sv.Detections.empty()

    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)

    return sv.Detections(xyxy=xyxy, confidence=conf, class_id=cls)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--yolo_model", default="yolo11n.pt")
    ap.add_argument("--pose_model", required=True, help="Path to MediaPipe pose_landmarker_*.task")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--person_class", type=int, default=0)
    ap.add_argument("--vis_thresh", type=float, default=0.5, help="Landmark visibility threshold")
    # ByteTrack knobs
    ap.add_argument("--track_thresh", type=float, default=0.8)
    ap.add_argument("--match_thresh", type=float, default=0.8)
    ap.add_argument("--track_buffer", type=int, default=60)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {args.input}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    # YOLO
    yolo = YOLO(args.yolo_model)

    # ByteTrack
    tracker = sv.ByteTrack(
        track_activation_threshold=args.track_thresh,
        lost_track_buffer=args.track_buffer,
        minimum_matching_threshold=args.match_thresh,
        frame_rate=fps
    )

    # MediaPipe Tasks PoseLandmarker
    base_options = python.BaseOptions(model_asset_path=args.pose_model)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break

        # detect persons
        res = yolo.predict(
            source=frame_bgr,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            classes=[args.person_class],
            verbose=False
        )[0]

        det = yolo_to_sv_detections(res)
        det = tracker.update_with_detections(det)

        # Draw tracking boxes + IDs
        if det.xyxy is not None and len(det.xyxy) > 0:
            for i in range(len(det.xyxy)):
                x1, y1, x2, y2 = det.xyxy[i]
                x1, y1, x2, y2 = clamp_box(x1, y1, x2, y2, W, H)
                tid = int(det.tracker_id[i]) if det.tracker_id is not None else -1

                cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (255, 255, 255), 2)
                cv2.putText(frame_bgr, f"ID {tid}", (x1, max(0, y1 - 7)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                # Crop ROI for pose
                roi_bgr = frame_bgr[y1:y2, x1:x2]
                if roi_bgr.size == 0:
                    continue

                roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=roi_rgb)

                pose_result = landmarker.detect(mp_image)
                if not pose_result.pose_landmarks:
                    continue

                landmarks = pose_result.pose_landmarks[0]  # first pose

                # Convert normalized ROI coords -> full frame pixel coords and draw
                def lm_to_xy(lm):
                    px = int(x1 + lm.x * (x2 - x1))
                    py = int(y1 + lm.y * (y2 - y1))
                    return px, py

                # Draw connections
                for a, b in UPPER_BODY_CONNECTIONS:
                    la, lb = landmarks[a], landmarks[b]
                    if la.visibility < args.vis_thresh or lb.visibility < args.vis_thresh:
                        continue
                    xa, ya = lm_to_xy(la)
                    xb, yb = lm_to_xy(lb)
                    cv2.line(frame_bgr, (xa, ya), (xb, yb), (0, 255, 255), 2)

                # Draw keypoints
                for idx, lm in enumerate(landmarks):
                    if idx not in UPPER_BODY_POINTS:
                        continue
                    if lm.visibility < args.vis_thresh:
                        continue
                    x, y = lm_to_xy(lm)
                    cv2.circle(frame_bgr, (x, y), 4, (0, 255, 255), -1)

        out.write(frame_bgr)

    cap.release()
    out.release()
    print(f"[OK] Saved: {args.output}")

if __name__ == "__main__":
    main()

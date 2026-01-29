import argparse
import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

def yolo_to_sv_detections(result):
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return sv.Detections.empty()

    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)

    det = sv.Detections(
        xyxy=xyxy,
        confidence=conf,
        class_id=cls
    )
    return det

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--person_class", type=int, default=0, help="COCO person=0")
    # ByteTrack knobs (safe defaults; tune if needed)
    ap.add_argument("--track_thresh", type=float, default=0.8)
    ap.add_argument("--match_thresh", type=float, default=0.8)
    ap.add_argument("--track_buffer", type=int, default=60)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {args.input}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    model = YOLO(args.model)

    tracker = sv.ByteTrack(
        track_activation_threshold=args.track_thresh,
        lost_track_buffer=args.track_buffer,
        minimum_matching_threshold=args.match_thresh,
        frame_rate=fps
    )

    box_annot = sv.BoxAnnotator(thickness=2)
    label_annot = sv.LabelAnnotator(text_thickness=2, text_scale=0.6)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        res = model.predict(
            source=frame,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            classes=[args.person_class],
            verbose=False
        )[0]

        det = yolo_to_sv_detections(res)
        det = tracker.update_with_detections(det)

        labels = []
        if det.tracker_id is not None:
            for tid, c in zip(det.tracker_id, det.confidence):
                labels.append(f"ID {int(tid)}  {float(c):.2f}")

        frame = box_annot.annotate(scene=frame, detections=det)
        frame = label_annot.annotate(scene=frame, detections=det, labels=labels)

        out.write(frame)

    cap.release()
    out.release()
    print(f"[OK] Saved: {args.output}")

if __name__ == "__main__":
    main()

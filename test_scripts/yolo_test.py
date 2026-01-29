import argparse
import cv2
import numpy as np
from ultralytics import YOLO

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to input video (mp4, etc.)")
    ap.add_argument("--output", required=True, help="Path to output video (mp4)")
    ap.add_argument("--model", default="yolo11n.pt", help="YOLO model (e.g., yolov8n.pt, yolov8s.pt)")
    ap.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    ap.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    ap.add_argument("--device", default="cuda", help="cuda or cpu")
    ap.add_argument("--classes", default="0", help="Comma-separated class ids to keep. Default=0 (person). Use -1 for all.")
    args = ap.parse_args()

    classes = None
    if args.classes.strip() != "-1":
        classes = [int(x) for x in args.classes.split(",") if x.strip() != ""]

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {args.input}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(args.output, fourcc, fps, (w, h))

    model = YOLO(args.model)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # YOLO expects BGR fine; ultralytics handles conversion internally
        res = model.predict(
            source=frame,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            classes=classes,
            verbose=False
        )[0]

        boxes = res.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()

            for (x1, y1, x2, y2), c in zip(xyxy, confs):
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"person {c:.2f}", (x1, max(0, y1 - 7)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        out.write(frame)

    cap.release()
    out.release()
    print(f"[OK] Saved: {args.output}")

if __name__ == "__main__":
    main()

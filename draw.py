# draw.py
import cv2
import time

from config import UPPER_BODY_LANDMARKS, POSE_CONNECTIONS_UPPER

def draw_bbox_and_id(frame, xyxy, tid, mature, color_mature=(0,255,0), color_baby=(0,165,255)):
    x1, y1, x2, y2 = map(int, xyxy)
    color = color_mature if mature else color_baby
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, f"ID {tid}", (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

def draw_pose_upper_body(frame, pts_pix, vis_thresh=0.4, color=(255,255,255)):
    """
    pts_pix: list of 33 (x,y,vis) in full-frame pixels
    """
    if pts_pix is None:
        return

    for a, b in POSE_CONNECTIONS_UPPER:
        xa, ya, va = pts_pix[a]
        xb, yb, vb = pts_pix[b]
        if va >= vis_thresh and vb >= vis_thresh:
            cv2.line(frame, (xa, ya), (xb, yb), color, 2)

    for idx in UPPER_BODY_LANDMARKS:
        x, y, v = pts_pix[idx]
        if v >= vis_thresh:
            cv2.circle(frame, (x, y), 4, color, -1)

def fps_overlay_init():
    return {"fps_smooth": 0.0, "t_prev": time.time()}

def draw_fps_top_right(frame, W, state):
    t_now = time.time()
    dt = t_now - state["t_prev"]
    state["t_prev"] = t_now

    if dt > 0:
        fps_inst = 1.0 / dt
        state["fps_smooth"] = 0.9 * state["fps_smooth"] + 0.1 * fps_inst

    text = f"FPS: {state['fps_smooth']:.1f}"
    (text_w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.putText(frame, text, (W - text_w - 10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)


# draw.py (ADD)
import numpy as np
import cv2

from config import UPPER_BODY_LANDMARKS, POSE_CONNECTIONS_UPPER

def draw_pose_upper_body_canonical(
    canvas,
    canon_pts,
    vis_thresh=0.4,
    center=None,
    scale_px=220,
    flip_x=True,
    color=(255, 255, 255),
):
    """
    Draw canonicalized pose on a black canvas.

    canon_pts: list of 33 (x, y, vis) where x,y are in a canonical body frame:
              origin ~ mid-shoulder, scale ~ shoulder distance, rotated so shoulders horizontal.
              Values are typically small (e.g. -2..+2).
    center: (cx, cy) pixel center to place origin. Default = center of canvas.
    scale_px: pixels per canonical unit (tune for size).
    flip_x: if True, mirror horizontally (sometimes looks more intuitive on screen).
    """
    if canon_pts is None:
        return

    H, W = canvas.shape[:2]
    if center is None:
        cx, cy = W // 2, H // 2
    else:
        cx, cy = center

    # map canonical -> canvas pixels
    pts_pix = [None] * len(canon_pts)
    for i, (x, y, v) in enumerate(canon_pts):
        if v < vis_thresh:
            pts_pix[i] = None
            continue
        xx = -x if flip_x else x
        u = int(cx + xx * scale_px)
        vpx = int(cy - y * scale_px)  # invert Y: canonical +Y up -> image +Y down
        pts_pix[i] = (u, vpx, v)

    # bones
    for a, b in POSE_CONNECTIONS_UPPER:
        pa = pts_pix[a]
        pb = pts_pix[b]
        if pa is None or pb is None:
            continue
        xa, ya, va = pa
        xb, yb, vb = pb
        if va >= vis_thresh and vb >= vis_thresh:
            cv2.line(canvas, (xa, ya), (xb, yb), color, 2)

    # joints
    for idx in UPPER_BODY_LANDMARKS:
        p = pts_pix[idx]
        if p is None:
            continue
        x, y, v = p
        if v >= vis_thresh:
            cv2.circle(canvas, (x, y), 4, color, -1)

    # optional axes (helps debugging)
    cv2.circle(canvas, (cx, cy), 3, (0, 255, 0), -1)
    cv2.line(canvas, (cx - 40, cy), (cx + 40, cy), (0, 255, 0), 1)
    cv2.line(canvas, (cx, cy - 40), (cx, cy + 40), (0, 255, 0), 1)

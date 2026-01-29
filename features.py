# features.py
from __future__ import annotations

import math
from typing import Dict, Any, Optional, Tuple, List

import numpy as np
import config as cfg

# MediaPipe Pose indices
IDX_NOSE = 0
IDX_L_SH = 11
IDX_R_SH = 12
IDX_L_EL = 13
IDX_R_EL = 14
IDX_L_WR = 15
IDX_R_WR = 16

JOINTS = {
    "nose": IDX_NOSE,
    "l_sh": IDX_L_SH,
    "r_sh": IDX_R_SH,
    "l_el": IDX_L_EL,
    "r_el": IDX_R_EL,
    "l_wr": IDX_L_WR,
    "r_wr": IDX_R_WR,
}


def _get_xyv(pts: Optional[List[Tuple[float, float, float]]], idx: int) -> Tuple[Optional[float], Optional[float], float]:
    if pts is None or idx < 0 or idx >= len(pts):
        return None, None, 0.0
    x, y, v = pts[idx]
    return float(x), float(y), float(v)


def _vec(x: Optional[float], y: Optional[float]) -> Optional[np.ndarray]:
    if x is None or y is None:
        return None
    return np.array([x, y], dtype=np.float32)


def _mid(p: Optional[np.ndarray], q: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if p is None or q is None:
        return None
    return 0.5 * (p + q)


def _safe_norm(v: Optional[np.ndarray]) -> Optional[float]:
    if v is None:
        return None
    return float(np.linalg.norm(v))


def _angle_deg(a: Optional[np.ndarray], b: Optional[np.ndarray], c: Optional[np.ndarray]) -> Optional[float]:
    if a is None or b is None or c is None:
        return None
    ba = a - b
    bc = c - b
    nba = np.linalg.norm(ba)
    nbc = np.linalg.norm(bc)
    if nba < 1e-8 or nbc < 1e-8:
        return None
    cosang = float(np.dot(ba, bc) / (nba * nbc))
    cosang = max(-1.0, min(1.0, cosang))
    return float(math.degrees(math.acos(cosang)))


def _atan2_image(dy: float, dx: float) -> float:
    # image coords: +y down, conventional CCW needs -dy
    return float(math.atan2(-dy, dx))


def _clip(v: float, lim: Optional[float]) -> float:
    if lim is None:
        return float(v)
    return float(max(-lim, min(lim, v)))


def extract_feature_vector(
    *,
    t: float,
    frame_idx: int,
    norm_pts: List[Tuple[float, float, float]],
    prev_feat: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Normalized-only feature vector (crop frame), stable.

    Conventions:
      - norm x,y in [0..1], y increases DOWN.
      - "above nose" => wrist_y < nose_y
      - left/right direction uses dx = wrist_x - mid_shoulder_x (image-consistent)
    """
    vis_thresh = float(cfg.POSE_VIS_THRESH)
    dt_eps = float(getattr(cfg, "FEATURE_DT_EPS", 1e-6))
    vel_clip = getattr(cfg, "FEATURE_VEL_CLIP", None)
    req_nose = bool(getattr(cfg, "FEATURE_REQUIRE_NOSE_FOR_HEAD_TESTS", True))

    norm_xyv = {name: _get_xyv(norm_pts, idx) for name, idx in JOINTS.items()}
    vis = {name: float(norm_xyv[name][2]) for name in JOINTS.keys()}

    def P(name: str) -> Optional[np.ndarray]:
        x, y, _ = norm_xyv[name]
        if x is None or y is None:
            return None
        if vis[name] < vis_thresh:
            return None
        return np.array([x, y], dtype=np.float32)

    nose = P("nose")
    lsh = P("l_sh"); rsh = P("r_sh")
    lel = P("l_el"); rel = P("r_el")
    lwr = P("l_wr"); rwr = P("r_wr")
    
    # raw normalized image coords (0..1)
    wrist_x_L = float(lwr[0]) if lwr is not None else None
    wrist_x_R = float(rwr[0]) if rwr is not None else None
    elbow_x_L = float(lel[0]) if lel is not None else None
    elbow_x_R = float(rel[0]) if rel is not None else None
    
    mid_sh = _mid(lsh, rsh)

    shoulder_dist = _safe_norm(rsh - lsh) if (lsh is not None and rsh is not None) else None

    # geometry (pointing)
    elbow_angle_L = _angle_deg(lsh, lel, lwr)
    elbow_angle_R = _angle_deg(rsh, rel, rwr)
    col_err_L = abs(180.0 - elbow_angle_L) if elbow_angle_L is not None else None
    col_err_R = abs(180.0 - elbow_angle_R) if elbow_angle_R is not None else None
    arm_len_L = _safe_norm(lwr - lsh) if (lwr is not None and lsh is not None) else None
    arm_len_R = _safe_norm(rwr - rsh) if (rwr is not None and rsh is not None) else None

    # motion (waving) — y is y_down already
    wrist_y_L = float(lwr[1]) if lwr is not None else None
    wrist_y_R = float(rwr[1]) if rwr is not None else None
    mid_sh_y = float(mid_sh[1]) if mid_sh is not None else None
    wrist_y_rel_sh_L = (wrist_y_L - mid_sh_y) if (wrist_y_L is not None and mid_sh_y is not None) else None
    wrist_y_rel_sh_R = (wrist_y_R - mid_sh_y) if (wrist_y_R is not None and mid_sh_y is not None) else None

    # velocity
    wrist_vy_L = 0.0
    wrist_vy_R = 0.0
    if prev_feat is not None:
        t_prev = prev_feat.get("t", None)
        if t_prev is not None:
            dt = float(t - float(t_prev))
            if dt > dt_eps:
                prev_wy_L = prev_feat.get("wrist_y_L", None)
                prev_wy_R = prev_feat.get("wrist_y_R", None)
                if wrist_y_L is not None and prev_wy_L is not None:
                    wrist_vy_L = _clip((wrist_y_L - float(prev_wy_L)) / dt, vel_clip)
                if wrist_y_R is not None and prev_wy_R is not None:
                    wrist_vy_R = _clip((wrist_y_R - float(prev_wy_R)) / dt, vel_clip)

    # above nose (always computed in norm coords)
    wrist_above_nose_L = None
    wrist_above_nose_R = None
    if (not req_nose) or (vis["nose"] >= vis_thresh):
        if nose is not None:
            nose_y = float(nose[1])
            if wrist_y_L is not None:
                wrist_above_nose_L = (wrist_y_L < nose_y)
            if wrist_y_R is not None:
                wrist_above_nose_R = (wrist_y_R < nose_y)

    # direction (image left/right)
    dir_x_L = dir_y_L = dir_ang_L = None
    dir_x_R = dir_y_R = dir_ang_R = None
    if mid_sh is not None:
        mx, my = float(mid_sh[0]), float(mid_sh[1])
        if lwr is not None:
            dx = float(lwr[0] - mx); dy = float(lwr[1] - my)
            dir_x_L, dir_y_L, dir_ang_L = dx, dy, _atan2_image(dy, dx)
        if rwr is not None:
            dx = float(rwr[0] - mx); dy = float(rwr[1] - my)
            dir_x_R, dir_y_R, dir_ang_R = dx, dy, _atan2_image(dy, dx)

    norm_xy = {k: (norm_xyv[k][0], norm_xyv[k][1]) for k in JOINTS.keys()}

    return {
        "t": float(t),
        "frame_idx": int(frame_idx),
        "vis": vis,

        "mid_sh_norm": (float(mid_sh[0]), float(mid_sh[1])) if mid_sh is not None else None,
        "shoulder_dist_norm": float(shoulder_dist) if shoulder_dist is not None else None,

        "norm_xy": norm_xy,

        "elbow_angle_deg_L": elbow_angle_L,
        "elbow_angle_deg_R": elbow_angle_R,
        "collinear_err_deg_L": col_err_L,
        "collinear_err_deg_R": col_err_R,
        "arm_len_L": arm_len_L,
        "arm_len_R": arm_len_R,

        "wrist_y_L": wrist_y_L,
        "wrist_y_R": wrist_y_R,
        "wrist_vy_L": float(wrist_vy_L),
        "wrist_vy_R": float(wrist_vy_R),
        "wrist_y_rel_sh_L": wrist_y_rel_sh_L,
        "wrist_y_rel_sh_R": wrist_y_rel_sh_R,
        "wrist_above_nose_L": wrist_above_nose_L,
        "wrist_above_nose_R": wrist_above_nose_R,
        
        "wrist_x_L": wrist_x_L,
        "wrist_x_R": wrist_x_R,
        "elbow_x_L": elbow_x_L,
        "elbow_x_R": elbow_x_R,

        "dir_x_norm_L": dir_x_L,
        "dir_y_norm_L": dir_y_L,
        "dir_angle_norm_L": dir_ang_L,
        "dir_x_norm_R": dir_x_R,
        "dir_y_norm_R": dir_y_R,
        "dir_angle_norm_R": dir_ang_R,
    }

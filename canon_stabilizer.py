# canon_stabilizer.py
"""
Stabilize the canonical body-frame transform per tracked person (track id).

Why this exists:
- canonicalize_body_frame(norm_pts) is stateless and uses raw shoulders each frame.
- With pose jitter, shoulder distance/angle wiggles -> global stretch/shrink ("breathing").
- We stabilize by EMA-smoothing the transform parameters:
    mid = (Lsh + Rsh)/2
    theta = atan2(dy, dx)
    scale = ||Rsh - Lsh||

Usage:
    from canon_stabilizer import CanonicalStabilizer
    canon_stab = CanonicalStabilizer()

    canon_pts = canon_stab.canonicalize(tid, norm_pts)

Then pass canon_pts to features / drawing just like before.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import math
import numpy as np

import config as cfg


# MediaPipe Pose indices
IDX_L_SH = 11
IDX_R_SH = 12


@dataclass
class _CanonState:
    """Smoothed transform state for a track."""
    mid: np.ndarray        # shape (2,)
    sin_t: float           # EMA of sin(theta)
    cos_t: float           # EMA of cos(theta)
    scale: float           # EMA of shoulder distance
    initialized: bool = False


def _get_xyv(norm_pts: List[Tuple[float, float, float]], idx: int) -> Tuple[float, float, float]:
    x, y, v = norm_pts[idx]
    return float(x), float(y), float(v)


def _wrap_pi(a: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def canonicalize_with_params(
    norm_pts: List[Tuple[float, float, float]],
    mid: np.ndarray,
    theta: float,
    scale: float,
) -> List[Tuple[float, float, float]]:
    """
    Apply canonical transform using provided (mid, theta, scale).

    - Translate so mid is origin
    - Rotate by -theta so shoulders become horizontal
    - Scale by 1/scale so shoulder distance becomes 1
    """
    if scale <= 1e-8:
        scale = 1e-8

    c = math.cos(-theta)
    s = math.sin(-theta)
    R = np.array([[c, -s], [s, c]], dtype=np.float32)

    out: List[Tuple[float, float, float]] = []
    for (x, y, v) in norm_pts:
        p = np.array([float(x), float(y)], dtype=np.float32)
        p = (p - mid)
        p = (R @ p) / float(scale)
        out.append((float(p[0]), float(p[1]), float(v)))
    return out


class CanonicalStabilizer:
    """
    Per-track stabilizer for canonical transform.

    Config knobs (add to config.py if not present):
      CANON_SMOOTH_ALPHA:            EMA alpha (0..1), higher = smoother, more lag (e.g. 0.7)
      CANON_SMOOTH_VIS_THRESH:       shoulder visibility threshold (defaults to POSE_VIS_THRESH)
      CANON_MIN_SHOULDER_DIST_NORM:  minimum shoulder distance in normalized coords (e.g. 0.06)
      CANON_SCALE_CLAMP_FRAC:        clamp scale update per step (e.g. 0.25 means +/-25% per update)
    """

    def __init__(self):
        self.state: Dict[int, _CanonState] = {}

        self.alpha = float(getattr(cfg, "CANON_SMOOTH_ALPHA", 0.7))
        self.vis_th = float(getattr(cfg, "CANON_SMOOTH_VIS_THRESH", getattr(cfg, "POSE_VIS_THRESH", 0.4)))
        self.min_sh_dist = float(getattr(cfg, "CANON_MIN_SHOULDER_DIST_NORM", 0.06))
        self.scale_clamp_frac = float(getattr(cfg, "CANON_SCALE_CLAMP_FRAC", 0.25))

        # Safety: clamp alpha
        self.alpha = max(0.0, min(1.0, self.alpha))

    def clear_track(self, tid: int) -> None:
        self.state.pop(int(tid), None)

    def _shoulders_reliable(self, norm_pts: List[Tuple[float, float, float]]) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray], Optional[float], Optional[float]]:
        lx, ly, lv = _get_xyv(norm_pts, IDX_L_SH)
        rx, ry, rv = _get_xyv(norm_pts, IDX_R_SH)

        if lv < self.vis_th or rv < self.vis_th:
            return False, None, None, None, None

        l = np.array([lx, ly], dtype=np.float32)
        r = np.array([rx, ry], dtype=np.float32)

        d = float(np.linalg.norm(r - l))
        if d < self.min_sh_dist:
            return False, l, r, d, None

        theta = math.atan2(float(r[1] - l[1]), float(r[0] - l[0]))
        return True, l, r, d, theta

    def canonicalize(self, tid: int, norm_pts: List[Tuple[float, float, float]]) -> List[Tuple[float, float, float]]:
        """
        Return stabilized canonical points for track tid.

        Behavior:
        - If shoulders reliable:
            update EMA state and canonicalize with smoothed params.
        - If shoulders NOT reliable but we have previous state:
            reuse previous smoothed params (prevents sudden breathing / NaNs).
        - If shoulders NOT reliable and no state:
            fall back to *raw* canonical (using current shoulders if possible), else just return "identity-like" output.
        """
        tid = int(tid)
        ok, l, r, d, theta = self._shoulders_reliable(norm_pts)

        st = self.state.get(tid, None)
        if st is None:
            st = _CanonState(
                mid=np.zeros(2, dtype=np.float32),
                sin_t=0.0,
                cos_t=1.0,
                scale=1.0,
                initialized=False,
            )
            self.state[tid] = st

        if ok and l is not None and r is not None and theta is not None and d is not None:
            mid = 0.5 * (l + r)
            sin_t = math.sin(theta)
            cos_t = math.cos(theta)

            if not st.initialized:
                st.mid = mid
                st.sin_t = sin_t
                st.cos_t = cos_t
                st.scale = max(d, 1e-6)
                st.initialized = True
            else:
                a = self.alpha

                # Midpoint EMA
                st.mid = a * mid + (1.0 - a) * st.mid

                # Angle EMA via sin/cos averaging (avoid wrap issues)
                st.sin_t = a * sin_t + (1.0 - a) * st.sin_t
                st.cos_t = a * cos_t + (1.0 - a) * st.cos_t
                # Normalize (so atan2 is stable)
                norm = math.hypot(st.sin_t, st.cos_t)
                if norm > 1e-9:
                    st.sin_t /= norm
                    st.cos_t /= norm

                # Scale EMA + clamp per-step jumps
                d_new = max(d, 1e-6)
                # clamp relative change
                lo = st.scale * (1.0 - self.scale_clamp_frac)
                hi = st.scale * (1.0 + self.scale_clamp_frac)
                d_new = min(max(d_new, lo), hi)
                st.scale = a * d_new + (1.0 - a) * st.scale

        # Use state if initialized, else attempt a raw transform (best effort)
        if st.initialized:
            theta_s = math.atan2(st.sin_t, st.cos_t)
            return canonicalize_with_params(norm_pts, st.mid, theta_s, st.scale)

        # No stable state yet: do a raw transform if shoulders exist, else identity-ish
        # (identity-ish: just return normalized points as canonical points, so pipeline doesn't crash)
        lx, ly, lv = _get_xyv(norm_pts, IDX_L_SH)
        rx, ry, rv = _get_xyv(norm_pts, IDX_R_SH)
        if lv >= self.vis_th and rv >= self.vis_th:
            l0 = np.array([lx, ly], dtype=np.float32)
            r0 = np.array([rx, ry], dtype=np.float32)
            mid0 = 0.5 * (l0 + r0)
            d0 = float(np.linalg.norm(r0 - l0))
            th0 = math.atan2(float(r0[1] - l0[1]), float(r0[0] - l0[0]))
            return canonicalize_with_params(norm_pts, mid0, th0, max(d0, 1e-6))

        return [(float(x), float(y), float(v)) for (x, y, v) in norm_pts]

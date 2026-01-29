# predicates.py
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import config as cfg
from grammar import MOST_OF, STABLE, COUNT_REVERSALS

# Convention:
# - side: "L" or "R"
# - feat: one feature dict from features.py
# - window: list of feature dicts (time-ordered)


# -------------------------
# Small helpers
# -------------------------

def _cfg(name: str, default):
    return getattr(cfg, name, default)


def _side_key(base: str, side: str) -> str:
    s = side.upper()
    if s not in ("L", "R"):
        raise ValueError(f"side must be 'L' or 'R', got {side}")
    return f"{base}_{s}"


def _series(window: List[Dict[str, Any]], key: str) -> List[float]:
    out: List[float] = []
    for f in window:
        v = f.get(key, None)
        if v is None:
            continue
        try:
            out.append(float(v))
        except Exception:
            pass
    return out


def _median(vals: List[float]) -> Optional[float]:
    if not vals:
        return None
    s = sorted(vals)
    return s[len(s) // 2]


# -------------------------
# Atomic (per-frame) getters
# -------------------------

def elbow_angle_deg(feat: Dict[str, Any], side: str) -> Optional[float]:
    k = _side_key("elbow_angle_deg", side)
    v = feat.get(k, None)
    return None if v is None else float(v)


def collinear_err_deg(feat: Dict[str, Any], side: str) -> Optional[float]:
    k = _side_key("collinear_err_deg", side)
    v = feat.get(k, None)
    return None if v is None else float(v)


def wrist_above_nose(feat: Dict[str, Any], side: str) -> Optional[bool]:
    k = _side_key("wrist_above_nose", side)
    v = feat.get(k, None)
    return None if v is None else bool(v)


def wrist_y_rel_sh(feat: Dict[str, Any], side: str) -> Optional[float]:
    k = _side_key("wrist_y_rel_sh", side)
    v = feat.get(k, None)
    return None if v is None else float(v)


def dir_x_norm(feat: Dict[str, Any], side: str) -> Optional[float]:
    k = _side_key("dir_x_norm", side)
    v = feat.get(k, None)
    return None if v is None else float(v)


# -------------------------
# Window-level predicates
# -------------------------

def wrist_ahead_of_elbow_most(
    window: List[Dict[str, Any]],
    side: str,
    *,
    direction: str,                 # "RIGHT" or "LEFT"
    margin: float,
    ratio: float,
    min_valid: int = None,
) -> bool:
    """
    Wrist is ahead of elbow along x-axis for MOST of the window.

    For pointing RIGHT: wrist_x > elbow_x + margin
    For pointing LEFT : wrist_x < elbow_x - margin

    Uses normalized landmark x coordinates (0..1), so margin ~ 0.03..0.06 is typical.
    Missing samples ignored; require min_valid.
    """
    if min_valid is None:
        min_valid = int(_cfg("GESTURE_MIN_SAMPLES", 6))

    direction = direction.upper()
    if direction not in ("RIGHT", "LEFT"):
        raise ValueError(f"direction must be RIGHT/LEFT, got {direction}")

    k_wx = _side_key("wrist_x", side)
    k_ex = _side_key("elbow_x", side)

    if direction == "RIGHT":
        pred = lambda f: (float(f[k_wx]) > float(f[k_ex]) + float(margin)) if (
            f.get(k_wx, None) is not None and f.get(k_ex, None) is not None
        ) else None
    else:
        pred = lambda f: (float(f[k_wx]) < float(f[k_ex]) - float(margin)) if (
            f.get(k_wx, None) is not None and f.get(k_ex, None) is not None
        ) else None

    return MOST_OF(window, pred, ratio=float(ratio), min_valid=int(min_valid))

def point_dir_consistent(
    window: List[Dict[str, Any]],
    side: str,
    *,
    direction: str,      # "RIGHT" or "LEFT"
    min_mag: float,
    ratio: float,
    min_valid: int = None,
) -> bool:
    """
    Checks that MOST valid frames have dir_x_norm with the expected sign
    and magnitude above min_mag.
    """
    if min_valid is None:
        min_valid = int(_cfg("GESTURE_MIN_SAMPLES", 6))

    direction = direction.upper()
    if direction not in ("RIGHT", "LEFT"):
        raise ValueError(f"direction must be RIGHT/LEFT, got {direction}")

    k = _side_key("dir_x_norm", side)

    if direction == "RIGHT":
        pred = lambda f: (float(f[k]) > float(min_mag)) if f.get(k, None) is not None else None
    else:
        pred = lambda f: (float(f[k]) < -float(min_mag)) if f.get(k, None) is not None else None

    return MOST_OF(window, pred, ratio=float(ratio), min_valid=int(min_valid))

def elbow_angle_stable_most(
    window: List[Dict[str, Any]],
    side: str,
    *,
    tol_deg: float,
    ratio: float,
    min_valid: int = None,
) -> bool:
    """
    Elbow angle stability, but only required for MOST_OF window.

    Implementation: compute elbow angle range on a sliding window or approximate by
    checking frame-to-frame deltas. Here we use frame-to-frame deltas.
    """
    if min_valid is None:
        min_valid = int(_cfg("GESTURE_MIN_SAMPLES", 6))

    k = _side_key("elbow_angle_deg", side)

    # Build list of consecutive deltas (valid-only).
    deltas = []
    prev = None
    for f in window:
        v = f.get(k, None)
        if v is None:
            continue
        v = float(v)
        if prev is not None:
            deltas.append(abs(v - prev))
        prev = v

    if len(deltas) < max(1, int(min_valid) - 1):
        return False

    # "Stable" frame-to-frame if delta <= tol_deg
    stable_frac = sum(d <= float(tol_deg) for d in deltas) / len(deltas)
    return stable_frac >= float(ratio)


def arm_straight_most(window: List[Dict[str, Any]],
                      side: str,
                      max_err_deg: float,
                      ratio: float,
                      *,
                      min_valid: int = None) -> bool:
    """Arm is straight for MOST_OF the window (ignoring missing samples)."""
    if min_valid is None:
        min_valid = int(_cfg("GESTURE_MIN_SAMPLES", 6))

    k = _side_key("collinear_err_deg", side)
    return MOST_OF(
        window,
        lambda f: (float(f[k]) <= float(max_err_deg)) if f.get(k, None) is not None else None,
        ratio=float(ratio),
        min_valid=int(min_valid),
    )


def elbow_angle_stable(window: List[Dict[str, Any]],
                       side: str,
                       *,
                       tol: float = None,
                       min_valid: int = None) -> bool:
    """Elbow angle is stable across the window (ignoring missing samples)."""
    if tol is None:
        tol = float(_cfg("GRAMMAR_STABLE_TOL", 0.06))
    if min_valid is None:
        min_valid = int(_cfg("GESTURE_MIN_SAMPLES", 6))

    k = _side_key("elbow_angle_deg", side)
    return STABLE(window, lambda f: f.get(k, None), tol=float(tol), min_valid=int(min_valid))


def wrist_is_high_most(window: List[Dict[str, Any]],
                       side: str,
                       *,
                       above_ratio: float,
                       shoulder_margin: float,
                       min_valid: int = None) -> bool:
    """Wrist is 'high' for MOST of the window.

    Priority:
      1) If nose-based boolean exists in enough frames -> use that.
      2) Else fallback to wrist_y_rel_sh < -shoulder_margin.

    Notes:
      - y is 'down' in image, so 'up' means more negative relative to shoulders.
      - Missing samples are ignored; require min_valid.
    """
    if min_valid is None:
        min_valid = int(_cfg("GESTURE_MIN_SAMPLES", 6))

    k_above = _side_key("wrist_above_nose", side)
    votes = []
    for f in window:
        v = f.get(k_above, None)
        if v is None:
            continue
        votes.append(bool(v))
    if len(votes) >= int(min_valid):
        return (sum(votes) / len(votes)) >= float(above_ratio)

    k_rel = _side_key("wrist_y_rel_sh", side)
    return MOST_OF(
        window,
        lambda f: (float(f[k_rel]) < -float(shoulder_margin)) if f.get(k_rel, None) is not None else None,
        ratio=float(above_ratio),
        min_valid=int(min_valid),
    )


def count_wrist_reversals(window: List[Dict[str, Any]], side: str, *, min_valid: int = None) -> int:
    """Counts up/down reversals of wrist relative to shoulders."""
    if min_valid is None:
        min_valid = int(_cfg("GESTURE_MIN_SAMPLES", 6))
    k = _side_key("wrist_y_rel_sh", side)
    return COUNT_REVERSALS(window, lambda f: f.get(k, None), min_valid=int(min_valid))


def point_dir_from_window(window: List[Dict[str, Any]],
                          side: str,
                          *,
                          min_mag: float,
                          min_valid: int = None) -> Optional[str]:
    """Left/Right pointing direction from the median horizontal wrist direction in the window."""
    if min_valid is None:
        min_valid = int(_cfg("GESTURE_MIN_SAMPLES", 6))

    k = _side_key("dir_x_norm", side)
    dxs = _series(window, k)
    if len(dxs) < int(min_valid):
        return None

    m = _median(dxs)
    if m is None or abs(m) < float(min_mag):
        return None

    return "RIGHT" if m > 0 else "LEFT"

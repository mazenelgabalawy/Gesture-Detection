# grammar.py
from __future__ import annotations

from typing import Callable, Any, Dict, List, Optional, Sequence
import math

import config as cfg


# ---------------------------------------------------------------------
# Temporal / grammar operators
#   - These should NOT be gesture-specific.
#   - They work on a time window of feature dicts.
#   - Predicates may return:
#       True / False  -> vote
#       None          -> "no data" (ignored)
# ---------------------------------------------------------------------

def _get_cfg(name: str, default):
    return getattr(cfg, name, default)


def _collect_votes(window: Sequence[Dict[str, Any]], pred: Callable[[Dict[str, Any]], Optional[bool]]) -> List[bool]:
    votes: List[bool] = []
    for f in window:
        v = pred(f)
        if v is None:
            continue
        votes.append(bool(v))
    return votes


def _collect_series(window: Sequence[Dict[str, Any]], series_fn: Callable[[Dict[str, Any]], Optional[float]]) -> List[float]:
    xs: List[float] = []
    for f in window:
        v = series_fn(f)
        if v is None:
            continue
        try:
            xs.append(float(v))
        except Exception:
            pass
    return xs


def ALL(window: Sequence[Dict[str, Any]],
        pred: Callable[[Dict[str, Any]], Optional[bool]],
        *,
        min_valid: int = 1) -> bool:
    votes = _collect_votes(window, pred)
    if len(votes) < int(min_valid):
        return False
    return all(votes)


def ANY(window: Sequence[Dict[str, Any]],
        pred: Callable[[Dict[str, Any]], Optional[bool]],
        *,
        min_valid: int = 1) -> bool:
    votes = _collect_votes(window, pred)
    if len(votes) < int(min_valid):
        return False
    return any(votes)


def MOST_OF(window: Sequence[Dict[str, Any]],
            pred: Callable[[Dict[str, Any]], Optional[bool]],
            *,
            ratio: float = None,
            min_valid: int = None) -> bool:
    if ratio is None:
        ratio = float(_get_cfg("GRAMMAR_MOST_OF_RATIO", 0.70))
    if min_valid is None:
        min_valid = int(_get_cfg("GESTURE_MIN_SAMPLES", 6))

    votes = _collect_votes(window, pred)
    if len(votes) < int(min_valid):
        return False
    return (sum(votes) / len(votes)) >= float(ratio)


def STABLE(window: Sequence[Dict[str, Any]],
           series_fn: Callable[[Dict[str, Any]], Optional[float]],
           *,
           tol: float = None,
           ref: str = None,
           min_valid: int = None) -> bool:
    if tol is None:
        tol = float(_get_cfg("GRAMMAR_STABLE_TOL", 0.06))
    if ref is None:
        ref = str(_get_cfg("GRAMMAR_STABLE_REF", "median")).lower()
    if min_valid is None:
        min_valid = int(_get_cfg("GESTURE_MIN_SAMPLES", 6))

    xs = _collect_series(window, series_fn)
    if len(xs) < int(min_valid):
        return False

    if ref == "mean":
        r = sum(xs) / len(xs)
    else:  # median (default)
        ys = sorted(xs)
        r = ys[len(ys) // 2]

    t = float(tol)
    return max(abs(x - r) for x in xs) <= t


def COUNT_REVERSALS(window: Sequence[Dict[str, Any]],
                    series_fn: Callable[[Dict[str, Any]], Optional[float]],
                    *,
                    min_step: float = None,
                    min_amp: float = None,
                    min_range: float = None,
                    smooth_k: int = None,
                    min_valid: int = None) -> int:
    """Counts direction reversals in a 1D signal over a window.

    This is meant for things like waving (up/down). It's intentionally robust:
    - Ignores None samples.
    - Requires some overall range (min_range) before returning non-zero.
    - Ignores tiny jitter steps (min_step).
    - Requires a reversal to have meaningful amplitude (min_amp) before counting.

    Returns:
        int: number of reversals (e.g., up->down counts as 1).
    """
    if min_step is None:
        min_step = float(_get_cfg("GRAMMAR_REVERSAL_MIN_STEP", 0.003))
    if min_amp is None:
        min_amp = float(_get_cfg("GRAMMAR_REVERSAL_MIN_AMP", 0.06))
    if min_range is None:
        min_range = float(_get_cfg("GRAMMAR_MIN_RANGE_FOR_REVERSALS", 0.08))
    if smooth_k is None:
        smooth_k = int(_get_cfg("GRAMMAR_REVERSAL_SMOOTH_K", 2))
    if min_valid is None:
        min_valid = int(_get_cfg("GESTURE_MIN_SAMPLES", 6))

    xs = _collect_series(window, series_fn)
    if len(xs) < int(min_valid):
        return 0

    rng = max(xs) - min(xs)
    if rng < float(min_range):
        return 0

    # Simple moving average smoothing (small k) to reduce jitter
    k = max(1, int(smooth_k))
    if k > 1:
        sm: List[float] = []
        for i in range(len(xs)):
            j0 = max(0, i - k + 1)
            seg = xs[j0:i + 1]
            sm.append(sum(seg) / len(seg))
        xs = sm

    rev = 0
    direction = 0  # +1 up, -1 down in terms of numeric increase
    last = xs[0]
    accum = 0.0

    for x in xs[1:]:
        dx = x - last
        last = x
        if abs(dx) < float(min_step):
            continue

        step_dir = 1 if dx > 0 else -1

        if direction == 0:
            direction = step_dir
            accum = abs(dx)
            continue

        if step_dir == direction:
            accum += abs(dx)
            continue

        # Candidate reversal: require accumulated motion to count as meaningful
        if accum >= float(min_amp):
            rev += 1
            direction = step_dir
            accum = abs(dx)
        else:
            # Too small: treat as jitter and flip direction without counting,
            # but reset accumulation.
            direction = step_dir
            accum = abs(dx)

    return int(rev)

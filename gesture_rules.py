# gesture_rules.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple

import config as cfg
from labels import UNKNOWN, WAVING_FOR_HELP, POINT_LEFT, POINT_RIGHT, GestureResult
import predicates as P


def _cfg(name: str, default):
    return getattr(cfg, name, default)


@dataclass
class RuleDebug:
    # HELP
    help_L: bool = False
    help_R: bool = False
    help_rev_L: int = 0
    help_rev_R: int = 0
    help_up_L: bool = False
    help_up_R: bool = False

    # POINT (per arm)
    point_dir_L: Optional[str] = None   # "LEFT"/"RIGHT"/None
    point_dir_R: Optional[str] = None
    point_ok_L: bool = False
    point_ok_R: bool = False

    # gates (per arm)
    point_straight_L: bool = False
    point_straight_R: bool = False
    point_elbow_stable_L: bool = False
    point_elbow_stable_R: bool = False
    point_dir_consistent_L: bool = False
    point_dir_consistent_R: bool = False
    point_wrist_ahead_L: bool = False
    point_wrist_ahead_R: bool = False

    # scores
    point_score_L: float = 0.0
    point_score_R: float = 0.0


class GestureRules:
    """
    Readable rule engine:
      - HELP: one-arm overhead waving (wrist high + reversals)
      - POINT: arm straight + stable-ish elbow + consistent horizontal direction + wrist ahead of elbow
    """

    def __init__(self):
        # -------------------------
        # HELP (waving)
        # -------------------------
        self.help_above_ratio = float(_cfg("HELP_ABOVE_RATIO", 0.45))
        self.help_sh_margin = float(_cfg("HELP_ABOVE_SHOULDER_MARGIN", 0.08))
        self.help_min_rev = int(_cfg("HELP_REVERSALS_MIN", 2))
        self.help_strong_rev = int(_cfg("HELP_REVERSALS_STRONG", 3))

        # -------------------------
        # POINTING (base)
        # -------------------------
        self.point_err = float(_cfg("POINT_STRAIGHT_ERR_MAX_DEG", 22.0))
        self.point_ratio = float(_cfg("POINT_STRAIGHT_RATIO", 0.65))
        self.point_min_mag = float(_cfg("POINT_DIR_MIN_MAG", 0.06))
        self.point_require_elbow_stable = bool(_cfg("POINT_REQUIRE_ELBOW_STABLE", True))

        # -------------------------
        # POINTING (anti-noise gates you added)
        # -------------------------
        self.point_elbow_tol_deg = float(_cfg("POINT_ELBOW_STABLE_TOL_DEG", 10.0))
        self.point_elbow_stable_ratio = float(_cfg("POINT_ELBOW_STABLE_RATIO", 0.65))

        self.point_dir_sign_ratio = float(_cfg("POINT_DIR_SIGN_RATIO", 0.70))

        self.point_wrist_ahead_margin = float(_cfg("POINT_WRIST_AHEAD_ELBOW_MARGIN", 0.04))
        self.point_wrist_ahead_ratio = float(_cfg("POINT_WRIST_AHEAD_RATIO", 0.65))

        # shared
        self.min_valid = int(_cfg("GESTURE_MIN_SAMPLES", 6))

    # -------------------------
    # HELP
    # -------------------------

    def _help_arm(self, window: List[Dict[str, Any]], side: str) -> Tuple[bool, float, int, bool]:
        # 1) wrist high most of the window
        up_ok = P.wrist_is_high_most(
            window, side,
            above_ratio=self.help_above_ratio,
            shoulder_margin=self.help_sh_margin,
            min_valid=self.min_valid,
        )

        # 2) enough reversals
        rev = P.count_wrist_reversals(window, side, min_valid=self.min_valid)
        ok = up_ok and (rev >= self.help_min_rev)

        # confidence based on reversals (only meaningful if wrist is up)
        if not up_ok:
            return False, 0.0, rev, up_ok

        if rev >= self.help_strong_rev:
            score = 1.0
        else:
            score = 0.6 + 0.4 * (rev - self.help_min_rev) / max(1, (self.help_strong_rev - self.help_min_rev))

        return ok, float(max(0.0, min(1.0, score))), rev, up_ok

    # -------------------------
    # POINTING gates (implemented here, but prefer predicates.py if present)
    # -------------------------

    def _elbow_stable_most(self, window: List[Dict[str, Any]], side: str) -> bool:
        """
        Uses predicates.elbow_angle_stable_most if you added it.
        Otherwise uses a simple frame-to-frame delta stability test.
        """
        fn = getattr(P, "elbow_angle_stable_most", None)
        if callable(fn):
            return bool(fn(
                window, side,
                tol_deg=self.point_elbow_tol_deg,
                ratio=self.point_elbow_stable_ratio,
                min_valid=self.min_valid,
            ))

        # fallback: frame-to-frame delta <= tol for MOST of valid deltas
        k = f"elbow_angle_deg_{side}"
        vals = []
        for f in window:
            v = f.get(k, None)
            if v is None:
                continue
            try:
                vals.append(float(v))
            except Exception:
                pass
        if len(vals) < max(2, self.min_valid):
            return False

        deltas = [abs(vals[i] - vals[i - 1]) for i in range(1, len(vals))]
        if not deltas:
            return False
        stable = sum(d <= self.point_elbow_tol_deg for d in deltas) / len(deltas)
        return stable >= self.point_elbow_stable_ratio

    def _dir_consistent(self, window: List[Dict[str, Any]], side: str, direction: str) -> bool:
        """
        Uses predicates.point_dir_consistent if you added it.
        Otherwise checks sign+mag on MOST of valid frames.
        """
        fn = getattr(P, "point_dir_consistent", None)
        if callable(fn):
            return bool(fn(
                window, side,
                direction=direction,
                min_mag=self.point_min_mag,
                ratio=self.point_dir_sign_ratio,
                min_valid=self.min_valid,
            ))

        k = f"dir_x_norm_{side}"
        votes = []
        for f in window:
            dx = f.get(k, None)
            if dx is None:
                continue
            try:
                dx = float(dx)
            except Exception:
                continue
            if direction == "RIGHT":
                votes.append(dx > self.point_min_mag)
            else:
                votes.append(dx < -self.point_min_mag)

        if len(votes) < self.min_valid:
            return False
        return (sum(votes) / len(votes)) >= self.point_dir_sign_ratio

    def _wrist_ahead_of_elbow(self, window: List[Dict[str, Any]], side: str, direction: str) -> bool:
        """
        Uses predicates.wrist_ahead_of_elbow_most if you added it.
        Otherwise checks x(wrist) vs x(elbow) with a margin on MOST valid frames.

        Requires features: wrist_x_L/R and elbow_x_L/R in features.py.
        """
        fn = getattr(P, "wrist_ahead_of_elbow_most", None)
        if callable(fn):
            return bool(fn(
                window, side,
                direction=direction,
                margin=self.point_wrist_ahead_margin,
                ratio=self.point_wrist_ahead_ratio,
                min_valid=self.min_valid,
            ))

        k_wx = f"wrist_x_{side}"
        k_ex = f"elbow_x_{side}"

        votes = []
        for f in window:
            wx = f.get(k_wx, None)
            ex = f.get(k_ex, None)
            if wx is None or ex is None:
                continue
            try:
                wx = float(wx)
                ex = float(ex)
            except Exception:
                continue

            if direction == "RIGHT":
                votes.append(wx > ex + self.point_wrist_ahead_margin)
            else:
                votes.append(wx < ex - self.point_wrist_ahead_margin)

        if len(votes) < self.min_valid:
            return False
        return (sum(votes) / len(votes)) >= self.point_wrist_ahead_ratio

    # -------------------------
    # POINTING (single arm)
    # -------------------------

    def _point_arm(self, window: List[Dict[str, Any]], side: str) -> Tuple[Optional[str], float, Dict[str, bool]]:
        """
        Returns:
          (direction_str | None, score, gate_flags)
        """
        if not window:
            return None, 0.0, {}

        gates = {
            "straight": False,
            "elbow_stable": False,
            "dir_consistent": False,
            "wrist_ahead": False,
        }

        # 1) arm straight MOST of window
        if not P.arm_straight_most(
            window, side,
            max_err_deg=self.point_err,
            ratio=self.point_ratio,
            min_valid=self.min_valid,
        ):
            return None, 0.0, gates
        gates["straight"] = True

        # 2) direction from median dx
        dir_lr = P.point_dir_from_window(
            window, side,
            min_mag=self.point_min_mag,
            min_valid=self.min_valid,
        )
        if dir_lr is None:
            return None, 0.0, gates

        # 3) elbow stable MOST_OF (degree tol + ratio)
        if self.point_require_elbow_stable:
            if not self._elbow_stable_most(window, side):
                return None, 0.0, gates
            gates["elbow_stable"] = True
        else:
            gates["elbow_stable"] = True

        # 4) direction consistent (sign + mag MOST_OF)
        if not self._dir_consistent(window, side, dir_lr):
            return None, 0.0, gates
        gates["dir_consistent"] = True

        # 5) wrist ahead of elbow (geometry gate)
        if not self._wrist_ahead_of_elbow(window, side, dir_lr):
            return None, 0.0, gates
        gates["wrist_ahead"] = True

        # score: based on last dx magnitude (clipped) + a bonus for passing gates
        latest = window[-1]
        dx = latest.get(f"dir_x_norm_{side}", None)
        try:
            dx = float(dx) if dx is not None else 0.0
        except Exception:
            dx = 0.0

        s_dir = min(1.0, abs(dx) / max(1e-6, self.point_min_mag))
        # small bias upward if all gates pass (they did if we're here)
        score = 0.25 + 0.75 * s_dir
        return dir_lr, float(max(0.0, min(1.0, score))), gates

    # -------------------------
    # PUBLIC: classify window
    # -------------------------

    def classify(self, window: List[Dict[str, Any]]) -> Tuple[GestureResult, RuleDebug]:
        dbg = RuleDebug()

        # HELP: one arm is enough
        okL, sL, revL, upL = self._help_arm(window, "L")
        okR, sR, revR, upR = self._help_arm(window, "R")
        dbg.help_L, dbg.help_R = okL, okR
        dbg.help_rev_L, dbg.help_rev_R = revL, revR
        dbg.help_up_L, dbg.help_up_R = upL, upR

        if okL or okR:
            if sL >= sR:
                return GestureResult(WAVING_FOR_HELP, confidence=sL, arm="L"), dbg
            return GestureResult(WAVING_FOR_HELP, confidence=sR, arm="R"), dbg

        # POINT: choose best arm
        dirL, sPL, gL = self._point_arm(window, "L")
        dirR, sPR, gR = self._point_arm(window, "R")

        dbg.point_dir_L, dbg.point_dir_R = dirL, dirR

        dbg.point_straight_L = bool(gL.get("straight", False))
        dbg.point_straight_R = bool(gR.get("straight", False))
        dbg.point_elbow_stable_L = bool(gL.get("elbow_stable", False))
        dbg.point_elbow_stable_R = bool(gR.get("elbow_stable", False))
        dbg.point_dir_consistent_L = bool(gL.get("dir_consistent", False))
        dbg.point_dir_consistent_R = bool(gR.get("dir_consistent", False))
        dbg.point_wrist_ahead_L = bool(gL.get("wrist_ahead", False))
        dbg.point_wrist_ahead_R = bool(gR.get("wrist_ahead", False))

        dbg.point_ok_L = dirL is not None
        dbg.point_ok_R = dirR is not None
        dbg.point_score_L = float(sPL)
        dbg.point_score_R = float(sPR)

        if dirL is None and dirR is None:
            return GestureResult(UNKNOWN, confidence=0.0, arm=None), dbg

        # pick best score among valid arms
        if (dirR is not None) and (sPR >= sPL):
            label = POINT_RIGHT if dirR == "RIGHT" else POINT_LEFT
            return GestureResult(label, confidence=sPR, arm="R"), dbg

        label = POINT_RIGHT if dirL == "RIGHT" else POINT_LEFT
        return GestureResult(label, confidence=sPL, arm="L"), dbg

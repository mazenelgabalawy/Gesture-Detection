# gesture_state.py (replace TrackGestureState + update)
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple

import config as cfg
from labels import UNKNOWN, GestureResult


def _cfg(name: str, default):
    return getattr(cfg, name, default)


@dataclass
class TrackGestureState:
    label: str = UNKNOWN
    label_until_t: float = 0.0     # latch expiry
    cooldown_until_t: float = 0.0  # block switching to other gestures until this time

    cand_label: str = UNKNOWN
    cand_since_t: float = 0.0


class GestureState:
    def __init__(self):
        self.hold_sec = float(_cfg("GESTURE_HOLD_SEC", 0.15))
        self.latch_sec = float(_cfg("GESTURE_LATCH_SEC", 0.8))
        self.cooldown_sec = float(_cfg("GESTURE_COOLDOWN_SEC", 0.8))
        self._st: Dict[int, TrackGestureState] = {}

    def clear_track(self, tid: int) -> None:
        self._st.pop(int(tid), None)

    def update(self, tid: int, t: float, result: GestureResult) -> Tuple[str, bool]:
        tid = int(tid)
        t = float(t)
        st = self._st.get(tid)
        if st is None:
            st = TrackGestureState(label=UNKNOWN, label_until_t=0.0, cooldown_until_t=0.0,
                                   cand_label=UNKNOWN, cand_since_t=t)
            self._st[tid] = st

        new = result.label

        # Candidate tracking
        if new != st.cand_label:
            st.cand_label = new
            st.cand_since_t = t

        cand_held = (t - st.cand_since_t) >= self.hold_sec

        # If we're currently latched (show current label until expiry)
        latched_active = (st.label != UNKNOWN) and (t < st.label_until_t)

        # During cooldown, block switching to a DIFFERENT non-UNKNOWN label
        in_cooldown = t < st.cooldown_until_t

        # If classifier proposes a new gesture
        if cand_held and new != UNKNOWN:
            # If cooldown and different label, ignore
            if in_cooldown and (new != st.label):
                return st.label, False

            # Accept new label (or refresh latch if same)
            changed = (new != st.label)
            st.label = new
            st.label_until_t = t + self.latch_sec
            st.cooldown_until_t = t + self.cooldown_sec
            return st.label, changed

        # If classifier proposes UNKNOWN:
        # - if latched, keep showing latched label
        if latched_active:
            return st.label, False

        # latch expired -> allow UNKNOWN
        changed = (st.label != UNKNOWN)
        st.label = UNKNOWN
        return st.label, changed

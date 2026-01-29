# gesture_pipeline.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple

import config as cfg
from labels import GestureResult, UNKNOWN
from gesture_buffer import GestureBuffer
from gesture_rules import GestureRules, RuleDebug
from gesture_state import GestureState


@dataclass
class PipelineOut:
    label: str
    changed: bool
    raw: GestureResult
    debug: Optional[RuleDebug] = None
    window_len: int = 0
    window_span: float = 0.0


class GesturePipeline:
    """
    High-level per-track gesture detection pipeline.

    Flow:
      feature -> buffer -> window -> rules -> state -> final label
    """

    def __init__(self, fps: float, pose_every_n_frames: int):
        self.buf = GestureBuffer(fps=float(fps), pose_every_n_frames=int(pose_every_n_frames))
        self.rules = GestureRules()
        self.state = GestureState()

        self.min_samples = int(getattr(cfg, "GESTURE_MIN_SAMPLES", 6))
        self.enable_debug = bool(getattr(cfg, "GESTURE_DEBUG", False))

    def clear_track(self, tid: int) -> None:
        self.buf.clear_track(tid)
        self.state.clear_track(tid)

    def update_track(self, tid: int, feat: Dict[str, Any]) -> PipelineOut:
        """
        Push new feature sample, classify based on window, apply state machine.
        """
        tid = int(tid)
        t = float(feat["t"])

        prev = self.buf.last_feat(tid)
        self.buf.push(tid, feat)

        window = self.buf.window(tid)
        if len(window) < self.min_samples:
            # Not enough data yet: return UNKNOWN (no cooldown logic yet)
            raw = GestureResult(UNKNOWN, confidence=0.0, arm=None)
            label, changed = self.state.update(tid, t, raw)
            return PipelineOut(label=label, changed=changed, raw=raw, debug=None, window_len=len(window), window_span=0.0)

        span = float(window[-1]["t"] - window[0]["t"]) if len(window) >= 2 else 0.0
        raw, dbg = self.rules.classify(window)

        label, changed = self.state.update(tid, t, raw)

        return PipelineOut(
            label=label,
            changed=changed,
            raw=raw,
            debug=dbg if self.enable_debug else None,
            window_len=len(window),
            window_span=span,
        )

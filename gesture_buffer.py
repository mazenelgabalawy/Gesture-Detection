# gesture_buffer.py
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional

import config as cfg


@dataclass
class TrackBuffer:
    feats: Deque[dict]


class GestureBuffer:
    def __init__(self, fps: float, pose_every_n_frames: int):
        self.fps = float(fps) if fps and fps > 0 else 30.0
        self.pose_every_n = int(pose_every_n_frames) if pose_every_n_frames > 0 else 1
        self.pose_hz = self.fps / self.pose_every_n

        self.window_sec = float(cfg.GESTURE_WINDOW_SEC)
        self.margin_sec = float(getattr(cfg, "GESTURE_BUFFER_MARGIN", 0.0))
        self.min_samples = int(getattr(cfg, "GESTURE_MIN_SAMPLES", 1))

        maxlen = int((self.window_sec + self.margin_sec) * self.pose_hz) + 4
        self.maxlen = max(8, maxlen)

        self._buf: Dict[int, TrackBuffer] = {}
        self._last_feat: Dict[int, dict] = {}

    def clear_track(self, tid: int) -> None:
        self._buf.pop(int(tid), None)
        self._last_feat.pop(int(tid), None)

    def last_feat(self, tid: int) -> Optional[dict]:
        return self._last_feat.get(int(tid), None)

    def push(self, tid: int, feat: dict) -> None:
        tid = int(tid)
        if tid not in self._buf:
            self._buf[tid] = TrackBuffer(feats=deque(maxlen=self.maxlen))
        dq = self._buf[tid].feats
        dq.append(feat)
        self._last_feat[tid] = feat
        self._trim_by_time(dq)

    def _trim_by_time(self, dq: Deque[dict]) -> None:
        if not dq:
            return
        t_now = float(dq[-1].get("t", 0.0))
        keep_after = t_now - (self.window_sec + self.margin_sec)
        while len(dq) > 1:
            if float(dq[0].get("t", 0.0)) >= keep_after:
                break
            dq.popleft()

    def window(self, tid: int) -> List[dict]:
        tid = int(tid)
        tb = self._buf.get(tid, None)
        if tb is None or not tb.feats:
            return []
        dq = tb.feats
        t_now = float(dq[-1].get("t", 0.0))
        start_t = t_now - self.window_sec
        return [f for f in dq if float(f.get("t", 0.0)) >= start_t]

    def has_enough_data(self, tid: int) -> bool:
        return len(self.window(tid)) >= self.min_samples

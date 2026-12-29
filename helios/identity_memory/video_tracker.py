"""CoTracker3 as ``SurfelMap.track_fn``: short-range tracking through the video frames around two writes.

Write keys are anchor indices; ``frame_fn(i)`` returns video frame ``i`` and anchor ``k`` is video frame
``dense * k`` (``dense`` = 1: the anchors are the video). Two windows:

- ``segment``: the frames from the previous write's key to this one (subsampled to at most ``max_len``;
  backwards in time when the key decreases, e.g. a replayed segment), queried at the first frame.
- ``chunk``: every frame of the ``chunk``-anchor chunk holding the current write, extended to the previous
  write (one inference sees the whole chunk, as the world model generates it); queried at the previous
  write's frame, tracked forwards or backwards.

The landing and score are the position and visibility at the current write's frame. Long-range keyframe
matching stays with ``flow_fn``.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch

_MODEL = None


def load_cotracker(device) -> torch.nn.Module:
    global _MODEL
    if _MODEL is None:
        _MODEL = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline").eval().to(device)
    return _MODEL


class VideoTracker:
    def __init__(self, frame_fn: Callable[[int], np.ndarray], device, max_gap: int = 66, max_len: int = 34,
                 batch: int = 4096, window: str = "segment", dense: int = 1, chunk: int = 9,
                 last_key: int | None = None, resolution: tuple[int, int] | None = None):
        if window not in ("segment", "chunk"):
            raise ValueError(f"unknown window {window!r}")
        self.frame_fn = frame_fn
        self.device = torch.device(device)
        self.model = load_cotracker(self.device)
        self.resolution = resolution
        self.max_gap, self.max_len, self.batch = max_gap, max_len, batch
        self.window, self.dense, self.chunk, self.last_key = window, dense, chunk, last_key
        self.calls = 0
        self.seconds = 0.0
        self.frames_seen = 0

    def _frames(self, a: int, b: int):
        """Video frame indices of the window and the positions of ``a`` and ``b`` in it."""

        if self.window == "segment":
            gap = abs(b - a) * self.dense
            if gap > self.max_gap:
                return None
            step = -(-gap // (self.max_len - 1))
            sign = 1 if b > a else -1
            keys = list(range(self.dense * a, self.dense * b, sign * step)) + [self.dense * b]
            return keys, 0, len(keys) - 1
        start = self.chunk * (b // self.chunk)
        end = start + self.chunk - 1
        if self.last_key is not None:
            end = min(end, self.last_key)
        lo, hi = min(a, start), max(a, end)
        if hi - lo > 2 * self.chunk:
            return None
        keys = list(range(self.dense * lo, self.dense * hi + 1))
        return keys, self.dense * (a - lo), self.dense * (b - lo)

    @torch.no_grad()
    def __call__(self, key_a, key_b, uv: torch.Tensor):
        a, b = int(key_a), int(key_b)
        if a == b:
            return None
        window = self._frames(a, b)
        if window is None:
            return None
        keys, ta, tb = window
        started = time.perf_counter()
        video = torch.from_numpy(np.stack([np.asarray(self.frame_fn(k)) for k in keys])).to(self.device)
        video = video.permute(0, 3, 1, 2)[None].float()
        out_uv, out_score = [], []
        for start in range(0, uv.shape[0], self.batch):
            part = uv[start : start + self.batch].float()
            queries = torch.cat((torch.full_like(part[:, :1], float(ta)), part), 1)[None]
            tracks, visible = self._run(video, queries, tb < ta)
            out_uv.append(tracks[0, tb])
            out_score.append(visible[0, tb].float())
        self.calls += 1
        self.frames_seen += len(keys)
        self.seconds += time.perf_counter() - started
        return torch.cat(out_uv).to(uv.dtype), torch.cat(out_score).to(uv.device)

    @torch.no_grad()
    def track_window(self, key_a, key_b, uv: torch.Tensor):
        """Positions and visibility at every frame of the window (for visualisation): ``frames, uv [T,N,2], vis [T,N]``."""

        a, b = int(key_a), int(key_b)
        keys, ta, tb = self._frames(a, b)
        video = torch.from_numpy(np.stack([np.asarray(self.frame_fn(k)) for k in keys])).to(self.device)
        video = video.permute(0, 3, 1, 2)[None].float()
        queries = torch.cat((torch.full_like(uv[:, :1], float(ta)), uv.float()), 1)[None]
        tracks, visible = self._run(video, queries, True)
        return keys, tracks[0], visible[0].float()

    def _run(self, video, queries, backward: bool):
        """The predictor resizes the video to ``interp_shape`` (384 x 512 by default); ``resolution`` overrides it."""

        if self.resolution is None:
            return self.model(video, queries=queries, backward_tracking=backward)
        default = self.model.interp_shape
        self.model.interp_shape = tuple(self.resolution)
        try:
            return self.model(video, queries=queries, backward_tracking=backward)
        finally:
            self.model.interp_shape = default

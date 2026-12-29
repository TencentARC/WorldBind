"""Causal pose refinement: new views are registered against views already in memory.

``register`` refines the poses (and one shared depth scale) of a few new views with
UFM correspondences to fixed, already written views; the fixed views never move, so
nothing written earlier has to be rewritten.

``OnlineBA`` walks a ``stream_memory.PreparedVideo`` in chunk order:

* ``calibrate()``: joint BA over the first ``calib_chunks`` chunks, including the shared
  focal multiplier and principal offset, which are then frozen. A causal evaluation reads
  no target before chunk ``RECENT + 1``, so these chunks can be written after it.
* ``predict(chunk)``: provisional cameras for a chunk not yet seen, from the rigid
  correction of the latest refined anchor applied to the raw relative motion.
* ``step(chunk)``: registers all anchors of ``chunk`` (generated together) against
  chunk ``chunk-1`` and the past anchors nearest to it in pose.

Every refined camera lands in ``prepared.refined`` so ``_view_arrays`` returns it.
"""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import torch

from helios.identity_memory.pose_refine import (
    RefineConfig,
    collect_matches,
    gap_pairs,
    refine_poses,
    reprojection_error,
)

NEW_GAPS = (1, 2, 4, 8)
MIN_MATCHES = 200


def pose_neighbors(centers: np.ndarray, forwards: np.ndarray, c2w: np.ndarray, unit: float, k: int,
                   max_deg: float = 60.0) -> list[int]:
    """Indices of the ``k`` cameras closest to ``c2w`` in ``distance / (4 unit) + angle / 20deg``."""

    if len(centers) == 0 or k <= 0:
        return []
    dist = np.linalg.norm(centers - c2w[:3, 3], axis=1) / max(4.0 * unit, 1e-6)
    angle = np.degrees(np.arccos(np.clip(forwards @ c2w[:3, 2], -1.0, 1.0)))
    score = np.where(angle < max_deg, dist + angle / 20.0, np.inf)
    order = [int(i) for i in np.argsort(score) if np.isfinite(score[i])]
    return order[:k]


def register(new_views: list[tuple], fixed_views: list[tuple], flow_fn, config: RefineConfig,
             new_from: list[int] | None = None) -> dict | None:
    """Refines ``new_views`` (``(rgb, depth, c2w, intr)``) against ``fixed_views``.

    Pairs are every new view in ``new_from`` (default all) to every fixed view, plus
    ``NEW_GAPS`` pairs among the new views. All new views share one depth scale.
    Returns ``None`` when fewer than ``MIN_MATCHES`` correspondences survive.
    """

    fixed_count, new_count = len(fixed_views), len(new_views)
    views = list(fixed_views) + list(new_views)
    sources = range(new_count) if new_from is None else new_from
    pairs = [(fixed_count + n, f) for n in sources for f in range(fixed_count)]
    pairs += [(fixed_count + a, fixed_count + b) for a, b in gap_pairs(new_count, NEW_GAPS)]
    started = time.perf_counter()
    matches = collect_matches(views, flow_fn, config, pairs=pairs)
    collect_s = time.perf_counter() - started
    count = int(matches["a"].numel())
    if count < MIN_MATCHES:
        return None
    c2w = np.stack([np.asarray(v[2], np.float64) for v in views])
    intr = np.stack([np.asarray(v[3], np.float64).reshape(4) for v in views])
    fixed = np.arange(len(views)) < fixed_count
    groups = np.where(fixed, np.arange(len(views)), len(views))
    device = matches["a"].device
    before = reprojection_error(torch.as_tensor(c2w, device=device), torch.as_tensor(intr, device=device), matches)
    result = refine_poses(c2w, intr, matches, replace(config, refine_intrinsics=False), scale_groups=groups,
                          fixed=fixed)
    after = reprojection_error(torch.as_tensor(result["c2w"], device=device), torch.as_tensor(intr, device=device),
                               matches, torch.as_tensor(result["depth_scale"], device=device, dtype=torch.float64))
    return {
        "c2w": result["c2w"][fixed_count:],
        "scale": float(result["depth_scale"][fixed_count]),
        "matches": count,
        "reproj_before": float(before.median()),
        "reproj_after": float(after.median()),
        "collect_s": collect_s,
        "solve_s": result["seconds"],
    }


class OnlineBA:
    def __init__(self, prepared, flow_fn, config: RefineConfig | None = None, calib_chunks: int = 3,
                 neighbors: int = 6, steps: int = 600, predict: str = "local", trans_sigma: float = 0.002):
        from helios.identity_memory.stream_memory import _view_arrays

        if predict not in ("local", "chain"):
            raise ValueError(f"unknown predict {predict!r}")
        self.prepared = prepared
        self.flow_fn = flow_fn
        self.config = config or RefineConfig()
        self.step_config = replace(self.config, steps=steps, trans_sigma=trans_sigma)
        self.predict_mode = predict
        self.calib_chunks = int(calib_chunks)
        self.neighbors = int(neighbors)
        prepared.refined = None
        slots = prepared.valid.shape[1]
        self.raw = {(c, s): _view_arrays(prepared, c, s) for c in range(prepared.chunks) for s in range(slots)
                    if prepared.valid[c, s]}
        prepared.refined = {}
        self.final: set[tuple[int, int]] = set()
        self.focal_scale = 1.0
        self.principal_offset = np.zeros(2)
        self.log: list[dict] = []

    def _intr(self, key) -> np.ndarray:
        intr = np.asarray(self.raw[key][3], np.float64).reshape(4).copy()
        intr[:2] *= self.focal_scale
        intr[2:] += self.principal_offset
        return intr

    def _keys(self, chunk: int) -> list[tuple[int, int]]:
        return [(c, s) for (c, s) in sorted(self.raw) if c == chunk]

    def calibrate(self) -> dict:
        keys = [key for key in sorted(self.raw) if key[0] < self.calib_chunks]
        views = [self.raw[key] for key in keys]
        started = time.perf_counter()
        matches = collect_matches(views, self.flow_fn, self.config)
        c2w = np.stack([np.asarray(v[2], np.float64) for v in views])
        intr = np.stack([np.asarray(v[3], np.float64).reshape(4) for v in views])
        result = refine_poses(c2w, intr, matches, self.config, scale_groups=np.array([c for c, _ in keys]))
        self.focal_scale = float(result["focal_scale"])
        self.principal_offset = np.asarray(result["principal_offset"], np.float64)
        for i, key in enumerate(keys):
            self.prepared.refined[key] = (result["c2w"][i], self._intr(key), float(result["depth_scale"][i]))
            self.final.add(key)
        stats = {"chunk": -1, "anchors": len(keys), "matches": int(matches["a"].numel()),
                 "focal_scale": self.focal_scale, "principal_offset": self.principal_offset.tolist(),
                 "seconds": time.perf_counter() - started}
        self.log.append(stats)
        return stats

    def _anchor_before(self, chunk: int):
        done = [key for key in self.final if key[0] < chunk]
        return max(done) if done else None

    def _predicted(self, key):
        anchor = self._anchor_before(key[0])
        raw_c2w = np.asarray(self.raw[key][2], np.float64)
        if anchor is None:
            return raw_c2w, 1.0
        ref_c2w, _intr, factor = self.prepared.refined[anchor]
        ref_c2w = np.asarray(ref_c2w, np.float64)
        anchor_raw = np.asarray(self.raw[anchor][2], np.float64)
        if self.predict_mode == "chain":
            return ref_c2w @ np.linalg.inv(anchor_raw) @ raw_c2w, factor
        out = raw_c2w.copy()
        out[:3, :3] = raw_c2w[:3, :3] @ (anchor_raw[:3, :3].T @ ref_c2w[:3, :3])
        return out, factor

    def predict(self, chunk: int) -> None:
        for key in self._keys(chunk):
            if key not in self.final:
                c2w, factor = self._predicted(key)
                self.prepared.refined[key] = (c2w, self._intr(key), factor)

    def step(self, chunk: int) -> dict:
        keys = self._keys(chunk)
        if not keys:
            return {}
        started = time.perf_counter()
        init = {key: self._predicted(key) for key in keys}
        factor0 = init[keys[0]][1]
        new_views = [(self.raw[k][0], self.raw[k][1] * np.float32(factor0), init[k][0], self._intr(k)) for k in keys]
        prev = [key for key in sorted(self.final) if key[0] == chunk - 1 and key[1] in (0, 4, 8)]
        older = [key for key in sorted(self.final) if key[0] < chunk - 1]
        if older:
            cams = np.stack([np.asarray(self.prepared.refined[k][0], np.float64) for k in older])
            centers = cams[:, :3, 3]
            ordered = np.stack([np.asarray(self.prepared.refined[k][0], np.float64)[:3, 3] for k in sorted(self.final)])
            unit = float(np.median(np.linalg.norm(np.diff(ordered, axis=0), axis=1))) if len(ordered) > 1 else 1.0
            query = new_views[len(new_views) // 2][2]
            prev += [older[i] for i in pose_neighbors(centers, cams[:, :3, 2], query, unit, self.neighbors)]
        fixed_views = []
        for key in prev:
            c2w, intr, factor = self.prepared.refined[key]
            fixed_views.append((self.raw[key][0], self.raw[key][1] * np.float32(factor), c2w, intr))
        sources = [i for i, key in enumerate(keys) if key[1] % 2 == 0]
        result = register(new_views, fixed_views, self.flow_fn, self.step_config, new_from=sources)
        for i, key in enumerate(keys):
            if result is None:
                c2w, scale = init[key][0], 1.0
            else:
                c2w, scale = result["c2w"][i], result["scale"]
            self.prepared.refined[key] = (c2w, self._intr(key), factor0 * scale)
            self.final.add(key)
        stats = {"chunk": chunk, "fixed": len(fixed_views), "seconds": time.perf_counter() - started}
        if result is not None:
            stats.update({k: result[k] for k in ("matches", "scale", "reproj_before", "reproj_after")})
        self.log.append(stats)
        return stats

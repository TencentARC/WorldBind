"""Causal per-chunk scale correction for streaming depth.

Pose-conditioned DA3 takes its scale from the camera translation. When the
camera barely moves inside a window that scale is unconstrained, and adjacent
chunks can disagree by 2x or more. Chunk c is rescaled by one factor so its
anchors agree with the already corrected anchors of chunk c-1. Small
disagreements are left alone, so the factors do not drift on clean videos.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from helios.identity_memory.sources import denormalize_intrinsics
from helios.identity_memory.stream_depth import (
    HEIGHT,
    WIDTH,
    resize_depth,
)


@dataclass(frozen=True)
class ScaleCorrectionConfig:
    # (slot in chunk c, slot in chunk c-1) pairs compared across the boundary.
    pairs: tuple[tuple[int, int], ...] = ((0, 8), (0, 6), (2, 8), (4, 8))
    # Corrections smaller than this ratio are not applied.
    min_jump: float = 1.15
    max_factor: float = 8.0
    min_pixels: int = 1500
    stride: int = 4
    iterations: int = 4


def _ray_terms(depth, c2w_a, intr_a, c2w_b, stride, far):
    ys, xs = np.mgrid[0:HEIGHT:stride, 0:WIDTH:stride]
    d = depth[ys, xs].astype(np.float64)
    keep = np.isfinite(d) & (d > 1e-4) & (d <= far)
    xs, ys, d = xs[keep].astype(np.float64), ys[keep].astype(np.float64), d[keep]
    fx, fy, cx, cy = (float(v) for v in np.asarray(intr_a).reshape(-1)[:4])
    ray = np.stack([(xs - cx) / fx, (ys - cy) / fy, np.ones_like(xs)], 0)
    c2w_a = np.asarray(c2w_a, np.float64)
    w2c_b = np.linalg.inv(np.asarray(c2w_b, np.float64))
    rot = w2c_b[:3, :3] @ c2w_a[:3, :3]
    offset = w2c_b[:3, :3] @ c2w_a[:3, 3] + w2c_b[:3, 3]
    # Point in camera b for scale k: k * d * (rot @ ray) + offset.
    return d * (rot @ ray), offset


def _sample(depth, u, v):
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    u1, v1 = np.minimum(u0 + 1, WIDTH - 1), np.minimum(v0 + 1, HEIGHT - 1)
    du, dv = u - u0, v - v0
    return (
        depth[v0, u0] * (1 - du) * (1 - dv) + depth[v0, u1] * du * (1 - dv)
        + depth[v1, u0] * (1 - du) * dv + depth[v1, u1] * du * dv
    )


def _ratios(dir_b, offset, depth_b, intr_b, k):
    """Per-pixel k' that would put the point on depth_b, given projections at scale k."""

    fx, fy, cx, cy = (float(v) for v in np.asarray(intr_b).reshape(-1)[:4])
    p = k * dir_b + offset[:, None]
    z = p[2]
    front = z > 1e-4
    u = np.where(front, fx * p[0] / np.maximum(z, 1e-4) + cx, -1.0)
    v = np.where(front, fy * p[1] / np.maximum(z, 1e-4) + cy, -1.0)
    inside = front & (u >= 0) & (u <= WIDTH - 1) & (v >= 0) & (v <= HEIGHT - 1) & (dir_b[2] > 1e-6)
    if not inside.any():
        return np.zeros(0)
    sampled = _sample(depth_b, u[inside], v[inside])
    ok = np.isfinite(sampled) & (sampled > 1e-4)
    return (sampled[ok] - offset[2]) / dir_b[2][inside][ok]


def estimate_factor(views_c, views_prev, config: ScaleCorrectionConfig):
    """Factor for chunk c given its views and the corrected views of chunk c-1.

    ``views_*`` map slot -> (depth[H,W], c2w, intr). Returns ``(factor, pixels,
    error_before, error_after)``, errors being the median relative depth miss.
    """

    terms = []
    for slot_c, slot_p in config.pairs:
        if slot_c not in views_c or slot_p not in views_prev:
            continue
        depth_a, c2w_a, intr_a = views_c[slot_c]
        depth_b, c2w_b, intr_b = views_prev[slot_p]
        far = np.nanpercentile(depth_a, 95)
        dir_b, offset = _ray_terms(depth_a, c2w_a, intr_a, c2w_b, config.stride, far)
        terms.append((dir_b, offset, depth_b, intr_b))
    if not terms:
        return 1.0, 0, float("nan"), float("nan")

    def needed(k):
        values = np.concatenate([_ratios(dir_b, offset, depth_b, intr_b, k) for dir_b, offset, depth_b, intr_b in terms])
        return values[np.isfinite(values) & (values > 0)]

    def error(k):
        values = needed(k)
        return float(np.median(np.abs(values / k - 1.0))) if values.size else float("nan")

    k = 1.0
    count = 0
    for _ in range(config.iterations):
        values = needed(k)
        count = int(values.size)
        if count < config.min_pixels:
            return 1.0, count, float("nan"), float("nan")
        k = float(np.clip(np.median(values), 1.0 / config.max_factor, config.max_factor))
    return k, count, error(1.0), error(k)


def chunk_scale_factors(depth, poses, k_norm, valid, config: ScaleCorrectionConfig | None = None):
    """One multiplicative factor per chunk; chunk 0 keeps 1.

    ``depth`` is the layer-1 array ``[C,9,h,w]``. Returns ``(factors[C], records)``.
    """

    config = config or ScaleCorrectionConfig()
    chunks = int(depth.shape[0])
    factors = np.ones(chunks, np.float64)
    records = []
    slots_c = sorted({a for a, _ in config.pairs})
    slots_p = sorted({b for _, b in config.pairs})

    def views(chunk, slots, factor):
        out = {}
        for slot in slots:
            if not bool(valid[chunk, slot]):
                continue
            d = resize_depth(np.asarray(depth[chunk, slot], np.float32)) * np.float32(factor)
            out[slot] = (d, np.asarray(poses[chunk, slot], np.float64), denormalize_intrinsics(k_norm[chunk, slot], HEIGHT, WIDTH))
        return out

    for chunk in range(1, chunks):
        prev = views(chunk - 1, slots_p, factors[chunk - 1])
        raw = views(chunk, slots_c, 1.0)
        factor, pixels, before, after = estimate_factor(raw, prev, config)
        applied = 1.0
        if (
            pixels >= config.min_pixels
            and max(factor, 1.0 / factor) >= config.min_jump
            and np.isfinite(after)
            and (not np.isfinite(before) or after < before)
        ):
            applied = factor
        # The estimate is against the corrected chunk c-1, so it is already absolute.
        factors[chunk] = applied
        records.append({"chunk": chunk, "estimate": factor, "applied": applied, "pixels": pixels,
                        "before": before, "after": after})
    return factors, records

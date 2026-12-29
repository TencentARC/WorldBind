"""Refine anchor poses so that depth + pose reproduce the image motion.

Training-feature poses are estimated by DA3 and disagree with dense optical
flow by 1-5 px over 16 frames, while the flow itself is cycle-consistent to
~0.15 px. This module collects forward-backward checked UFM correspondences
between anchors at a few frame gaps and solves a small bundle adjustment over

* a pose update per anchor (axis-angle rotation and camera-centre offset),
* a log depth scale per anchor,
* a log depth offset per source point (prior ``point_sigma``),

with a Huber reprojection loss in pixels. Anchor 0 is the gauge. Inputs and
outputs live in the scaled metric frame of ``stream_memory._view_arrays``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from helios.identity_memory.surfel_map import sample_flow


@dataclass
class RefineConfig:
    gaps: tuple[int, ...] = (1, 2, 4, 8, 16)
    stride: int = 16
    cov_min: float = 0.5
    cycle_px: float = 1.0
    huber_px: float = 2.0
    point_sigma: float = 0.1
    scale_sigma: float = 0.5
    rot_sigma: float = 0.05
    trans_sigma: float = 0.5
    steps: int = 3000
    lr: float = 3e-3
    # One focal multiplier and principal-point offset (px) shared by the whole video.
    refine_intrinsics: bool = True


def _rodrigues(w: torch.Tensor) -> torch.Tensor:
    theta = w.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    k = w / theta
    kx, ky, kz = k.unbind(-1)
    zero = torch.zeros_like(kx)
    skew = torch.stack((zero, -kz, ky, kz, zero, -kx, -ky, kx, zero), -1).view(*w.shape[:-1], 3, 3)
    eye = torch.eye(3, device=w.device, dtype=w.dtype).expand_as(skew)
    s, c = torch.sin(theta)[..., None], torch.cos(theta)[..., None]
    return eye + s * skew + (1 - c) * (skew @ skew)


def gap_pairs(count: int, gaps) -> list[tuple[int, int]]:
    return [(a, a + gap) for gap in gaps for a in range(count - gap)]


def collect_matches(views: list[tuple], flow_fn, config: RefineConfig, gaps=None, pairs=None) -> dict:
    """Checked correspondences between ``views[i]`` and ``views[i+g]`` (or the given ``pairs``).

    Views are ``(rgb, depth, c2w, intr)``.
    """

    device = torch.device("cuda")
    height, width = views[0][1].shape
    half = config.stride // 2
    ys, xs = torch.meshgrid(
        torch.arange(half, height, config.stride, device=device, dtype=torch.float32),
        torch.arange(half, width, config.stride, device=device, dtype=torch.float32),
        indexing="ij",
    )
    grid = torch.stack((xs.reshape(-1), ys.reshape(-1)), -1)
    rgbs = [torch.from_numpy(np.ascontiguousarray(v[0])).permute(2, 0, 1).to(device) for v in views]
    depths = [torch.from_numpy(np.asarray(v[1], np.float32)).to(device) for v in views]
    out = {"a": [], "b": [], "uv_a": [], "uv_b": [], "z": []}
    for a, b in pairs if pairs is not None else gap_pairs(len(views), gaps or config.gaps):
        fab, cab = flow_fn(rgbs[a], rgbs[b])
        fba, cba = flow_fn(rgbs[b], rgbs[a])
        land, score = sample_flow(fab, cab, grid)
        back, back_score = sample_flow(fba, cba, land)
        z = depths[a][grid[:, 1].long(), grid[:, 0].long()]
        ok = (score > config.cov_min) & (back_score > config.cov_min) & (z > 1e-4)
        ok &= (back - grid).norm(dim=-1) < config.cycle_px
        ok &= (land[:, 0] >= 0) & (land[:, 0] <= width - 1) & (land[:, 1] >= 0) & (land[:, 1] <= height - 1)
        count = int(ok.sum())
        out["a"].append(torch.full((count,), a, device=device, dtype=torch.long))
        out["b"].append(torch.full((count,), b, device=device, dtype=torch.long))
        out["uv_a"].append(grid[ok])
        out["uv_b"].append(land[ok])
        out["z"].append(z[ok])
    if not out["a"]:
        empty = torch.zeros(0, device=device)
        return {"a": empty.long(), "b": empty.long(), "uv_a": empty.view(0, 2), "uv_b": empty.view(0, 2), "z": empty}
    return {key: torch.cat(value) for key, value in out.items()}


def _project(c2w_a, c2w_b, intr_a, intr_b, uv_a, z):
    ray = torch.stack(((uv_a[:, 0] - intr_a[:, 2]) / intr_a[:, 0], (uv_a[:, 1] - intr_a[:, 3]) / intr_a[:, 1],
                       torch.ones_like(z)), -1)
    world = torch.einsum("nij,nj->ni", c2w_a[:, :3, :3], ray * z[:, None]) + c2w_a[:, :3, 3]
    local = torch.einsum("nji,nj->ni", c2w_b[:, :3, :3], world - c2w_b[:, :3, 3])
    zs = local[:, 2].clamp_min(1e-4)
    return torch.stack((intr_b[:, 0] * local[:, 0] / zs + intr_b[:, 2], intr_b[:, 1] * local[:, 1] / zs + intr_b[:, 3]), -1)


def reprojection_error(c2ws: torch.Tensor, intrs: torch.Tensor, matches: dict, scales: torch.Tensor | None = None):
    a, b = matches["a"], matches["b"]
    z = matches["z"] if scales is None else matches["z"] * scales[a]
    pred = _project(c2ws[a], c2ws[b], intrs[a], intrs[b], matches["uv_a"], z)
    return (pred - matches["uv_b"]).norm(dim=-1)


def refine_poses(c2ws: np.ndarray, intrs: np.ndarray, matches: dict, config: RefineConfig,
                 scale_groups: np.ndarray | None = None, fixed: np.ndarray | None = None) -> dict:
    """Returns refined ``c2w [N,4,4]``, per-anchor ``depth_scale [N]`` and loss history.

    ``scale_groups [N]`` lets anchors share one depth scale (e.g. the DA3 chunk). ``fixed [N]``
    anchors keep their pose and the scale of their group (default: anchor 0, the gauge).
    """

    device = matches["a"].device
    started = time.perf_counter()
    c2w0 = torch.as_tensor(np.asarray(c2ws), dtype=torch.float64, device=device)
    intr = torch.as_tensor(np.asarray(intrs), dtype=torch.float64, device=device)
    count = c2w0.shape[0]
    if scale_groups is None:
        scale_groups = np.arange(count)
    _, group = np.unique(np.asarray(scale_groups), return_inverse=True)
    group = torch.as_tensor(group, device=device)
    if fixed is None:
        fixed = np.arange(count) == 0
    fixed_t = torch.as_tensor(np.asarray(fixed, bool), device=device)
    scale_gauge = (~torch.isin(group, group[fixed_t])).double()
    rot = torch.zeros(count, 3, dtype=torch.float64, device=device, requires_grad=True)
    trans = torch.zeros(count, 3, dtype=torch.float64, device=device, requires_grad=True)
    log_g = torch.zeros(int(group.max()) + 1, dtype=torch.float64, device=device, requires_grad=True)
    sources = matches["a"] * 100000 + (matches["uv_a"][:, 1] * 1000 + matches["uv_a"][:, 0]).long()
    _keys, point = torch.unique(sources, return_inverse=True)
    log_d = torch.zeros(int(point.max()) + 1, dtype=torch.float64, device=device, requires_grad=True)
    gauge = (~fixed_t).double()[:, None]
    uv_a, uv_b = matches["uv_a"].double(), matches["uv_b"].double()
    z = matches["z"].double()
    a, b = matches["a"], matches["b"]
    log_f = torch.zeros(1, dtype=torch.float64, device=device, requires_grad=config.refine_intrinsics)
    dc = torch.zeros(2, dtype=torch.float64, device=device, requires_grad=config.refine_intrinsics)
    params = [rot, trans, log_g, log_d] + ([log_f, dc] if config.refine_intrinsics else [])
    optimizer = torch.optim.Adam(params, lr=config.lr)
    history = []

    def intrinsics():
        out = intr.clone()
        out[:, :2] = intr[:, :2] * torch.exp(log_f)
        out[:, 2:] = intr[:, 2:] + dc * 100.0
        return out

    def poses():
        r = _rodrigues(rot * gauge) @ c2w0[:, :3, :3]
        t = c2w0[:, :3, 3] + trans * gauge
        out = c2w0.clone()
        out[:, :3, :3] = r
        out[:, :3, 3] = t
        return out

    def scales():
        return torch.exp(log_g[group] * scale_gauge)

    for step in range(config.steps):
        optimizer.zero_grad()
        c2w = poses()
        scale = scales()
        log_s = torch.log(scale)
        k = intrinsics()
        pred = _project(c2w[a], c2w[b], k[a], k[b], uv_a, z * scale[a] * torch.exp(log_d[point]))
        err = (pred - uv_b).norm(dim=-1)
        huber = torch.where(err < config.huber_px, 0.5 * err**2, config.huber_px * (err - 0.5 * config.huber_px))
        loss = huber.mean()
        loss = loss + ((log_d / config.point_sigma) ** 2).mean() * 0.5
        loss = loss + (((log_s / config.scale_sigma) ** 2).mean() + ((rot / config.rot_sigma) ** 2).mean()
                       + ((trans / config.trans_sigma) ** 2).mean()) * 0.5 / max(count, 1)
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == config.steps - 1:
            history.append({"step": step, "loss": float(loss), "median_px": float(err.median())})
    with torch.no_grad():
        c2w = poses()
        scale = scales()
        k = intrinsics()
    return {
        "c2w": c2w.cpu().numpy(),
        "intr": k.float().cpu().numpy(),
        "focal_scale": float(torch.exp(log_f)),
        "principal_offset": (dc * 100.0).tolist(),
        "depth_scale": scale.float().cpu().numpy(),
        "history": history,
        "seconds": time.perf_counter() - started,
    }


def refine_prepared(prepared, flow_fn, config: RefineConfig | None = None, per_chunk_scale: bool = True) -> dict:
    """Refines every valid anchor of a ``stream_memory.PreparedVideo`` and installs ``prepared.refined``.

    Uses all anchors of the video, so downstream causal evaluations see oracle poses.
    """

    from helios.identity_memory.stream_memory import _view_arrays

    config = config or RefineConfig()
    prepared.refined = None
    keys = [(c, s) for c in range(prepared.chunks) for s in range(prepared.valid.shape[1]) if prepared.valid[c, s]]
    views = [_view_arrays(prepared, c, s) for c, s in keys]
    started = time.perf_counter()
    matches = collect_matches(views, flow_fn, config)
    collect_s = time.perf_counter() - started
    c2w = np.stack([v[2] for v in views]).astype(np.float64)
    intr = np.stack([np.asarray(v[3], np.float64).reshape(4) for v in views])
    groups = np.array([c for c, _ in keys]) if per_chunk_scale else None
    before = reprojection_error(torch.as_tensor(c2w, device=matches["a"].device),
                                torch.as_tensor(intr, device=matches["a"].device), matches)
    result = refine_poses(c2w, intr, matches, config, scale_groups=groups)
    after = reprojection_error(torch.as_tensor(result["c2w"], device=matches["a"].device),
                               torch.as_tensor(result["intr"], device=matches["a"].device, dtype=torch.float64),
                               matches, torch.as_tensor(result["depth_scale"], device=matches["a"].device,
                                                        dtype=torch.float64))
    prepared.refined = {key: (result["c2w"][i], result["intr"][i], float(result["depth_scale"][i]))
                        for i, key in enumerate(keys)}
    return {
        "anchors": len(keys), "matches": int(matches["a"].numel()),
        "focal_scale": result["focal_scale"], "principal_offset": result["principal_offset"],
        "reproj_before": float(before.median()), "reproj_after": float(after.median()),
        "collect_s": collect_s, "solve_s": result["seconds"],
    }

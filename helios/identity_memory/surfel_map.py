"""Global surfel memory built from correspondences.

Identity: a surfel is the surface point under one pixel of the keyframe that
spawned it. Only correspondences attach later observations to it: flow from
the previous frame (short-range tracking) and from the few keyframes that last
saw the surfels predicted in view (long-range matching). Two surfels whose
correspondences land on the same pixel of a new frame are merged.

Position: every observation adds its pixel ray to the surfel's 3x3 normal
equations. Rays constrain the point across the view direction; the frame's
depth only enters as a weak prior along the ray. With parallax the solution is
a triangulation, so the per-frame depth error along the ray no longer decides
where the surfel sits.

Appearance: stored once per keyframe. A frame becomes a keyframe when it shows
enough surface that no correspondence and no fused depth explains, or when its
pose is far from every keyframe. Non-keyframes only refine geometry.

Read: surfels in the query frustum (found through a voxel index) are splatted
as oriented disks into one fused depth map. Color is pulled from a few
keyframes by backward warping through that depth; a keyframe may color a pixel
only where its own fused depth agrees, which is the occlusion test.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch
import torch.nn.functional as F

_ID_BITS = 24
_DEPTH_SCALE = 1.0e5
_KEY_EMPTY = torch.iinfo(torch.int64).max
_VOXEL_BIAS = 1 << 20


@dataclass
class SurfelConfig:
    stride: int = 8
    sigma_px: float = 1.5
    sigma_depth: float = 0.15
    cov_min: float = 0.5
    proj_gate_px: float = 64.0
    host_ray_px: float = 5.0
    point_ray_px: float = 12.0
    merge_px: float = 2.0
    merge_depth: float = 0.25
    merge_host_check: bool = True
    merge_ray_px: float = 4.0
    cover_depth: float = 0.10
    match_keyframes: int = 3
    kf_trans: float = 0.25
    kf_rot_deg: float = 20.0
    kf_new_frac: float = 0.05
    # Keyframe rule (identity mode). ``geometry``: new spawn cells >= ``kf_new_frac`` or ``_pose_far``.
    # ``appearance``: before writing, the memory is read at this camera; a spawn cell it cannot color is a
    # hole (read covers < half of it) or, if ``kf_app_count="mismatch"``, a cell whose 16 px window does not
    # match the frame (gray zero-mean NCC < ``kf_app_ncc``; flat windows by gain-corrected mean within
    # ``kf_app_flat_err``). ``holes`` keeps the stored appearance when content changes. The frame is a
    # keyframe once such cells reach ``kf_new_frac``, or by ``_pose_far`` if ``kf_pose``. ``kf_align``
    # absorbs drift between read and frame: ``shift`` takes the best of integer shifts within
    # ``kf_shift_px``; ``flow`` warps the read onto the frame by ``flow_fn`` first.
    kf_rule: str = "geometry"
    kf_pose: bool = True
    kf_app_count: str = "mismatch"
    kf_app_ncc: float = 0.5
    kf_app_flat_std: float = 4.0
    kf_app_flat_err: float = 20.0
    kf_align: str = "shift"
    kf_shift_px: int = 4
    read_candidates: int = 10
    read_max_keyframes: int = 5
    # ``pose``: candidate keyframes are the ``read_candidates`` nearest in camera pose. ``vote``: adds up to
    # ``read_vote_candidates`` keyframes with the most visible-surfel votes (``last_kf`` / ``host_kf``) and
    # relaxes the loose occlusion threshold to ``assign_depth`` on pixels owned by that keyframe.
    read_source: str = "pose"
    read_vote_candidates: int = 8
    # ``order``: first-come-first-served over ``picks`` then ``fill_order``. ``owner_err``: a surfel's own
    # keyframe (``last_kf`` / ``host_kf``) wins first, then the candidate with smallest depth error + pose score.
    read_priority: str = "order"
    # ``score``: greedy gain is ``hit / (1 + score)``; ``area``: ``hit / (1 + 0.15 * score)`` so a keyframe
    # that covers the whole view in one piece beats a slightly closer keyframe that only sees half the view.
    read_gain_mode: str = "score"
    # If True, keyframe-warp reads pass ``finer_bias`` to ``_render_ids`` (so refined surfels win the z-buffer
    # over coarse surfels) and clamp disk-plane depth extrapolation to ``disk_clamp``.
    read_finer: bool = False
    disk_clamp: float = 0.20
    # ``frame``: reads warp from whole keyframe images. ``patch``: every write stores only the pixels of
    # the surface it spawned (new cells, dilated by ``store_margin`` cells) and reads warp from those
    # patches; keyframe images then only serve matching.
    appearance: str = "frame"
    store_margin: int = 1
    read_min_gain: float = 0.01
    # Keyframe warp: among equally close keyframes (a pose visited again), read the ``earliest`` or ``latest``.
    read_tiebreak: str = "earliest"
    carve_rel: float = 0.20
    edge_ratio: float = 1.3
    occlusion_rel: float = 0.06
    occlusion_loose: float = 0.15
    max_radius_px: int = 16
    # P5 read-time gap closing & zoom-in radius scaling.
    read_radius_scale: float = 1.0
    read_max_radius_px: int = 0
    depth_close_px: int = 0
    depth_close_rel: float = 0.15
    # Read-only disocclusion policy. ``legacy`` keeps P5. ``front_bridge`` fills small target-view
    # gaps. ``topology`` connects surfels that were neighbors on one birth frame and stretched apart;
    # ``surface`` rasterizes depth-continuous birth-frame cells into full target-view regions.
    # ``surface_s0`` freezes seamless surfel neighbours in the target chunk's first pose;
    # ``surface_s0_recent`` additionally requires continuity in the most recent real write.
    # New pixels are reported at confidence 0.5 and do not change the stored map.
    read_disocclusion: str = "legacy"
    read_disocclusion_px: int = 11
    read_disocclusion_front_rel: float = 0.08
    read_disocclusion_far_rel: float = 0.15
    read_topology_max_px: float = 48.0
    read_topology_stretch: float = 6.0
    read_topology_normal: float = 0.70
    read_topology_depth_rel: float = 0.08
    # Diagnostic s0 screen-space micro-mesh.  A two-pixel grid preserves thin structures while
    # local depth continuity, rather than a shared plane, decides whether a cell is connected.
    read_anchor_mesh_step: int = 2
    read_anchor_mesh_normal: float = 0.35
    # P2: apply ``close_depth_gaps`` to fused map depth in ``_uncovered()`` so inter-disc gaps closed at
    # read time do not count as uncovered new cells when deciding spawns and keyframes.
    write_close_gaps: bool = False
    # P5 fine-structure edge spawning: ``drop`` skips cells with 90/10 depth ratio > ``edge_ratio``;
    # ``fg`` spawns a finer surfel centered on the foreground cluster of that cell.
    edge_spawn: str = "drop"
    # P4/P5 normal update on reliable correspondence observations.
    normal_update: bool = False
    voxel: float = 0.25
    # "correspondence": tracking + matching; "projective": render-and-compare only;
    # "voxel": world-voxel address decides identity, position is the point mean.
    association: str = "correspondence"
    align_depth: bool = False
    fusion_voxel: float = 0.03
    # "keyframe": spawn wherever the fused depth disagrees, appearance is warped from keyframe images.
    # "identity": a cell the map already explains within ``assign_depth`` (or occludes) is an
    # observation of that surface, never a new surfel; appearance is at most ``views`` patches per surfel.
    write_mode: str = "keyframe"
    assign_depth: float = 0.25
    views: int = 4
    view_deg: float = 8.0
    view_closer: float = 0.7
    patch_px: int = 12
    # Read the stored view whose camera is nearest the query ("camera") or whose ray is ("direction").
    view_select: str = "direction"
    # ``frame`` samples the selected view's full source image instead of its stored patch
    # (diagnostic upper bound on patch resolution; memory is no longer fixed size).
    patch_source: str = "patch"
    # ``pixel``: patch samples sit on the source frame's pixel grid with an integer step, so storing
    # copies pixels and a read from the source pose is exact; ``surfel``: the patch spans the disk.
    patch_align: str = "surfel"
    # Which surfels store this frame's patch: ``associated`` (correspondence or claim) or also every
    # ``visible`` surfel that wins the frame's z-buffer at its center and agrees with its depth.
    view_capture: str = "associated"
    # A stored view is replaced only by a view within ``view_deg`` whose distance to the surfel is within
    # this factor of the stored one (0 disables the distance test: direction alone decides).
    view_dist_ratio: float = 0.0
    # ``latest`` overwrites the closest stored direction with every observation, so stored
    # appearance follows the camera's current exposure; ``novel`` keeps the first view.
    view_update: str = "novel"
    # ``warp`` reads an identity map through the keyframe backward warp of ``keyframe`` mode.
    identity_read: str = "patch"
    # Keyframe-warp reads: ``map`` colors pixels with surfel geometry but no keyframe sample from the
    # surfels' own color (surfels written by non-keyframes have no keyframe image to warp from).
    read_fill: str = "none"
    # Patch reads: ``plane`` intersects each pixel ray with its surfel; ``median`` uses the
    # median-filtered z-buffer depth like the keyframe read.
    read_depth: str = "plane"
    # identity: a cell whose explaining surfel projects wider than ``refine_ratio`` birth footprints
    # spawns a finer surfel; reads prefer finer surfels by ``finer_bias`` relative depth per pixel of radius.
    refine_ratio: float = 1.6
    finer_bias: float = 0.005
    # A surfel dies once it is seen through at least twice and more than ``carve_support`` x its support.
    carve_support: float = 1.0
    # Ablation switches. ``correspond``: tracking + keyframe matching candidates. ``identity_assign``:
    # visible surfels without a correspondence are observed when their projected depth agrees
    # within ``assign_depth``. ``identity_spawn``: identity spawn rule (explained or occluded cells
    # never spawn); off falls back to the keyframe rule (``cover_depth`` agreement).
    correspond: bool = True
    # Read by the evaluation scripts, not by the map: ``cotracker`` attaches a ``video_tracker.VideoTracker``
    # as ``track_fn`` (needs write keys = video frame indices); ``flow`` tracks with ``flow_fn``.
    tracker: str = "flow"
    identity_assign: bool = True
    identity_spawn: bool = True
    # ``flow``: a correspondence adds the ray through its flow landing. ``project``: correspondences
    # only decide identity; the position update uses the ray through the surfel's own projection,
    # so a wrong camera cannot pull it sideways (landing still drives tracking, patches, coverage).
    correspond_update: str = "flow"
    # ``geometric``: a correspondence must also pass ray tests in the current camera (``host_ray_px``,
    # ``point_ray_px``). ``loose``: only flow confidence, ``corr_fb_px`` and ``proj_gate_px`` decide,
    # so a camera error cannot reject a correct correspondence. ``split``: the loose gate decides
    # identity; only correspondences that also pass the ray tests update the position.
    corr_gate: str = "geometric"
    # > 0: a flow correspondence must map back within this many pixels under the reverse flow.
    corr_fb_px: float = 0.0
    # Surfels a correspondence confirmed in this frame are never carved by it.
    carve_exempt: bool = False
    # ``identity_assign`` claims: ``observe`` adds the ray through the surfel's projection and the frame's
    # depth to its position; ``link`` only records identity (tracking, patches, coverage), since that ray
    # passes through the surfel itself and only the depth prior is new. ``assign_edge_px`` > 0: no claim
    # within that many pixels of a depth discontinuity.
    assign_update: str = "observe"
    assign_edge_px: int = 0
    # ``ncc``: a claim must also match in appearance: the stored view patch nearest the current ray
    # against this frame's patch at the projection, zero-mean NCC on gray >= ``assign_ncc``. Patches
    # flatter than ``assign_flat_std`` (gray std, 0-255) cannot tell; ``assign_flat`` decides them
    # (``observe`` as a match, ``link``, or ``reject``). A rejected claim still blocks spawning there.
    assign_check: str = "none"
    assign_ncc: float = 0.5
    assign_flat_std: float = 4.0
    assign_flat: str = "observe"
    # ``either``: a claim is flat when either patch is; ``both``: only when both are. A flat stored view
    # against a textured frame patch (or the reverse) is then a mismatch: the surface changed.
    assign_flat_rule: str = "either"
    # Where later tracking / matching starts. ``write``: every landing, claims included, becomes the surfel's
    # last pixel (``last_uv``) and, on a keyframe, its keyframe pixel (``last_kf_uv``). ``corr``: only
    # correspondence landings do; a claim leaves both alone, so the next write matches from the last
    # correspondence-confirmed pixel instead of tracking from a projection that carries the pose error.
    claim_seed: str = "write"
    # If True, surfels whose short-range tracking fails ``_gate`` fall back to keyframe matching in the same write.
    match_fallback: bool = False
    # If True, surfels spawned on a non-keyframe bind ``last_kf`` / ``last_kf_uv`` to the latest keyframe via
    # cycle-consistent 2D UFM flow (no 3D projection or depth window), so they can participate in keyframe matching.
    spawn_bind_kf: bool = False
    # > 0: the NCC check searches offsets within +-``assign_search_px`` (every ``assign_search_step`` px)
    # around the projection whose frame depth is still within ``assign_depth``; a match lands the claim at
    # the best offset (a 2D match), so a few pixels of drift no longer fail the check.
    assign_search_px: int = 0
    assign_search_step: int = 2
    # What a claim rejected by ``assign_check`` does to the cells its surfel renders over: ``block``
    # (still explained by depth, no spawn) or ``spawn`` (unexplained: appearance, not the depth window,
    # decides whether the surface is already in memory). The rejected surfel itself is kept.
    assign_reject: str = "block"
    # > 0: depth whose surface normal is within acos(edge_cos) of grazing (the ramps DA3 puts across
    # occlusion boundaries) neither spawns surfels nor supports claims.
    edge_cos: float = 0.0
    # Surfel ``color``: ``spawn`` keeps the spawning cell's mean; ``mean`` averages every observation's
    # cell mean (weight 1 / observations, at most ``color_window``).
    color_update: str = "spawn"
    color_window: int = 20


def to_camera(points: torch.Tensor, c2w: torch.Tensor) -> torch.Tensor:
    """World points ``[N,3]`` into the OpenCV camera of ``c2w``."""

    return (points - c2w[:3, 3]) @ c2w[:3, :3]


def pixel_rays(height: int, width: int, intr, device) -> torch.Tensor:
    """Camera rays with z=1 for every pixel center, ``[H,W,3]``."""

    fx, fy, cx, cy = (float(value) for value in np.asarray(intr).reshape(-1)[:4])
    ys, xs = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return torch.stack(((xs - cx) / fx, (ys - cy) / fy, torch.ones_like(xs)), -1)


def depth_normals(depth: torch.Tensor, intr, step: int) -> torch.Tensor:
    """Camera-frame normals facing the camera. Grazing or invalid pixels face the camera."""

    normal, cosine, ok = depth_geometry(depth, intr, step)
    view = -pixel_rays(*depth.shape, intr, depth.device)
    view = view / view.norm(dim=-1, keepdim=True)
    return torch.where((ok & (cosine > 0.2))[..., None], normal, view)


def depth_geometry(depth: torch.Tensor, intr, step: int):
    """Camera-frame normals facing the camera, |cos| between normal and view ray, and where both are defined."""

    height, width = depth.shape
    points = pixel_rays(height, width, intr, depth.device) * depth[..., None]
    valid = depth > 1e-4

    def shift(tensor, dy, dx):
        return torch.roll(tensor, shifts=(-dy, -dx), dims=(0, 1))

    gx = shift(points, 0, step) - shift(points, 0, -step)
    gy = shift(points, step, 0) - shift(points, -step, 0)
    ok = valid & shift(valid, 0, step) & shift(valid, 0, -step) & shift(valid, step, 0) & shift(valid, -step, 0)
    ok[:, :step] = False
    ok[:, width - step :] = False
    ok[:step, :] = False
    ok[height - step :, :] = False
    normal = torch.cross(gy, gx, dim=-1)
    normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    view = -points / points.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cosine = (normal * view).sum(-1)
    normal = torch.where(cosine[..., None] < 0, -normal, normal)
    return normal, cosine.abs(), ok


def splat(
    points: torch.Tensor,
    normals: torch.Tensor,
    radii: torch.Tensor,
    c2w: torch.Tensor,
    intr,
    height: int,
    width: int,
    max_radius_px: int = 16,
    radius_scale: float = 1.0,
    finer_bias: float = 0.0,
    disk_clamp: float = 0.20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Z-buffer camera-facing oriented disks.

    Returns ``depth [H,W]`` (0 where empty) and ``index [H,W]`` into ``points``
    (-1 where empty). Depth inside a disk follows the disk plane. ``finer_bias``
    pushes each disk back by that relative depth per pixel of radius when
    resolving the z-buffer, so finer disks win near-ties; the returned depth then
    carries the same bias.
    """

    device = points.device
    depth = torch.zeros(height, width, device=device)
    index = torch.full((height, width), -1, dtype=torch.long, device=device)
    if points.shape[0] == 0:
        return depth, index
    if points.shape[0] >= (1 << _ID_BITS):
        raise ValueError("too many surfels for the packed z-buffer key")
    fx, fy, cx, cy = (float(value) for value in np.asarray(intr).reshape(-1)[:4])
    cam = to_camera(points, c2w)
    ncam = normals @ c2w[:3, :3]
    z = cam[:, 2]
    zs = z.clamp_min(1e-3)
    u = fx * cam[:, 0] / zs + cx
    v = fy * cam[:, 1] / zs + cy
    rpx = (radii * radius_scale * fx / zs).clamp(0.75, float(max_radius_px))
    keep = (z > 1e-3) & (u > -rpx) & (u < width - 1 + rpx) & (v > -rpx) & (v < height - 1 + rpx)
    keep &= (ncam * cam).sum(-1) < 0
    ids = keep.nonzero().squeeze(1)
    if ids.numel() == 0:
        return depth, index
    key = torch.full((height * width,), _KEY_EMPTY, dtype=torch.int64, device=device)
    bucket = torch.ceil(rpx[ids]).long()
    for reach in torch.unique(bucket).tolist():
        sel = ids[bucket == reach]
        offsets = torch.arange(-reach, reach + 1, device=device)
        dy, dx = torch.meshgrid(offsets, offsets, indexing="ij")
        dx = dx.reshape(1, -1)
        dy = dy.reshape(1, -1)
        su, sv, sr = u[sel, None], v[sel, None], rpx[sel, None]
        px = torch.round(su).long() + dx
        py = torch.round(sv).long() + dy
        du = px.float() - su
        dv = py.float() - sv
        mask = (du * du + dv * dv <= sr * sr) & (px >= 0) & (px < width) & (py >= 0) & (py < height)
        scam, sn = cam[sel], ncam[sel]
        plane = (sn * scam).sum(-1, keepdim=True)
        zc = scam[:, 2:3]
        rx = (px.float() - cx) / fx
        ry = (py.float() - cy) / fy
        denom = sn[:, 0:1] * rx + sn[:, 1:2] * ry + sn[:, 2:3]
        zp = torch.where(denom.abs() > 1e-4, plane / denom, zc.expand_as(rx))
        zp = torch.minimum(torch.maximum(zp, (1.0 - disk_clamp) * zc), (1.0 + disk_clamp) * zc)
        z_key = zp * (1.0 + finer_bias * sr) if finer_bias else zp
        packed = ((z_key * _DEPTH_SCALE).long().clamp(0, (1 << 38) - 1) << _ID_BITS) | sel[:, None]
        key.scatter_reduce_(0, (py * width + px)[mask], packed[mask], reduce="amin")
    hit = key != _KEY_EMPTY
    win = key[hit] & ((1 << _ID_BITS) - 1)
    index.view(-1)[hit] = win
    z_win = (key[hit] >> _ID_BITS).float() / _DEPTH_SCALE
    if finer_bias and bool(hit.any()):
        z_win = z_win / (1.0 + finer_bias * rpx[win])
    depth.view(-1)[hit] = z_win
    return depth, index


def median_depth(depth: torch.Tensor, size: int = 5, min_valid: int = 6, preserve_fg: bool = False) -> torch.Tensor:
    """Median over valid neighbors; with ``preserve_fg=True`` only smooths ``depth > 0`` pixels within 10% of median."""

    height, width = depth.shape
    patches = F.unfold(depth[None, None], size, padding=size // 2)[0]
    valid = patches > 0
    patches = torch.where(valid, patches, torch.full_like(patches, float("nan")))
    med = torch.nanmedian(patches, dim=0).values.view(height, width)
    enough = valid.sum(0).view(height, width) >= min_valid
    if preserve_fg:
        use_med = enough & torch.isfinite(med) & ((depth <= 0) | ((depth - med).abs() <= 0.10 * depth))
        return torch.where(use_med, med, depth)
    return torch.where(enough & torch.isfinite(med), med, depth)


def close_depth_gaps(depth: torch.Tensor, size: int = 9, rel_tol: float = 0.15, min_valid: int = 6) -> torch.Tensor:
    """Fill inter-surfel disc gaps (``depth == 0``) on continuous surfaces without bridging occlusion edges.

    A hole pixel is filled with the local median depth when at least ``min_valid`` pixels in its ``size x size``
    window have valid depth and their 85th/15th percentile ratio is within ``1 + rel_tol`` (same surface).
    """

    if size <= 0:
        return depth
    height, width = depth.shape
    hole = depth <= 0
    if not bool(hole.any()):
        return depth
    patches = F.unfold(depth[None, None], size, padding=size // 2)[0]
    valid = patches > 0
    enough = (valid.sum(0).view(height, width) >= min_valid) & hole
    if not bool(enough.any()):
        return depth
    cols = enough.view(-1).nonzero().squeeze(1)
    sub = patches[:, cols]
    sub_v = valid[:, cols]
    nan_sub = torch.where(sub_v, sub, torch.full_like(sub, float("nan")))
    q15 = torch.nanquantile(nan_sub, 0.15, dim=0)
    q85 = torch.nanquantile(nan_sub, 0.85, dim=0)
    med = torch.nanmedian(nan_sub, dim=0).values
    same_surf = torch.isfinite(med) & (q15 > 1e-4) & (q85 <= (1.0 + rel_tol) * q15)
    out = depth.clone().view(-1)
    out[cols[same_surf]] = med[same_surf]
    return out.view(height, width)


def _masked_quantile(values: torch.Tensor, valid: torch.Tensor, quantile: float) -> torch.Tensor:
    """Quantile of ``values`` along dim 0, ignoring entries where ``valid`` is false."""

    order = torch.where(valid, values, torch.full_like(values, float("inf"))).sort(dim=0).values
    counts = valid.sum(dim=0)
    index = ((counts - 1).clamp_min(0).float() * float(quantile)).round().long()
    index = torch.minimum(index, (counts - 1).clamp_min(0))
    picked = order.gather(0, index.unsqueeze(0)).squeeze(0)
    return torch.where(counts > 0, picked, torch.full_like(picked, float("nan")))


def bridge_front_gaps(
    depth: torch.Tensor,
    index: torch.Tensor,
    size: int = 11,
    front_rel: float = 0.08,
    far_rel: float = 0.15,
    min_near: int = 6,
    min_side: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extend a locally consistent front surface across a narrow hole or far-layer puncture.

    A pixel is bridged only when its window has a tight near-depth cluster and that cluster
    appears on two opposite sides. The pixel itself must be empty or clearly behind that front.
    Inherited surfel ids keep the later keyframe warp on the front surface.
    """

    if size <= 0:
        return depth, index, torch.zeros_like(depth, dtype=torch.bool)
    if size % 2 == 0:
        raise ValueError(f"front-bridge window must be odd, got {size}")
    height, width = depth.shape
    pad = size // 2
    depth_w = F.unfold(depth[None, None], size, padding=pad)[0]
    index_w = F.unfold(index[None, None].float(), size, padding=pad)[0]
    valid = depth_w > 0
    front = _masked_quantile(depth_w, valid, 0.20)
    near = valid & torch.isfinite(front) & (depth_w <= front * (1.0 + front_rel))
    near_count = near.sum(dim=0)
    near_low = _masked_quantile(depth_w, near, 0.15)
    near_high = _masked_quantile(depth_w, near, 0.85)
    near_med = _masked_quantile(depth_w, near, 0.50)
    consistent = torch.isfinite(near_med) & (near_low > 1e-4) & (near_high <= (1.0 + front_rel) * near_low)
    offsets = torch.arange(size * size, device=depth.device)
    kx = offsets % size
    ky = offsets // size
    left = near[kx < pad].sum(dim=0) >= min_side
    right = near[kx > pad].sum(dim=0) >= min_side
    top = near[ky < pad].sum(dim=0) >= min_side
    bottom = near[ky > pad].sum(dim=0) >= min_side
    current = depth.reshape(-1)
    behind = (current <= 0) | (torch.isfinite(front) & (current > front * (1.0 + far_rel)))
    candidate = behind & (near_count >= min_near) & consistent & ((left & right) | (top & bottom))
    distance = (ky.float() - pad).square() + (kx.float() - pad).square()
    score = torch.where(near, -distance[:, None], torch.full_like(depth_w, float("-inf")))
    nearest = score.argmax(dim=0)
    chosen = index_w.gather(0, nearest.unsqueeze(0)).squeeze(0).round().long()
    chosen_ok = near.gather(0, nearest.unsqueeze(0)).squeeze(0) & (chosen >= 0)
    take = candidate & chosen_ok
    out_depth = current.clone()
    out_index = index.reshape(-1).clone()
    out_depth[take] = near_med[take]
    out_index[take] = chosen[take]
    return out_depth.view(height, width), out_index.view(height, width), take.view(height, width)


def sample_flow(flow: torch.Tensor, cov: torch.Tensor, uv: torch.Tensor):
    """Landing ``uv + flow(uv)`` and covisibility at source pixels ``uv [N,2]``."""

    height, width = flow.shape[-2:]
    grid = torch.stack((2.0 * uv[:, 0] / (width - 1) - 1.0, 2.0 * uv[:, 1] / (height - 1) - 1.0), -1)
    grid = grid.view(1, 1, -1, 2).float()
    moved = F.grid_sample(flow[None].float(), grid, mode="bilinear", align_corners=True)[0, :, 0].T
    score = F.grid_sample(cov[None, None].float(), grid, mode="bilinear", align_corners=True)[0, 0, 0]
    return uv + moved, score


def _pose_far(center, forward, centers, forwards, trans: float, rot_deg: float) -> bool:
    if len(centers) == 0:
        return True
    dist = np.linalg.norm(np.asarray(centers) - center[None], axis=1)
    cosine = np.clip(np.asarray(forwards) @ forward, -1.0, 1.0)
    angle = np.degrees(np.arccos(cosine))
    return bool(np.all((dist > trans) | (angle > rot_deg)))


class SurfelMap:
    """One global memory for a whole sequence. ``write`` frames in time order."""

    _FIELDS: ClassVar[dict] = {
        "pos": (3, torch.float32),
        "A": ((3, 3), torch.float64),
        "b": (3, torch.float64),
        "nobs": (None, torch.int32),
        "normal": (3, torch.float32),
        "radius": (None, torch.float32),
        "color": (3, torch.uint8),
        "host_o": (3, torch.float64),
        "host_d": (3, torch.float64),
        "host_kf": (None, torch.long),
        "last_frame": (None, torch.long),
        "last_uv": (2, torch.float32),
        "last_kf": (None, torch.long),
        "last_kf_uv": (2, torch.float32),
        "last_claim": (None, torch.bool),
        "kf_claim": (None, torch.bool),
        "alive": (None, torch.bool),
        "birth": (None, torch.long),
        "support": (None, torch.int32),
        "corr_hits": (None, torch.int32),
        "violate": (None, torch.int32),
    }

    def __init__(
        self, flow_fn, height: int, width: int, config: SurfelConfig | None = None, device="cuda", track_fn=None,
    ):
        """``track_fn(key_a, key_b, uv) -> (uv, score) | None`` replaces the flow for short-range tracking.

        Keys are the ``key`` arguments of ``write``; returning ``None`` falls back to ``flow_fn``.
        """

        self.cfg = config or SurfelConfig()
        self.flow_fn = flow_fn
        self.track_fn = track_fn
        self.height = int(height)
        self.width = int(width)
        self.device = torch.device(device)
        if self.height % self.cfg.stride or self.width % self.cfg.stride:
            raise ValueError("image size must be divisible by the spawn stride")
        if self.cfg.write_mode not in ("keyframe", "identity"):
            raise ValueError(f"unknown write_mode {self.cfg.write_mode!r}")
        self._fields = dict(self._FIELDS)
        if self.cfg.write_mode == "identity":
            k, p = self.cfg.views, self.cfg.patch_px
            self._fields.update({
                "view_dir": ((k, 3), torch.float32),
                "view_px": (k, torch.float32),
                "view_ok": (k, torch.bool),
                "view_frame": (k, torch.long),
                "view_uv": ((k, 2), torch.float32),
                "view_step": (k, torch.float32),
                "view_patch": ((k, p, p, 3), torch.uint8),
            })
        for name, (shape, dtype) in self._fields.items():
            dims = (0,) if shape is None else (0, *((shape,) if isinstance(shape, int) else shape))
            setattr(self, name, torch.zeros(dims, dtype=dtype, device=self.device))
        self.frames: list[dict] = []
        self.keyframes: list[int] = []
        self.patches: list[int] = []
        self.totals: dict[str, int] = {}
        # A list makes every write append a record of its claim candidates (``_probe_claims``); with
        # ``debug_patches`` the records also hold the stored and current RGB patches.
        self.debug: list | None = None
        self.debug_patches = False
        # Evaluation hook ``truth_fn(birth, birth_uv, index, uv) -> dict`` of counts: scores the landings ``uv``
        # in write ``index`` of surfels born at pixel ``birth_uv`` of write ``birth`` against true correspondences.
        self.truth_fn = None
        self.version = 0
        self.merges = 0
        self._index_version = -1
        self._kf_depth: dict[int, torch.Tensor] = {}
        self._kf_depth_version = -1
        self._voxel_owner: dict[int, int] = {}
        self._read_anchor: dict | None = None
        self._read_mesh_anchor: dict | None = None
        self.read_anchor_stats: dict = {}
        if self.cfg.association not in ("correspondence", "projective", "voxel"):
            raise ValueError(f"unknown association {self.cfg.association!r}")
        if self.cfg.claim_seed not in ("write", "corr"):
            raise ValueError(f"unknown claim_seed {self.cfg.claim_seed!r}")
        if self.cfg.correspond_update not in ("flow", "project"):
            raise ValueError(f"unknown correspond_update {self.cfg.correspond_update!r}")
        half = (self.cfg.stride - 1) * 0.5
        gy, gx = torch.meshgrid(
            torch.arange(self.height // self.cfg.stride, device=self.device, dtype=torch.float32) * self.cfg.stride + half,
            torch.arange(self.width // self.cfg.stride, device=self.device, dtype=torch.float32) * self.cfg.stride + half,
            indexing="ij",
        )
        self.grid_uv = torch.stack((gx.reshape(-1), gy.reshape(-1)), -1)

    def fork(self) -> "SurfelMap":  # noqa: UP037 - the class name is not bound until this body finishes
        """A writable copy. Writes on the copy do not change this map, or the reverse.

        Field tensors are cloned because ``write`` updates them in place. Frame
        dicts are copied so dropping a non-keyframe's ``rgb`` on the copy does
        not erase it on this map; the tensors inside those dicts are shared.
        ``flow_fn`` is the matcher and is shared on purpose.
        """

        clone = object.__new__(SurfelMap)
        clone.cfg = self.cfg
        clone.flow_fn = self.flow_fn
        clone.track_fn = self.track_fn
        clone.height = self.height
        clone.width = self.width
        clone.device = self.device
        clone.grid_uv = self.grid_uv
        clone._fields = self._fields
        for name in self._fields:
            setattr(clone, name, getattr(self, name).clone())
        clone.frames = [dict(frame) for frame in self.frames]
        clone.keyframes = list(self.keyframes)
        clone.patches = list(self.patches)
        clone.totals = dict(self.totals)
        clone.debug, clone.debug_patches, clone.truth_fn = None, False, None
        clone.version = self.version
        clone.merges = self.merges
        clone._index_version = self._index_version
        clone._kf_depth = dict(self._kf_depth)
        clone._kf_depth_version = self._kf_depth_version
        clone._voxel_owner = dict(self._voxel_owner)
        for name in ("_index_ids", "_index_start", "_index_count", "_index_center"):
            if hasattr(self, name):
                setattr(clone, name, getattr(self, name))
        return clone

    @property
    def size(self) -> int:
        return int(self.alive.sum())

    def _append(self, **values) -> None:
        count = next(iter(values.values())).shape[0]
        for name in self._fields:
            tensor = values[name].to(device=self.device, dtype=getattr(self, name).dtype)
            if tensor.shape[0] != count:
                raise ValueError(f"field {name} has {tensor.shape[0]} rows, expected {count}")
            setattr(self, name, torch.cat((getattr(self, name), tensor), 0))

    def _rays(self, uv: torch.Tensor, frame: dict):
        """World rays through pixels ``uv`` of ``frame``. Returns origin, unit dir, ray length per unit z."""

        fx, fy, cx, cy = (float(value) for value in frame["intr"])
        rc = torch.stack(
            ((uv[:, 0].double() - cx) / fx, (uv[:, 1].double() - cy) / fy, torch.ones_like(uv[:, 0], dtype=torch.float64)),
            -1,
        )
        norm = rc.norm(dim=-1)
        rot = frame["c2w"][:3, :3].double()
        direction = (rc / norm[:, None]) @ rot.T
        origin = frame["c2w"][:3, 3].double().expand_as(direction)
        return origin, direction, norm

    def _ray_terms(self, origin, direction, t_prior, t_weight, fx: float):
        sigma_a = self.cfg.sigma_px / fx
        t_w = t_weight.clamp_min(1e-2)
        w_ray = 1.0 / (sigma_a * t_w) ** 2
        w_depth = torch.where(t_prior > 0, 1.0 / (self.cfg.sigma_depth * t_w) ** 2, torch.zeros_like(t_w))
        outer = direction[:, :, None] * direction[:, None, :]
        perp = torch.eye(3, dtype=torch.float64, device=self.device) - outer
        a = w_ray[:, None, None] * perp + w_depth[:, None, None] * outer
        b = w_ray[:, None] * (perp @ origin[:, :, None])[..., 0]
        b = b + w_depth[:, None] * direction * ((direction * origin).sum(-1) + t_prior.clamp_min(0.0))[:, None]
        return a, b

    def _solve(self, ids: torch.Tensor) -> None:
        if ids.numel():
            self.pos[ids] = torch.linalg.solve(self.A[ids], self.b[ids][..., None])[..., 0].float()

    def _sample_depth(self, depth: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
        px = uv[:, 0].round().long().clamp(0, self.width - 1)
        py = uv[:, 1].round().long().clamp(0, self.height - 1)
        return depth[py, px]

    def _render_ids(self, c2w: torch.Tensor, intr, ids: torch.Tensor | None = None, finer_bias: float = 0.0,
                    disk_clamp: float = 0.20, radius_scale: float = 1.0, max_radius_px: int = 0):
        if ids is None:
            ids = self.alive.nonzero().squeeze(1)
        if ids.numel() == 0:
            depth = torch.zeros(self.height, self.width, device=self.device)
            return depth, torch.full((self.height, self.width), -1, dtype=torch.long, device=self.device)
        max_r = max_radius_px if max_radius_px > 0 else self.cfg.max_radius_px
        radii = self.radius[ids]
        if radius_scale != 1.0 or max_radius_px > self.cfg.max_radius_px:
            # Pure 2D identity gate: only surfels confirmed across frames by 2D UFM matching (corr_hits >= 1)
            # may expand their projected radius during zoom-in; unconfirmed surfels stay capped at max_radius_px.
            confirmed_2d = self.corr_hits[ids] >= 1
            if radius_scale != 1.0:
                radii = torch.where(confirmed_2d, radii * radius_scale, radii)
            if max_radius_px > self.cfg.max_radius_px:
                cam_z = to_camera(self.pos[ids], c2w)[:, 2].clamp_min(1e-3)
                fx = float(np.asarray(intr).reshape(-1)[0])
                cap_r = float(self.cfg.max_radius_px) * cam_z / fx
                radii = torch.where(confirmed_2d, radii, torch.minimum(radii, cap_r))
        depth, local = splat(
            self.pos[ids], self.normal[ids], radii, c2w, intr,
            self.height, self.width, max_r, radius_scale=1.0, finer_bias=finer_bias, disk_clamp=disk_clamp,
        )
        index = torch.where(local >= 0, ids[local.clamp_min(0)], local)
        return depth, index

    @torch.no_grad()
    def write(self, rgb: np.ndarray, depth: np.ndarray, c2w: np.ndarray, intr, key=None) -> dict:
        """Add one frame. ``rgb`` HxWx3 uint8, ``depth`` HxW z-depth, ``c2w`` OpenCV 4x4."""

        start = time.perf_counter()
        cfg = self.cfg
        index = len(self.frames)
        c2w_np = np.asarray(c2w, np.float64)
        frame = {
            "rgb": torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).contiguous().to(self.device),
            "depth": torch.from_numpy(np.asarray(depth, np.float32)).to(self.device),
            "c2w": torch.from_numpy(c2w_np.astype(np.float32)).to(self.device),
            "intr": np.asarray(intr, np.float64).reshape(-1)[:4],
            "center": c2w_np[:3, 3].copy(),
            "forward": c2w_np[:3, 2] / np.linalg.norm(c2w_np[:3, 2]),
            "kf": -1,
            "key": key,
        }
        self.frames.append(frame)
        stats = {
            "frame": index, "flows": 0, "tracked": 0, "matched": 0, "accepted": 0,
            "merged": 0, "carved": 0, "spawned": 0,
        }
        accepted = torch.zeros(0, dtype=torch.long, device=self.device)
        landing = torch.zeros(0, 2, device=self.device)
        rejected = accepted
        is_corr = torch.zeros(0, dtype=torch.bool, device=self.device)
        probe = None
        app_bad = None
        if cfg.write_mode == "identity" and cfg.kf_rule == "appearance" and self.keyframes:
            app_bad = self._uncolorable(frame, stats)
        alive_ids = self.alive.nonzero().squeeze(1)
        stats["depth_scale"] = 1.0
        if cfg.align_depth and alive_ids.numel():
            fused, _index = self._render_ids(frame["c2w"], frame["intr"], alive_ids)
            raw = frame["depth"]
            both = (fused > 0) & (raw > 1e-4)
            if int(both.sum()) >= 256:
                stats["depth_scale"] = float(torch.median(fused[both] / raw[both]))
                frame["depth"] = raw * stats["depth_scale"]
        if cfg.association == "voxel":
            return self._write_voxel(frame, index, stats, start)

        if alive_ids.numel():
            _pred_depth, pred_index = self._render_ids(frame["c2w"], frame["intr"], alive_ids)
            visible = torch.unique(pred_index[pred_index >= 0])
            stats["visible"] = int(visible.numel())
            cand_ids, cand_uv, cand_score, cand_track = [], [], [], []
            prev = index - 1
            tracked = alive_ids[self.last_frame[alive_ids] == prev]
            if not cfg.correspond:
                tracked = tracked[:0]
            if cfg.association == "projective":
                cam = to_camera(self.pos[visible], frame["c2w"])
                zs = cam[:, 2].clamp_min(1e-3)
                fx_, fy_, cx_, cy_ = (float(value) for value in frame["intr"])
                cand_ids.append(visible)
                cand_uv.append(torch.stack((fx_ * cam[:, 0] / zs + cx_, fy_ * cam[:, 1] / zs + cy_), -1))
                cand_score.append(torch.ones_like(zs))
                cand_track.append(torch.ones_like(visible, dtype=torch.bool))
                tracked = tracked[:0]
            tracks = None
            if tracked.numel() and self.track_fn is not None and self.frames[prev]["key"] is not None:
                tracks = self.track_fn(self.frames[prev]["key"], key, self.last_uv[tracked])
            if tracks is not None:
                uv, score = tracks
                stats["tracks"] = stats.get("tracks", 0) + 1
                cand_ids.append(tracked)
                cand_uv.append(uv)
                cand_score.append(score)
                cand_track.append(torch.ones_like(tracked, dtype=torch.bool))
            elif tracked.numel() and self.frames[prev]["rgb"] is not None:
                uv, score = self._flow_corr(self.frames[prev]["rgb"], frame["rgb"], self.last_uv[tracked], stats)
                cand_ids.append(tracked)
                cand_uv.append(uv)
                cand_score.append(score)
                cand_track.append(torch.ones_like(tracked, dtype=torch.bool))
            is_tracked = torch.zeros_like(self.alive)
            gated = None
            if cfg.match_fallback and cand_ids:
                gated = self._gate(
                    frame, torch.cat(cand_ids), torch.cat(cand_uv), torch.cat(cand_score), torch.cat(cand_track), stats
                )
                is_tracked[gated[0]] = True
                cand_ids, cand_uv, cand_score, cand_track = [], [], [], []
            else:
                is_tracked[tracked] = True
            need = visible[~is_tracked[visible]]
            need = need[self.last_kf[need] >= 0]
            if need.numel() and cfg.association == "correspondence" and cfg.correspond:
                owner = self.last_kf[need]
                counts = torch.bincount(owner, minlength=len(self.keyframes))
                for kf in torch.argsort(counts, descending=True)[: cfg.match_keyframes].tolist():
                    if int(counts[kf]) == 0:
                        break
                    chosen = need[owner == kf]
                    uv, score = self._flow_corr(self.frames[self.keyframes[kf]]["rgb"], frame["rgb"],
                                                self.last_kf_uv[chosen], stats)
                    cand_ids.append(chosen)
                    cand_uv.append(uv)
                    cand_score.append(score)
                    cand_track.append(torch.zeros_like(chosen, dtype=torch.bool))
            if cand_ids:
                m_gate = self._gate(
                    frame, torch.cat(cand_ids), torch.cat(cand_uv), torch.cat(cand_score), torch.cat(cand_track), stats
                )
                if gated is not None:
                    stats["fallback_matched"] = int(torch.isin(m_gate[0], tracked).sum())
                gated = m_gate if gated is None else tuple(torch.cat((a, b)) for a, b in zip(gated, m_gate))
            if gated is not None:
                accepted, landing, from_track, strict = gated
                stats["tracked"] = int(from_track.sum())
                stats["matched"] = int((~from_track).sum())
                place = torch.zeros_like(self.alive)
                place[accepted[strict]] = True
                accepted, landing, merged = self._merge(frame, accepted, landing)
                stats["merged"] = merged
                strict = place[accepted]
                seeded = torch.where(is_tracked[accepted], self.last_claim[accepted], self.kf_claim[accepted])
                stats["identity_only"] = int((~strict).sum())
                ray_uv = self._project(frame, accepted[strict]) if cfg.correspond_update == "project" else None
                self._observe(frame, index, accepted[strict], landing[strict], ray_uv=ray_uv)
                self._link(index, accepted[~strict], landing[~strict])
                self.corr_hits[accepted] += 1
            confirmed = accepted
            is_corr = torch.ones_like(accepted, dtype=torch.bool)
            stats["vis_corr"] = int(torch.isin(visible, accepted).sum())
            if self.truth_fn is not None:
                self._truth("corr", index, accepted, landing, stats)
                if gated is not None:
                    self._truth("corrc", index, accepted[seeded], landing[seeded], stats)
                    self._truth("corrm", index, accepted[~seeded], landing[~seeded], stats)
                would, would_uv = self._project_assign(frame, accepted)
                stats["corr_in_window"] = int(would.numel())
                self._truth("cwin", index, would, would_uv, stats)
            if cfg.write_mode == "identity" and cfg.identity_assign:
                rest = visible[~torch.isin(visible, accepted)]
                ids, uv = self._project_assign(frame, rest, stats)
                if self.debug is not None:
                    probe = self._probe_claims(frame, ids, uv)
                    probe.update(frame=index, key=key, corr_ids=accepted.cpu(), corr_uv=landing.cpu())
                link = torch.zeros_like(ids, dtype=torch.bool)
                if cfg.assign_check == "ncc" and ids.numel():
                    if cfg.assign_search_px > 0:
                        ncc, flat, found = self._appearance_search(frame, ids, uv)
                    else:
                        ncc, flat = self._appearance(frame, ids, uv)
                        found = uv
                    match = ~flat & (ncc >= cfg.assign_ncc)
                    shift = (found - uv).norm(dim=-1)
                    stats["assign_moved"] = int((match & (shift > 0.5)).sum())
                    stats["assign_shift_px"] = float(shift[match].sum())
                    uv = torch.where(match[:, None], found, uv)
                    if cfg.assign_flat == "observe":
                        match |= flat
                    elif cfg.assign_flat == "link":
                        link = flat
                    keep = match | link
                    stats["assign_flat"] = int(flat.sum())
                    stats["assign_rejected"] = int((~keep).sum())
                    if probe is not None:
                        probe.update(kept=keep.cpu(), flat=flat.cpu(), claim_uv=uv.cpu())
                    rejected = ids[~keep]
                    self._truth("drop", index, rejected, uv[~keep], stats)
                    ids, uv, link = ids[keep], uv[keep], link[keep]
                if cfg.assign_update == "link":
                    link[:] = True
                self._link(index, ids[link], uv[link], claim=True)
                self._observe(frame, index, ids[~link], uv[~link], claim=True)
                stats["assigned"] = int(ids.numel())
                self._truth("claim", index, ids, uv, stats)
                accepted, landing = torch.cat((accepted, ids)), torch.cat((landing, uv))
                is_corr = torch.cat((is_corr, torch.zeros_like(ids, dtype=torch.bool)))
            stats["accepted"] = int(accepted.numel())
            stats["carved"] = self._carve(frame, confirmed if cfg.carve_exempt else None)
            keep = self.alive[accepted]
            accepted, landing, is_corr = accepted[keep], landing[keep], is_corr[keep]
            if cfg.color_update == "mean":
                self._fuse_color(frame, accepted, landing)
            if cfg.write_mode == "identity":
                view_ids, view_uv = accepted, landing
                if cfg.view_capture == "visible":
                    extra, extra_uv = self._seen(frame, accepted)
                    view_ids, view_uv = torch.cat((accepted, extra)), torch.cat((landing, extra_uv))
                stats["views_added"] = self._add_views(frame, index, view_ids, view_uv)

        new_cells = self._uncovered(frame, accepted, landing, stats, rejected=rejected, is_corr=is_corr)
        centers = [self.frames[f]["center"] for f in self.keyframes]
        forwards = [self.frames[f]["forward"] for f in self.keyframes]
        need = cfg.kf_new_frac * self.grid_uv.shape[0]
        kf_new_count = int(new_cells.numel()) - int(stats.get("thin_cells", 0))
        far = (app_bad is None or cfg.kf_pose) and _pose_far(
            frame["center"], frame["forward"], centers, forwards, cfg.kf_trans, cfg.kf_rot_deg)
        if cfg.kf_rule == "revisit_holes" and self.keyframes and not far:
            # First visit (pose far from existing keyframes) uses normal geometry rule; revisits (near an
            # existing keyframe) only trigger a keyframe when the read-out actually has >= 5% uncolored holes.
            app_bad = self._uncolorable(frame, stats)
            new_content = int(app_bad.sum()) >= need
        else:
            new_content = kf_new_count >= need if app_bad is None else int(app_bad.sum()) >= need
        is_kf = not self.keyframes or new_content or far
        reason = "kf_first" if not self.keyframes else "kf_content" if new_content else "kf_pose" if far else None
        if reason is not None:
            stats[reason] = 1
        if is_kf:
            kf = len(self.keyframes)
            self.keyframes.append(index)
            frame["kf"] = kf
            seed = is_corr if cfg.claim_seed == "corr" else torch.ones_like(is_corr)
            if bool(seed.any()):
                self.last_kf[accepted[seed]] = kf
                self.last_kf_uv[accepted[seed]] = landing[seed]
                self.kf_claim[accepted[seed]] = ~is_corr[seed]
            stats["spawned"] = self._spawn(frame, index, kf, new_cells, stats=stats)
        elif cfg.write_mode == "identity":
            stats["spawned"] = self._spawn(frame, index, -1, new_cells, host=-(index + 1), stats=stats)
        if self.debug is not None:
            probe = probe or {"frame": index, "key": key}
            probe.update(new_uv=self.grid_uv[new_cells].cpu(), stats=dict(stats))
            self.debug.append(probe)
        return self._finish_write(frame, index, stats, start, is_kf, new_cells)

    def _flow_corr(self, src_rgb, dst_rgb, uv, stats: dict):
        """Flow landings of source pixels ``uv``; with ``corr_fb_px`` a failed round trip zeroes the score."""

        flow, cov = self.flow_fn(src_rgb, dst_rgb)
        stats["flows"] += 1
        land, score = sample_flow(flow, cov, uv)
        if self.cfg.corr_fb_px > 0:
            back_flow, back_cov = self.flow_fn(dst_rgb, src_rgb)
            stats["flows"] += 1
            back, back_score = sample_flow(back_flow, back_cov, land)
            fail = (back - uv).norm(dim=-1) > self.cfg.corr_fb_px
            score = torch.where(fail, torch.zeros_like(score), torch.minimum(score, back_score))
        return land, score

    def _gate(self, frame, ids, uv, score, from_track, stats: dict | None = None):
        cfg = self.cfg
        fx, fy, cx, cy = (float(value) for value in frame["intr"])
        order = torch.argsort(score, descending=True)
        ids, uv, score, from_track = ids[order], uv[order], score[order], from_track[order]
        unique, inverse = torch.unique(ids, return_inverse=True)
        first = torch.full((unique.numel(),), ids.numel(), dtype=torch.long, device=self.device)
        first.scatter_reduce_(0, inverse, torch.arange(ids.numel(), device=self.device), reduce="amin")
        ids, uv, score, from_track = ids[first], uv[first], score[first], from_track[first]

        ok = score > cfg.cov_min
        ok &= (uv[:, 0] >= 0) & (uv[:, 0] <= self.width - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= self.height - 1)
        observed = self._sample_depth(frame["depth"], uv)
        ok &= observed > 1e-4
        if stats is not None:
            stats["candidates"] = stats.get("candidates", 0) + int(ids.numel())
            stats["rej_flow"] = stats.get("rej_flow", 0) + int((~ok).sum())
        cam = to_camera(self.pos[ids], frame["c2w"])
        zc = cam[:, 2].clamp_min(1e-3)
        if cfg.association == "projective":
            ok &= (cam[:, 2] > 1e-3) & ((observed - zc).abs() < cfg.cover_depth * zc)
            return ids[ok], uv[ok], from_track[ok], torch.ones_like(ok[ok])
        pu = fx * cam[:, 0] / zc + cx
        pv = fy * cam[:, 1] / zc + cy
        before = int(ok.sum())
        ok &= (cam[:, 2] > 1e-3) & (torch.hypot(pu - uv[:, 0], pv - uv[:, 1]) < cfg.proj_gate_px)
        if stats is not None:
            stats["rej_proj"] = stats.get("rej_proj", 0) + (before - int(ok.sum()))
        if cfg.corr_gate == "loose":
            return ids[ok], uv[ok], from_track[ok], torch.ones_like(ok[ok])
        before = int(ok.sum())
        loose = ok.clone()

        origin, direction, _norm = self._rays(uv, frame)
        rel = self.pos[ids].double() - origin
        along = (rel * direction).sum(-1)
        ok &= along > 1e-3
        along = along.clamp_min(1e-3)
        perp = (rel - along[:, None] * direction).norm(dim=-1)
        host_o, host_d = self.host_o[ids], self.host_d[ids]
        cross = torch.cross(host_d, direction, dim=-1)
        cross_norm = cross.norm(dim=-1)
        offset = origin - host_o
        skew = torch.where(
            cross_norm > 1e-6,
            (offset * cross).sum(-1).abs() / cross_norm.clamp_min(1e-12),
            torch.cross(offset, host_d, dim=-1).norm(dim=-1),
        )
        ok &= skew / along < cfg.host_ray_px / fx
        ok &= (self.nobs[ids] < 2) | (perp / along < cfg.point_ray_px / fx)
        if stats is not None:
            stats["rej_ray"] = stats.get("rej_ray", 0) + (before - int(ok.sum()))
            ray_fail = loose & ~ok
            if bool(ray_fail.any()):
                self._truth("rray", len(self.frames) - 1, ids[ray_fail], uv[ray_fail], stats)
        if cfg.corr_gate == "split":
            return ids[loose], uv[loose], from_track[loose], ok[loose]
        return ids[ok], uv[ok], from_track[ok], torch.ones_like(ok[ok])

    def _merge(self, frame, ids, uv):
        """Fold surfels whose correspondences land on the same pixel into the oldest one."""

        cfg = self.cfg
        if ids.numel() < 2:
            return ids, uv, 0
        from scipy.spatial import cKDTree

        pairs = cKDTree(uv.cpu().numpy()).query_pairs(cfg.merge_px, output_type="ndarray")
        if len(pairs) == 0:
            return ids, uv, 0
        z = to_camera(self.pos[ids], frame["c2w"])[:, 2].cpu().numpy()
        za, zb = z[pairs[:, 0]], z[pairs[:, 1]]
        pairs = pairs[np.abs(za - zb) < cfg.merge_depth * np.minimum(za, zb)]
        if len(pairs) and cfg.merge_host_check:
            # Same-host surfels are distinct grid points; true duplicates lie on both host rays.
            a = torch.as_tensor(pairs[:, 0], device=self.device)
            b = torch.as_tensor(pairs[:, 1], device=self.device)
            ia, ib = ids[a], ids[b]
            da, db = self.host_d[ia], self.host_d[ib]
            offset = self.host_o[ib] - self.host_o[ia]
            cross = torch.cross(da, db, dim=-1)
            cross_norm = cross.norm(dim=-1)
            skew = torch.where(
                cross_norm > 1e-6,
                (offset * cross).sum(-1).abs() / cross_norm.clamp_min(1e-12),
                torch.cross(offset, da, dim=-1).norm(dim=-1),
            )
            along = ((self.pos[ia].double() - self.host_o[ia]) * da).sum(-1).clamp_min(1e-3)
            ok = (self.host_kf[ia] != self.host_kf[ib]) & (skew / along < cfg.merge_ray_px / float(frame["intr"][0]))
            pairs = pairs[ok.cpu().numpy()]
        if len(pairs) == 0:
            return ids, uv, 0
        parent = list(range(ids.numel()))

        def find(node):
            while parent[node] != node:
                parent[node] = parent[parent[node]]
                node = parent[node]
            return node

        host = ids.cpu().numpy()
        for a, b in pairs.tolist():
            ra, rb = find(a), find(b)
            if ra == rb:
                continue
            if host[ra] < host[rb]:
                parent[rb] = ra
            else:
                parent[ra] = rb
        roots = np.array([find(node) for node in range(ids.numel())])
        drop = np.nonzero(roots != np.arange(ids.numel()))[0]
        if drop.size == 0:
            return ids, uv, 0
        keep_ids = ids[torch.as_tensor(roots[drop], device=self.device)]
        gone = ids[torch.as_tensor(drop, device=self.device)]
        self.A.index_add_(0, keep_ids, self.A[gone])
        self.b.index_add_(0, keep_ids, self.b[gone])
        self.nobs.index_add_(0, keep_ids, self.nobs[gone])
        self.alive[gone] = False
        self._solve(torch.unique(keep_ids))
        self.merges += int(drop.size)
        mask = torch.ones(ids.numel(), dtype=torch.bool, device=self.device)
        mask[torch.as_tensor(drop, device=self.device)] = False
        return ids[mask], uv[mask], int(drop.size)

    def _project(self, frame, ids: torch.Tensor) -> torch.Tensor:
        fx, fy, cx, cy = (float(value) for value in frame["intr"])
        cam = to_camera(self.pos[ids], frame["c2w"])
        zs = cam[:, 2].clamp_min(1e-3)
        uv = torch.stack((fx * cam[:, 0] / zs + cx, fy * cam[:, 1] / zs + cy), -1)
        uv[:, 0] = uv[:, 0].clamp(0, self.width - 1)
        uv[:, 1] = uv[:, 1].clamp(0, self.height - 1)
        return uv

    def _observe(self, frame, index: int, ids: torch.Tensor, uv: torch.Tensor, ray_uv: torch.Tensor | None = None,
                 claim: bool = False) -> None:
        """Add the ray (and depth prior) through ``ray_uv`` (default ``uv``) to surfels ``ids`` and re-solve.

        ``uv`` is where the surfel was seen and seeds the next frame's tracking (``_seed``).
        """

        if ids.numel() == 0:
            return
        ray_uv = uv if ray_uv is None else ray_uv
        origin, direction, norm = self._rays(ray_uv, frame)
        t_weight = ((self.pos[ids].double() - origin) * direction).sum(-1)
        d_obs = self._sample_depth(frame["depth"], ray_uv).double()
        if not claim and self.cfg.edge_spawn == "split":
            px = ray_uv[:, 0].round().long().clamp(0, self.width - 1)
            py = ray_uv[:, 1].round().long().clamp(0, self.height - 1)
            best_d = d_obs.clone()
            best_diff = (d_obs * norm - t_weight).abs()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nd = frame["depth"][(py + dy).clamp(0, self.height - 1), (px + dx).clamp(0, self.width - 1)].double()
                    diff = (nd * norm - t_weight).abs()
                    better = (nd > 1e-4) & (diff < best_diff)
                    best_d = torch.where(better, nd, best_d)
                    best_diff = torch.where(better, diff, best_diff)
            d_obs = best_d
        t_prior = d_obs * norm
        if self.cfg.edge_spawn == "split":
            t_prior = torch.where((t_prior - t_weight).abs() <= self.cfg.assign_depth * t_weight.clamp_min(1e-2),
                                  t_prior, torch.zeros_like(t_prior))
        a, b = self._ray_terms(origin, direction, t_prior, t_weight, float(frame["intr"][0]))
        self.A[ids] += a
        self.b[ids] += b
        self.nobs[ids] += 1
        self.support[ids] += 1
        self._solve(ids)
        if self.cfg.normal_update and not claim:
            ncam, cosine, nok = depth_geometry(frame["depth"], frame["intr"], max(1, self.cfg.stride // 2))
            px = ray_uv[:, 0].round().long().clamp(0, self.width - 1)
            py = ray_uv[:, 1].round().long().clamp(0, self.height - 1)
            good = nok[py, px] & (cosine[py, px] > 0.25)
            if bool(good.any()):
                upd = ids[good]
                nw = ncam[py[good], px[good]] @ frame["c2w"][:3, :3].T
                w = (1.0 / self.nobs[upd].float().clamp(2.0, 10.0))[:, None]
                blended = (1.0 - w) * self.normal[upd] + w * nw
                self.normal[upd] = blended / blended.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        self._seed(index, ids, uv, claim)

    def _link(self, index: int, ids: torch.Tensor, uv: torch.Tensor, claim: bool = False) -> None:
        """Identity without a position update: ``ids`` were seen at ``uv`` (seeds tracking, patches, coverage)."""

        if ids.numel() == 0:
            return
        self.support[ids] += 1
        self._seed(index, ids, uv, claim)

    def _seed(self, index: int, ids: torch.Tensor, uv: torch.Tensor, claim: bool) -> None:
        """Track ``ids`` from ``uv`` in the next write; a claim does not under ``claim_seed="corr"``."""

        if claim and self.cfg.claim_seed == "corr":
            return
        self.last_frame[ids] = index
        self.last_uv[ids] = uv
        self.last_claim[ids] = claim

    def _fuse_color(self, frame, ids: torch.Tensor, uv: torch.Tensor) -> None:
        if ids.numel() == 0:
            return
        ids, first = np.unique(ids.cpu().numpy(), return_index=True)
        ids = torch.as_tensor(ids, device=self.device)
        uv = uv[torch.as_tensor(first, device=self.device)]
        stride = self.cfg.stride
        pooled = F.avg_pool2d(frame["rgb"][None].float(), stride)[0]
        cx = (uv[:, 0] / stride).long().clamp(0, pooled.shape[2] - 1)
        cy = (uv[:, 1] / stride).long().clamp(0, pooled.shape[1] - 1)
        sample = pooled[:, cy, cx].T
        weight = 1.0 / self.support[ids].clamp(1, self.cfg.color_window).float()
        mixed = self.color[ids].float() * (1 - weight[:, None]) + sample * weight[:, None]
        self.color[ids] = mixed.round().clamp(0, 255).byte()

    def _depth_edges(self, frame) -> torch.Tensor:
        """Pixels within ``assign_edge_px`` of a depth discontinuity (max/min depth above ``edge_ratio``)."""

        radius = self.cfg.assign_edge_px
        depth = frame["depth"][None, None]
        valid = depth > 1e-4
        high = F.max_pool2d(torch.where(valid, depth, torch.zeros_like(depth)), 2 * radius + 1, 1, radius)
        low = -F.max_pool2d(-torch.where(valid, depth, torch.full_like(depth, 1e6)), 2 * radius + 1, 1, radius)
        return (high > self.cfg.edge_ratio * low)[0, 0]

    def _project_assign(self, frame, ids: torch.Tensor, stats: dict | None = None):
        """Visible surfels without a correspondence whose projection agrees with this frame's depth."""

        if ids.numel() == 0:
            return ids, torch.zeros(0, 2, device=self.device)
        fx, fy, cx, cy = (float(value) for value in frame["intr"])
        cam = to_camera(self.pos[ids], frame["c2w"])
        zs = cam[:, 2].clamp_min(1e-3)
        uv = torch.stack((fx * cam[:, 0] / zs + cx, fy * cam[:, 1] / zs + cy), -1)
        inside = (cam[:, 2] > 1e-3) & (uv[:, 0] >= 0) & (uv[:, 0] <= self.width - 1)
        inside &= (uv[:, 1] >= 0) & (uv[:, 1] <= self.height - 1)
        observed = self._sample_depth(frame["depth"], uv)
        ok = inside & (observed > 1e-4) & ((observed - zs).abs() < self.cfg.assign_depth * zs)
        if self.cfg.assign_edge_px > 0:
            px = uv[:, 0].round().long().clamp(0, self.width - 1)
            py = uv[:, 1].round().long().clamp(0, self.height - 1)
            edge = ok & self._depth_edges(frame)[py, px]
            ok &= ~edge
            if stats is not None:
                stats["assign_edge"] = int(edge.sum())
        if self.cfg.edge_cos > 0:
            px = uv[:, 0].round().long().clamp(0, self.width - 1)
            py = uv[:, 1].round().long().clamp(0, self.height - 1)
            ok &= ~self._grazing(frame)[py, px]
        return ids[ok], uv[ok]

    def _birth_uv(self, ids: torch.Tensor) -> torch.Tensor:
        """The pixel of each surfel's birth write that its host ray goes through."""

        uv = torch.zeros(ids.numel(), 2, device=self.device)
        birth = self.birth[ids]
        for index in torch.unique(birth).tolist():
            pick = birth == index
            frame = self.frames[index]
            cam = to_camera((self.host_o[ids[pick]] + self.host_d[ids[pick]]).float(), frame["c2w"])
            fx, fy, cx, cy = (float(value) for value in frame["intr"])
            zs = cam[:, 2].clamp_min(1e-6)
            uv[pick] = torch.stack((fx * cam[:, 0] / zs + cx, fy * cam[:, 1] / zs + cy), -1)
        return uv

    def _truth(self, prefix: str, index: int, ids: torch.Tensor, uv: torch.Tensor, stats: dict) -> None:
        if self.truth_fn is None or ids.numel() == 0:
            return
        for key, value in self.truth_fn(self.birth[ids], self._birth_uv(ids), index, uv).items():
            stats[f"{prefix}_{key}"] = stats.get(f"{prefix}_{key}", 0) + value

    def _best_view(self, frame, ids: torch.Tensor) -> torch.Tensor:
        """Each surfel's stored view whose direction is nearest the ray from this frame's camera."""

        ray = self.pos[ids] - frame["c2w"][:3, 3]
        ray = ray / ray.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cosine = torch.where(self.view_ok[ids], (self.view_dir[ids] * ray[:, None]).sum(-1), torch.full_like(self.view_px[ids], -2.0))
        return cosine.argmax(1)

    def _stored_gray(self, frame, ids: torch.Tensor):
        """Zero-mean gray of each surfel's stored view patch nearest the current ray, its norm, and whether
        that view exists."""

        best = self._best_view(frame, ids)
        a = (self.view_patch[ids, best].float() @ self._gray).flatten(1)
        a = a - a.mean(1, keepdim=True)
        return a, a.norm(dim=1), self.view_ok[ids, best]

    def _flat(self, sa: torch.Tensor, sb: torch.Tensor, rule: str | None = None):
        """Claims too flat to tell by NCC, and claims where exactly one patch is flat (a mismatch under
        ``assign_flat_rule="both"``, never under ``either``)."""

        n = float(self.cfg.patch_px)
        fa, fb = sa / n < self.cfg.assign_flat_std, sb / n < self.cfg.assign_flat_std
        if (rule or self.cfg.assign_flat_rule) == "both":
            return fa & fb, fa ^ fb
        return fa | fb, torch.zeros_like(fa)

    @property
    def _gray(self) -> torch.Tensor:
        return torch.tensor([0.299, 0.587, 0.114], device=self.device)

    def _current_gray(self, frame, uv: torch.Tensor, step: torch.Tensor):
        b = (self._patches(frame, *self._align(uv, step)).float() @ self._gray).flatten(1)
        b = b - b.mean(1, keepdim=True)
        return b, b.norm(dim=1)

    def _appearance(self, frame, ids: torch.Tensor, uv: torch.Tensor):
        """Zero-mean NCC (gray) between each surfel's stored view nearest the current ray and this frame's
        patch at ``uv`` over the same footprint, and whether either patch is too flat to tell."""

        a, sa, ok = self._stored_gray(frame, ids)
        b, sb = self._current_gray(frame, uv, self._patch_step(frame, ids))
        ncc = (a * b).sum(1) / (sa * sb).clamp_min(1e-6)
        flat, onesided = self._flat(sa, sb)
        return torch.where(ok & ~onesided, ncc, torch.full_like(ncc, -1.0)), flat

    def _appearance_search(self, frame, ids: torch.Tensor, uv: torch.Tensor, radius: int | None = None,
                           step_px: int | None = None, rule: str | None = None):
        """``_appearance`` at the best of the offsets within +-``radius`` (``assign_search_px``) of ``uv`` whose
        frame depth agrees with the surfel's depth within ``assign_depth``. Ties go to the smaller offset.
        Flatness is judged at ``uv``; under ``rule="both"`` a flat stored view never matches by NCC and a flat
        offset never matches a textured view. Returns NCC, flat, and the best position."""

        cfg = self.cfg
        rule = rule or cfg.assign_flat_rule
        a, sa, ok = self._stored_gray(frame, ids)
        step = self._patch_step(frame, ids)
        zs = to_camera(self.pos[ids], frame["c2w"])[:, 2].clamp_min(1e-3)
        r = cfg.assign_search_px if radius is None else radius
        s = max(cfg.assign_search_step if step_px is None else step_px, 1)
        steps = torch.arange(-r, r + 1, s, device=self.device, dtype=torch.float32)
        best = torch.full_like(zs, -2.0)
        found = uv.clone()
        flat = None
        for dy in steps:
            for dx in steps:
                offset = torch.stack((dx, dy))
                at = uv + offset
                inside = (at[:, 0] >= 0) & (at[:, 0] <= self.width - 1) & (at[:, 1] >= 0) & (at[:, 1] <= self.height - 1)
                observed = self._sample_depth(frame["depth"], at)
                good = inside & (observed > 1e-4) & ((observed - zs).abs() < cfg.assign_depth * zs)
                b, sb = self._current_gray(frame, at, step)
                here_flat, onesided = self._flat(sa, sb, rule)
                if bool(dx == 0) and bool(dy == 0):
                    flat = here_flat
                if rule == "both":
                    good &= ~onesided & ~here_flat
                ncc = (a * b).sum(1) / (sa * sb).clamp_min(1e-6) - 1e-3 * float(offset.norm())
                better = good & (ncc > best)
                best = torch.where(better, ncc, best)
                found = torch.where(better[:, None], at, found)
        best = torch.where(ok & (best > -2.0), best, torch.full_like(best, -1.0))
        if flat is None:
            b, sb = self._current_gray(frame, uv, step)
            flat = self._flat(sa, sb, rule)[0]
        return best, flat, found

    def _probe_claims(self, frame, ids: torch.Tensor, uv: torch.Tensor, radius: int = 8, step_px: int = 2) -> dict:
        """Claim candidates ``ids`` at their projections ``uv`` under every appearance test, whatever the
        config: NCC at ``uv`` and searched within +-``radius`` px, where the search lands, whether the stored
        view or the frame patch at ``uv`` is flat, and with ``debug_patches`` the three RGB patches."""

        out = {"ids": ids.cpu(), "uv": uv.cpu()}
        if self.cfg.write_mode != "identity" or ids.numel() == 0:
            return out
        a, sa, ok = self._stored_gray(frame, ids)
        step = self._patch_step(frame, ids)
        b, sb = self._current_gray(frame, uv, step)
        ncc = (a * b).sum(1) / (sa * sb).clamp_min(1e-6)
        searched, _flat, found = self._appearance_search(frame, ids, uv, radius, step_px, rule="either")
        n = float(self.cfg.patch_px)
        out.update(ncc=torch.where(ok, ncc, torch.full_like(ncc, -1.0)).cpu(), ncc_search=searched.cpu(),
                   found=found.cpu(), stored_flat=(sa / n < self.cfg.assign_flat_std).cpu(),
                   frame_flat=(sb / n < self.cfg.assign_flat_std).cpu(), view_ok=ok.cpu(),
                   depth=to_camera(self.pos[ids], frame["c2w"])[:, 2].cpu())
        if self.debug_patches:
            best = self._best_view(frame, ids)
            out.update(stored=self.view_patch[ids, best].cpu(),
                       here=self._patches(frame, *self._align(uv, step)).cpu(),
                       there=self._patches(frame, *self._align(found, step)).cpu())
        return out

    def _patch_step(self, frame, ids: torch.Tensor) -> torch.Tensor:
        """Frame pixels per patch pixel so that the patch spans the surfel's disk."""

        z = to_camera(self.pos[ids], frame["c2w"])[:, 2].clamp_min(1e-3)
        footprint = self.radius[ids] * float(frame["intr"][0]) / z
        return footprint / ((self.cfg.patch_px - 1) * 0.5)

    def _align(self, uv: torch.Tensor, step: torch.Tensor):
        if self.cfg.patch_align != "pixel":
            return uv, step
        step = step.round().clamp_min(1.0)
        first = -(self.cfg.patch_px - 1) * 0.5 * step
        return torch.round(uv + first[:, None]) - first[:, None], step

    def _patches(self, frame, uv: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
        """``[N,P,P,3]`` uint8 samples of ``frame`` centred on ``uv``, ``step`` frame pixels apart."""

        p = self.cfg.patch_px
        offsets = torch.arange(p, device=self.device, dtype=torch.float32) - (p - 1) * 0.5
        dy, dx = torch.meshgrid(offsets, offsets, indexing="ij")
        x = uv[:, 0, None, None] + dx * step[:, None, None]
        y = uv[:, 1, None, None] + dy * step[:, None, None]
        grid = torch.stack((2.0 * x / (self.width - 1) - 1.0, 2.0 * y / (self.height - 1) - 1.0), -1)
        image = frame["rgb"][None].float()
        out = F.grid_sample(image, grid.view(1, -1, p, 2), mode="bilinear", padding_mode="border", align_corners=True)
        return out[0].permute(1, 2, 0).reshape(-1, p, p, 3).round().clamp(0, 255).byte()

    def _view_geometry(self, frame, ids: torch.Tensor):
        rel = self.pos[ids] - frame["c2w"][:3, 3]
        dist = rel.norm(dim=-1).clamp_min(1e-6)
        z = to_camera(self.pos[ids], frame["c2w"])[:, 2].clamp_min(1e-3)
        return rel / dist[:, None], z / float(frame["intr"][0])

    def _seen(self, frame, exclude: torch.Tensor):
        """Surfels outside ``exclude`` that this frame sees: front-facing, winning the z-buffer at their
        projected center, and within ``cover_depth`` of the frame's depth there."""

        ids = self.alive.nonzero().squeeze(1)
        ids = ids[~torch.isin(ids, exclude)]
        if ids.numel() == 0:
            return ids, torch.zeros(0, 2, device=self.device)
        fx, fy, cx, cy = (float(value) for value in frame["intr"])
        cam = to_camera(self.pos[ids], frame["c2w"])
        z = cam[:, 2]
        zs = z.clamp_min(1e-3)
        uv = torch.stack((fx * cam[:, 0] / zs + cx, fy * cam[:, 1] / zs + cy), -1)
        inside = (z > 1e-3) & (uv[:, 0] >= 0) & (uv[:, 0] <= self.width - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= self.height - 1)
        inside &= (self.normal[ids] @ frame["c2w"][:3, :3] * cam).sum(-1) < 0
        _depth, index = self._render_ids(frame["c2w"], frame["intr"])
        px = uv[:, 0].round().long().clamp(0, self.width - 1)
        py = uv[:, 1].round().long().clamp(0, self.height - 1)
        observed = frame["depth"][py, px]
        seen = inside & (index[py, px] == ids) & (observed > 1e-4) & ((observed - zs).abs() < self.cfg.cover_depth * zs)
        return ids[seen], uv[seen]

    def _add_views(self, frame, index: int, ids: torch.Tensor, uv: torch.Tensor) -> int:
        """Store this frame's patch for surfels seen from a new direction, or much closer than before.

        A full surfel replaces the stored view most redundant with another stored view.
        """

        cfg = self.cfg
        if ids.numel() == 0:
            return 0
        ids, first = np.unique(ids.cpu().numpy(), return_index=True)
        ids = torch.as_tensor(ids, device=self.device)
        uv = uv[torch.as_tensor(first, device=self.device)]
        direction, px = self._view_geometry(frame, ids)
        ok = self.view_ok[ids]
        same = ok
        if cfg.view_dist_ratio > 0:
            scale = (px[:, None] / self.view_px[ids].clamp_min(1e-9)).log().abs()
            same = ok & (scale < math.log(cfg.view_dist_ratio))
        cosine = torch.where(same, (self.view_dir[ids] * direction[:, None]).sum(-1), torch.full_like(ok, -2.0, dtype=torch.float32))
        best_cos, best = cosine.max(1)
        novel = best_cos < math.cos(math.radians(cfg.view_deg))
        closer = ~novel & (px < cfg.view_closer * self.view_px[ids, best])
        if cfg.view_update == "latest":
            closer = ~novel
        slot = torch.full_like(best, -1)
        slot[closer] = best[closer]
        empty = ~ok
        has_empty = empty.any(1)
        slot = torch.where(novel & has_empty, empty.float().argmax(1), slot)
        full = novel & ~has_empty
        if bool(full.any()):
            dirs = self.view_dir[ids[full]]
            pair = torch.einsum("nkc,nlc->nkl", dirs, dirs)
            if cfg.view_dist_ratio > 0:
                logpx = self.view_px[ids[full]].clamp_min(1e-9).log()
                pair = pair - (logpx[:, :, None] - logpx[:, None, :]).abs()
            pair = pair - 3.0 * torch.eye(cfg.views, device=self.device)
            slot[full] = pair.max(2).values.argmax(1)
        write = slot >= 0
        if not bool(write.any()):
            return 0
        rows, cols = ids[write], slot[write]
        self.view_dir[rows, cols] = direction[write]
        self.view_px[rows, cols] = px[write]
        self.view_ok[rows, cols] = True
        self.view_frame[rows, cols] = index
        center, step = self._align(uv[write], self._patch_step(frame, rows))
        self.view_uv[rows, cols] = center
        self.view_step[rows, cols] = step
        self.view_patch[rows, cols] = self._patches(frame, center, step)
        return int(write.sum())

    def _landing_cover(self, frame, ids: torch.Tensor, landing: torch.Tensor) -> torch.Tensor:
        """Spawn-grid cells within the footprint of the surfel whose landing is nearest."""

        cfg = self.cfg
        grid = self.grid_uv
        if ids.numel() == 0:
            return torch.zeros(grid.shape[0], dtype=torch.bool, device=self.device)
        from scipy.spatial import cKDTree

        fx = float(frame["intr"][0])
        zc = to_camera(self.pos[ids], frame["c2w"])[:, 2].clamp_min(1e-3)
        widest = 0.75 if cfg.write_mode == "identity" else 3.0
        reach = (self.radius[ids] * fx / zc).clamp(0.75 * cfg.stride, widest * cfg.stride)
        dist, nearest = cKDTree(landing.cpu().numpy()).query(
            grid.cpu().numpy(), k=1, distance_upper_bound=3.0 * cfg.stride
        )
        hit = np.isfinite(dist)
        limit = np.zeros_like(dist)
        limit[hit] = reach.cpu().numpy()[nearest[hit]]
        return torch.as_tensor(hit & (dist <= limit), device=self.device)

    def _uncovered(self, frame, accepted, landing, stats: dict | None = None, rejected: torch.Tensor | None = None,
                   is_corr: torch.Tensor | None = None) -> torch.Tensor:
        """Spawn-grid cells with depth that no correspondence and no fused depth explains.

        In ``identity`` mode a cell where the map lies in front of this frame's depth is a
        conflict with an existing surface (carving settles it), not a new surface. With
        ``assign_reject="spawn"`` cells rendered by a ``rejected`` claim are not explained by depth.
        ``is_corr`` marks the correspondence landings among ``accepted`` (the rest are claims); with it the
        stats split the spawnable cells by what would explain them: correspondence / claim landings, depth.
        """

        cfg = self.cfg
        grid = self.grid_uv
        z = self._sample_depth(frame["depth"], grid)
        covered = ~self._spawnable(frame, stats)
        spawnable = ~covered
        covered |= self._landing_cover(frame, accepted, landing)
        by_corr = by_claim = None
        if stats is not None and is_corr is not None and is_corr.numel() == accepted.numel():
            by_corr = self._landing_cover(frame, accepted[is_corr], landing[is_corr]) & spawnable
            by_claim = self._landing_cover(frame, accepted[~is_corr], landing[~is_corr]) & spawnable & ~by_corr
        fz = torch.zeros_like(z)
        if self.alive.any():
            fused, index = self._render_ids(frame["c2w"], frame["intr"])
            fused_med = median_depth(fused, preserve_fg=(cfg.depth_close_px > 0))
            if cfg.write_close_gaps and cfg.depth_close_px > 0:
                fused_med = close_depth_gaps(fused_med, size=cfg.depth_close_px, rel_tol=cfg.depth_close_rel)
            fz = self._sample_depth(fused_med, grid)
            if cfg.write_mode == "identity" and cfg.identity_spawn:
                conflict = ~covered & (fz > 0) & (fz < z * (1.0 - cfg.assign_depth))
                explained = (fz > 0) & (fz < z * (1.0 + cfg.assign_depth))
                if by_corr is not None:
                    depth_ok = explained & spawnable
                    land = by_corr | by_claim
                    stats.update(cell_spawnable=int(spawnable.sum()), cell_corr=int(by_corr.sum()),
                                 cell_claim=int(by_claim.sum()), cell_depth=int(depth_ok.sum()),
                                 cell_corr_depth=int((by_corr & depth_ok).sum()),
                                 cell_corr_nodepth=int((by_corr & ~depth_ok).sum()),
                                 cell_depth_only=int((depth_ok & ~land).sum()),
                                 cell_none=int((spawnable & ~land & ~depth_ok).sum()))
                owner = self._sample_depth(index, grid)
                if cfg.assign_reject == "spawn" and rejected is not None and rejected.numel():
                    refused = (owner >= 0) & torch.isin(owner.long(), rejected) & explained & ~covered & ~conflict
                    explained &= ~refused
                    if stats is not None:
                        stats["reject_cells"] = int(refused.sum())
                coarse = torch.zeros_like(explained)
                hit = owner >= 0
                if bool(hit.any()):
                    oz = to_camera(self.pos[owner[hit]], frame["c2w"])[:, 2].clamp_min(1e-3)
                    footprint = self.radius[owner[hit]] * float(frame["intr"][0]) / oz
                    coarse[hit] = footprint > cfg.refine_ratio * 0.75 * cfg.stride
                coarse &= explained & ~covered & ~conflict
                covered |= explained & ~coarse
                if cfg.edge_spawn in ("fg", "split"):
                    s = cfg.stride
                    gh, gw = self.height // s, self.width // s
                    dc = frame["depth"].view(gh, s, gw, s).permute(0, 2, 1, 3).reshape(-1, s * s)
                    fc = fused.view(gh, s, gw, s).permute(0, 2, 1, 3).reshape(-1, s * s)
                    z_fg = torch.quantile(dc, 0.15, dim=1)
                    z_bg = torch.quantile(dc, 0.85, dim=1)
                    fc_valid = torch.where(fc > 0, fc, torch.full_like(fc, float("inf")))
                    fz_fg = fc_valid.amin(1)
                    near_land = F.max_pool2d(covered.float().view(1, 1, gh, gw), 3, stride=1, padding=1).view(-1) > 0
                    thin_miss = spawnable & ~near_land & (z_fg > 1e-4) & (z_bg > cfg.edge_ratio * z_fg) & (
                        fz_fg > z_fg * (1.0 + cfg.assign_depth)
                    )
                    if stats is not None:
                        stats["thin_cells"] = int((thin_miss & covered).sum())
                    covered &= ~thin_miss
                if stats is not None:
                    stats["conflict"] = int(conflict.sum())
                    stats["refine"] = int(coarse.sum())
            else:
                covered |= (fz > 0) & ((fz - z).abs() < cfg.cover_depth * z.clamp_min(1e-4))
        cells = (~covered).nonzero().squeeze(1)
        if stats is not None:
            stats["respawn"] = int((fz[cells] > 0).sum())
        return cells

    @torch.no_grad()
    def _uncolorable(self, frame, stats: dict) -> torch.Tensor:
        """Spawnable grid cells that the memory, read at this frame's camera before the write, cannot color
        (``kf_rule="appearance"``): holes, and with ``kf_app_count="mismatch"`` cells whose appearance differs."""

        cfg = self.cfg
        out = self.read(frame["c2w"].double().cpu().numpy(), frame["intr"])
        read_u8 = torch.from_numpy(out["rgb"]).to(self.device).permute(2, 0, 1).contiguous()
        read = read_u8.float()
        mask = torch.from_numpy(out["mask"]).to(self.device).float()
        shifts = [(0, 0)]
        if cfg.kf_align == "flow":
            flow, _cov = self.flow_fn(frame["rgb"], read_u8)
            stats["flows"] += 1
            ys, xs = torch.meshgrid(torch.arange(self.height, device=self.device, dtype=torch.float32),
                                    torch.arange(self.width, device=self.device, dtype=torch.float32), indexing="ij")
            grid = torch.stack((2.0 * (xs + flow[0]) / (self.width - 1) - 1.0,
                                2.0 * (ys + flow[1]) / (self.height - 1) - 1.0), -1)[None]
            read = F.grid_sample(read[None], grid, mode="bilinear", align_corners=True)[0]
            mask = F.grid_sample(mask[None, None], grid, mode="nearest", align_corners=True)[0, 0]
        elif cfg.kf_align == "shift":
            s = cfg.kf_shift_px
            shifts = [(dy, dx) for dy in range(-s, s + 1, 2) for dx in range(-s, s + 1, 2)]
        stride = cfg.stride
        hole = F.avg_pool2d(mask[None, None], stride)[0, 0].reshape(-1) < 0.5
        bad = hole
        if cfg.kf_app_count == "mismatch":
            gray = torch.tensor([0.299, 0.587, 0.114], device=self.device)[:, None, None]
            obs = (frame["rgb"].float() * gray).sum(0)
            ref = (read * gray).sum(0)
            both = (mask > 0) & (ref > 1.0)
            gain = torch.median(obs[both] / ref[both]) if int(both.sum()) >= 64 else torch.tensor(1.0, device=self.device)

            def pool(x):
                return F.avg_pool2d(x[None, None], 2 * stride, stride, stride // 2)[0, 0].reshape(-1)

            match = torch.zeros_like(hole)
            for dy, dx in shifts:
                r = torch.roll(ref, (dy, dx), (0, 1))
                m = torch.roll(mask, (dy, dx), (0, 1))
                w = pool(m).clamp_min(1e-6)
                mo, mr = pool(obs * m) / w, pool(r * m) / w
                vo = (pool(obs * obs * m) / w - mo * mo).clamp_min(0.0)
                vr = (pool(r * r * m) / w - mr * mr).clamp_min(0.0)
                ncc = (pool(obs * r * m) / w - mo * mr) / (vo * vr).sqrt().clamp_min(1e-6)
                flat = vo.sqrt() < cfg.kf_app_flat_std
                match |= torch.where(flat, (mo - gain * mr).abs() < cfg.kf_app_flat_err, ncc >= cfg.kf_app_ncc)
            bad = hole | ~match
        bad &= self._spawnable(frame)
        stats["app_hole"] = int((hole & bad).sum())
        stats["app_mismatch"] = int((bad & ~hole).sum())
        return bad

    def _spawnable(self, frame, stats: dict | None = None) -> torch.Tensor:
        """Grid cells with valid depth that do not straddle a depth edge or sit on a grazing ramp."""

        cfg = self.cfg
        stride = cfg.stride
        z = self._sample_depth(frame["depth"], self.grid_uv)
        cells = frame["depth"].view(self.height // stride, stride, self.width // stride, stride)
        cells = cells.permute(0, 2, 1, 3).reshape(-1, stride * stride)
        low, high = torch.quantile(cells, torch.tensor([0.1, 0.9], device=self.device), dim=1)
        if cfg.edge_spawn in ("fg", "split"):
            ok = (z > 1e-4) & (low > 1e-4)
        else:
            ok = (z > 1e-4) & (low > 1e-4) & (high <= cfg.edge_ratio * low)
        if cfg.edge_cos > 0:
            px, py = self.grid_uv[:, 0].round().long(), self.grid_uv[:, 1].round().long()
            ramp = ok & self._grazing(frame)[py, px]
            ok &= ~ramp
            if stats is not None:
                stats["edge_cells"] = int(ramp.sum())
        return ok

    def _grazing(self, frame) -> torch.Tensor:
        """Pixels whose depth surface is within acos(``edge_cos``) of the view ray (cached per frame)."""

        if "grazing" not in frame:
            _normal, cosine, ok = depth_geometry(frame["depth"], frame["intr"], max(1, self.cfg.stride // 2))
            frame["grazing"] = ok & (cosine < self.cfg.edge_cos)
        return frame["grazing"]

    def _voxel_keys(self, points: torch.Tensor) -> torch.Tensor:
        cell = torch.floor(points / self.cfg.fusion_voxel).long() + _VOXEL_BIAS
        return (cell[:, 0] << 42) | (cell[:, 1] << 21) | cell[:, 2]

    def _write_voxel(self, frame, index: int, stats: dict, start: float) -> dict:
        """Coordinate association: the world voxel of the unprojected point is the identity."""

        cfg = self.cfg
        cells = self._spawnable(frame, stats).nonzero().squeeze(1)
        uv = self.grid_uv[cells]
        z = self._sample_depth(frame["depth"], uv).double()
        origin, direction, norm = self._rays(uv, frame)
        points = origin + (z * norm)[:, None] * direction
        keys = self._voxel_keys(points.float())
        owner = torch.tensor(
            [self._voxel_owner.get(key, -1) for key in keys.tolist()], dtype=torch.long, device=self.device
        )
        live = owner >= 0
        live_idx = live.nonzero().squeeze(1)
        live[live_idx[~self.alive[owner[live_idx]]]] = False
        hit = owner[live]
        if hit.numel():
            self.b.index_add_(0, hit, points[live])
            self.nobs.index_add_(0, hit, torch.ones_like(hit, dtype=torch.int32))
            self.support.index_add_(0, hit, torch.ones_like(hit, dtype=torch.int32))
            touched = torch.unique(hit)
            self.pos[touched] = (self.b[touched] / self.nobs[touched, None].double()).float()
            self.last_frame[touched] = index
            stats["accepted"] = int(touched.numel())
        if self.alive.any():
            stats["carved"] = self._carve(frame)

        miss = (~live).nonzero().squeeze(1)
        new_keys, inverse = torch.unique(keys[miss], return_inverse=True)
        first = torch.full((new_keys.numel(),), miss.numel(), dtype=torch.long, device=self.device)
        first.scatter_reduce_(0, inverse, torch.arange(miss.numel(), device=self.device), reduce="amin")
        new_cells = cells[miss[first]]
        centers = [self.frames[f]["center"] for f in self.keyframes]
        forwards = [self.frames[f]["forward"] for f in self.keyframes]
        is_kf = (
            not self.keyframes
            or int(new_cells.numel()) >= cfg.kf_new_frac * self.grid_uv.shape[0]
            or _pose_far(frame["center"], frame["forward"], centers, forwards, cfg.kf_trans, cfg.kf_rot_deg)
        )
        if is_kf:
            kf = len(self.keyframes)
            self.keyframes.append(index)
            frame["kf"] = kf
            base = int(self.alive.shape[0])
            stats["spawned"] = self._spawn(frame, index, kf, new_cells, points=points[miss[first]])
            for offset, key in enumerate(new_keys.tolist()):
                self._voxel_owner[key] = base + offset
        return self._finish_write(frame, index, stats, start, is_kf, new_cells)

    def _store_patch(self, frame, index: int, cells) -> None:
        cfg = self.cfg
        gh, gw = self.height // cfg.stride, self.width // cfg.stride
        grid = torch.zeros(gh * gw, device=self.device)
        grid[cells] = 1.0
        grid = grid.view(1, 1, gh, gw)
        if cfg.store_margin > 0:
            grid = F.max_pool2d(grid, 2 * cfg.store_margin + 1, stride=1, padding=cfg.store_margin)
        mask = F.interpolate(grid, size=(self.height, self.width), mode="nearest")[0, 0] > 0
        frame["patch_mask"] = mask
        frame["patch_rgb"] = frame["rgb"] * mask
        self.patches.append(index)

    def stored_px(self) -> int:
        """Pixels of appearance a read can use."""

        if self.cfg.appearance == "patch":
            return int(sum(int(self.frames[i]["patch_mask"].sum()) for i in self.patches))
        extra = sum(int(self.frames[i]["patch_mask"].sum()) for i in self.patches) if self.cfg.read_fill == "nonkf_patch" else 0
        return len(self.keyframes) * self.height * self.width + int(extra)

    def _finish_write(self, frame, index: int, stats: dict, start: float, is_kf: bool, new_cells) -> dict:
        if (self.cfg.appearance == "patch" or (self.cfg.read_fill == "nonkf_patch" and not is_kf)) and new_cells.numel():
            self._store_patch(frame, index, new_cells)
        if index >= 2:
            old = self.frames[index - 2]
            old.pop("grazing", None)
            if old["kf"] < 0 and self.cfg.patch_source != "frame":
                old["rgb"] = None
                if "patch_mask" not in old:
                    old["depth"] = None
        self.version += 1
        stats["keyframe"] = bool(is_kf)
        stats["uncovered"] = int(new_cells.numel())
        for key in ("tracked", "matched", "assigned", "assign_rejected", "assign_flat", "assign_moved", "reject_cells",
                    "spawned", "carved", "edge_cells", "uncovered", "respawn", "refine", "conflict", "app_hole",
                    "app_mismatch", "kf_first", "kf_content", "kf_pose"):
            self.totals[key] = self.totals.get(key, 0) + int(stats.get(key, 0))
        self.totals["assign_shift_px"] = self.totals.get("assign_shift_px", 0.0) + float(stats.get("assign_shift_px", 0.0))
        stats["surfels"] = self.size
        stats["keyframes"] = len(self.keyframes)
        stats["write_ms"] = 1000.0 * (time.perf_counter() - start)
        return stats

    def _spawn(
        self, frame, index: int, kf: int, cells: torch.Tensor, points: torch.Tensor | None = None,
        host: int | None = None, stats: dict | None = None,
    ) -> int:
        """New surfels at ``cells``. ``kf`` is -1 for a non-keyframe; ``host`` then tells same-frame surfels apart."""

        count = int(cells.numel())
        if count == 0:
            return 0
        cfg = self.cfg
        fx = float(frame["intr"][0])
        stride = cfg.stride
        uv = self.grid_uv[cells].clone()
        z = self._sample_depth(frame["depth"], uv).double()
        pooled = F.avg_pool2d(frame["rgb"][None].float(), stride)[0]
        cell_rows = cells // (self.width // stride)
        cell_cols = cells % (self.width // stride)
        color = pooled[:, cell_rows, cell_cols].T.round().clamp(0, 255)
        rad_scale = torch.ones(count, device=self.device)
        if cfg.edge_spawn == "split" and points is None:
            d_cells = frame["depth"].view(self.height // stride, stride, self.width // stride, stride)
            d_cells = d_cells.permute(0, 2, 1, 3).reshape(-1, stride * stride)[cells]
            low = torch.quantile(d_cells, 0.10, dim=1)
            high = torch.quantile(d_cells, 0.90, dim=1)
            is_edge = (low > 1e-4) & (high > cfg.edge_ratio * low)
            if bool(is_edge.any()):
                flat_pick = ~is_edge
                uv_flat, z_flat, col_flat = uv[flat_pick], z[flat_pick], color[flat_pick]
                scale_flat = torch.ones(int(flat_pick.sum()), device=self.device)
                ec = is_edge.nonzero().squeeze(1)
                sub_s = max(2, stride // 4)
                n_sub = stride // sub_s
                sub_d = d_cells[ec].view(-1, n_sub, sub_s, n_sub, sub_s).permute(0, 1, 3, 2, 4).reshape(-1, n_sub * n_sub, sub_s * sub_s)
                s_min = sub_d.amin(-1)
                s_max = sub_d.amax(-1)
                # Spawn fine sub-surfels on the foreground structure (within 1.25x of the cell's 15th percentile depth)
                # so we do not duplicate already-explained background inside the same 8x8 cell.
                s_ok = (s_min > 1e-4) & (s_max <= 1.20 * s_min) & (s_min <= 1.25 * low[ec, None])
                if bool(s_ok.any()):
                    ei, si = s_ok.nonzero(as_tuple=True)
                    sy, sx = si // n_sub, si % n_sub
                    u_sub = (cell_cols[ec[ei]] * stride + sx * sub_s + (sub_s - 1) * 0.5).float()
                    v_sub = (cell_rows[ec[ei]] * stride + sy * sub_s + (sub_s - 1) * 0.5).float()
                    uv_sub = torch.stack((u_sub, v_sub), -1)
                    z_sub = sub_d[ei, si].mean(-1).double()
                    rgb_cells = frame["rgb"].view(3, self.height // stride, stride, self.width // stride, stride)
                    rgb_cells = rgb_cells.permute(1, 3, 2, 4, 0).reshape(-1, stride, stride, 3)[cells[ec]]
                    rgb_sub = rgb_cells.view(-1, n_sub, sub_s, n_sub, sub_s, 3).permute(0, 1, 3, 2, 4, 5).reshape(-1, n_sub * n_sub, sub_s * sub_s, 3)
                    col_sub = rgb_sub[ei, si].float().mean(1).round().clamp(0, 255)
                    scale_sub = torch.full((uv_sub.shape[0],), 0.45, device=self.device)
                    uv = torch.cat((uv_flat, uv_sub), 0)
                    z = torch.cat((z_flat, z_sub), 0)
                    color = torch.cat((col_flat, col_sub), 0)
                    rad_scale = torch.cat((scale_flat, scale_sub), 0)
                    count = int(uv.shape[0])
        elif cfg.edge_spawn == "fg":
            d_cells = frame["depth"].view(self.height // stride, stride, self.width // stride, stride)
            d_cells = d_cells.permute(0, 2, 1, 3).reshape(-1, stride * stride)[cells]
            low = torch.quantile(d_cells, 0.15, dim=1)
            high = torch.quantile(d_cells, 0.85, dim=1)
            is_edge = (low > 1e-4) & (high > cfg.edge_ratio * low)
            if bool(is_edge.any()):
                ec = is_edge.nonzero().squeeze(1)
                sub_d = d_cells[ec]
                fg_mask = (sub_d > 1e-4) & (sub_d <= 1.15 * low[ec, None])
                has_fg = fg_mask.any(1)
                ec = ec[has_fg]
                if ec.numel():
                    sub_d = d_cells[ec]
                    fg_mask = fg_mask[has_fg]
                    fg_nan = torch.where(fg_mask, sub_d, torch.full_like(sub_d, float("nan")))
                    fg_z = torch.nanmedian(fg_nan, dim=1).values
                    best_k = torch.where(fg_mask, (sub_d - fg_z[:, None]).abs(), torch.full_like(sub_d, 1e9)).argmin(1)
                    dy, dx = best_k // stride, best_k % stride
                    u_fg = (cell_cols[ec] * stride + dx).float()
                    v_fg = (cell_rows[ec] * stride + dy).float()
                    uv[ec] = torch.stack((u_fg, v_fg), -1)
                    z[ec] = fg_z.double()
                    rgb_cells = frame["rgb"].view(3, self.height // stride, stride, self.width // stride, stride)
                    rgb_cells = rgb_cells.permute(1, 3, 2, 4, 0).reshape(-1, stride * stride, 3)[cells[ec]].float()
                    w_fg = fg_mask.float()[..., None]
                    color[ec] = (rgb_cells * w_fg).sum(1) / w_fg.sum(1).clamp_min(1.0)
                    color[ec] = color[ec].round().clamp(0, 255)
                    rad_scale[ec] = fg_mask.float().mean(1).sqrt().clamp(0.65, 1.0)
        origin, direction, norm = self._rays(uv, frame)
        t = z * norm
        pos = origin + t[:, None] * direction if points is None else points
        n_step = 1 if cfg.edge_spawn in ("fg", "split") else max(1, stride // 2)
        normals_cam = depth_normals(frame["depth"], frame["intr"], n_step)
        px = uv[:, 0].round().long().clamp(0, self.width - 1)
        py = uv[:, 1].round().long().clamp(0, self.height - 1)
        normal = normals_cam[py, px] @ frame["c2w"][:3, :3].T
        a, b = self._ray_terms(origin, direction, t, t, fx)
        radius = (0.75 * stride * z / fx).float() * rad_scale
        if cfg.association == "voxel":
            b = pos.double()
            radius = radius.clamp_min(0.7 * cfg.fusion_voxel)
        full = lambda value, dtype: torch.full((count,), value, dtype=dtype, device=self.device)
        views = {}
        if cfg.write_mode == "identity":
            k, p = cfg.views, cfg.patch_px
            rel = pos.float() - frame["c2w"][:3, 3]
            direction_n = rel / rel.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            views = {
                "view_dir": torch.zeros(count, k, 3, device=self.device),
                "view_px": torch.zeros(count, k, device=self.device),
                "view_ok": torch.zeros(count, k, dtype=torch.bool, device=self.device),
                "view_frame": torch.zeros(count, k, dtype=torch.long, device=self.device),
                "view_uv": torch.zeros(count, k, 2, device=self.device),
                "view_step": torch.zeros(count, k, device=self.device),
                "view_patch": torch.zeros(count, k, p, p, 3, dtype=torch.uint8, device=self.device),
            }
            center, step = self._align(uv, (radius * fx / z.float()) / ((p - 1) * 0.5))
            views["view_dir"][:, 0] = direction_n
            views["view_px"][:, 0] = (z / fx).float()
            views["view_ok"][:, 0] = True
            views["view_frame"][:, 0] = index
            views["view_uv"][:, 0] = center
            views["view_step"][:, 0] = step
            views["view_patch"][:, 0] = self._patches(frame, center, step)
        last_kf = full(kf, torch.long)
        last_kf_uv = uv
        if kf < 0 and cfg.spawn_bind_kf and self.keyframes and self.flow_fn is not None:
            kf_idx = len(self.keyframes) - 1
            kf_frame = self.frames[self.keyframes[kf_idx]]
            if kf_frame.get("rgb") is not None:
                flow, cov = self.flow_fn(frame["rgb"], kf_frame["rgb"])
                back_flow, back_cov = self.flow_fn(kf_frame["rgb"], frame["rgb"])
                if stats is not None:
                    stats["flows"] = stats.get("flows", 0) + 2
                kuv, score = sample_flow(flow, cov, uv)
                back, back_score = sample_flow(back_flow, back_cov, kuv)
                bind = (score > cfg.cov_min) & (back_score > cfg.cov_min) & ((back - uv).norm(dim=-1) <= 2.0)
                bind &= (kuv[:, 0] >= 0) & (kuv[:, 0] <= self.width - 1)
                bind &= (kuv[:, 1] >= 0) & (kuv[:, 1] <= self.height - 1)
                last_kf = torch.where(bind, full(kf_idx, torch.long), last_kf)
                last_kf_uv = torch.where(bind[:, None], kuv, last_kf_uv)
        self._append(
            **views,
            pos=pos.float(),
            A=a,
            b=b,
            nobs=full(1, torch.int32),
            normal=normal,
            radius=radius,
            color=color,
            host_o=origin,
            host_d=direction,
            host_kf=full(kf if host is None else host, torch.long),
            last_frame=full(index, torch.long),
            last_uv=uv,
            last_kf=last_kf,
            last_kf_uv=last_kf_uv,
            last_claim=full(False, torch.bool),
            kf_claim=full(False, torch.bool),
            alive=full(True, torch.bool),
            birth=full(index, torch.long),
            support=full(1, torch.int32),
            corr_hits=full(0, torch.int32),
            violate=full(0, torch.int32),
        )
        return count

    def _carve(self, frame, exempt: torch.Tensor | None = None) -> int:
        """Retire surfels that this frame sees through (free-space violation); ``exempt`` ids never count."""

        cfg = self.cfg
        ids, _kept, _total = self.frustum_ids(frame["c2w"], frame["intr"])
        if ids.numel() == 0:
            return 0
        fx, fy, cx, cy = (float(value) for value in frame["intr"])
        raw = frame["depth"]
        fused, _index = self._render_ids(frame["c2w"], frame["intr"], ids)
        both = (fused > 0) & (raw > 1e-4)
        if int(both.sum()) < 64:
            return 0
        observed = raw * torch.median(fused[both] / raw[both])
        filled = torch.where(raw > 1e-4, observed, torch.full_like(observed, 1e6))
        pool_k = 5 if cfg.edge_spawn == "split" else 3
        nearest = -F.max_pool2d(-filled[None, None], pool_k, stride=1, padding=pool_k // 2)[0, 0]
        cam = to_camera(self.pos[ids], frame["c2w"])
        z = cam[:, 2]
        zs = z.clamp_min(1e-3)
        u = fx * cam[:, 0] / zs + cx
        v = fy * cam[:, 1] / zs + cy
        inside = (z > 1e-3) & (u >= 0) & (u <= self.width - 1) & (v >= 0) & (v <= self.height - 1)
        inside &= (self.normal[ids] @ frame["c2w"][:3, :3] * cam).sum(-1) < 0
        px = u.round().long().clamp(0, self.width - 1)
        py = v.round().long().clamp(0, self.height - 1)
        near = nearest[py, px]
        agree = observed[py, px]
        valid = inside & (near < 1e5)
        through = valid & (near > zs * (1.0 + cfg.carve_rel))
        if exempt is not None and exempt.numel():
            through &= ~torch.isin(ids, exempt)
        consistent = valid & ((agree - zs).abs() < cfg.cover_depth * zs)
        self.violate[ids[through]] += 1
        self.support[ids[consistent]] += 1
        if cfg.edge_spawn == "split":
            self.violate[ids[consistent]] = 0
            deep_through = through & (near > zs * 1.5)
            dead = ids[(self.violate[ids] >= 2) & (deep_through | (self.violate[ids] > cfg.carve_support * self.support[ids]))]
        else:
            dead = ids[(self.violate[ids] >= 2) & (self.violate[ids] > cfg.carve_support * self.support[ids])]
        self.alive[dead] = False
        return int(dead.numel())

    def _build_index(self) -> None:
        if self._index_version == self.version:
            return
        ids = self.alive.nonzero().squeeze(1)
        cell = torch.floor(self.pos[ids] / self.cfg.voxel).long() + _VOXEL_BIAS
        key = (cell[:, 0] << 42) | (cell[:, 1] << 21) | cell[:, 2]
        order = torch.argsort(key)
        key = key[order]
        self._index_ids = ids[order]
        voxel_key, counts = torch.unique_consecutive(key, return_counts=True)
        self._index_start = torch.cumsum(counts, 0) - counts
        self._index_count = counts
        mask = (1 << 21) - 1
        coords = torch.stack(((voxel_key >> 42) & mask, (voxel_key >> 21) & mask, voxel_key & mask), -1)
        self._index_center = ((coords - _VOXEL_BIAS).float() + 0.5) * self.cfg.voxel
        self._index_version = self.version

    def frustum_ids(self, c2w: torch.Tensor, intr) -> tuple[torch.Tensor, int, int]:
        """Surfels in voxels that touch the frustum. Returns ids, voxels kept, voxels total."""

        self._build_index()
        total = int(self._index_center.shape[0])
        if total == 0:
            return torch.zeros(0, dtype=torch.long, device=self.device), 0, 0
        fx, fy, cx, cy = (float(value) for value in np.asarray(intr).reshape(-1)[:4])
        margin = 0.87 * self.cfg.voxel
        cam = to_camera(self._index_center, c2w)
        z = cam[:, 2]
        zs = z.clamp_min(0.05)
        pad_u = fx * margin / zs
        pad_v = fy * margin / zs
        u = fx * cam[:, 0] / zs + cx
        v = fy * cam[:, 1] / zs + cy
        keep = (z > -margin) & (u > -pad_u) & (u < self.width + pad_u) & (v > -pad_v) & (v < self.height + pad_v)
        keep |= cam.norm(dim=-1) < margin
        kept = keep.nonzero().squeeze(1)
        if kept.numel() == 0:
            return torch.zeros(0, dtype=torch.long, device=self.device), 0, total
        counts = self._index_count[kept]
        starts = torch.repeat_interleave(self._index_start[kept], counts)
        within = torch.arange(int(counts.sum()), device=self.device) - torch.repeat_interleave(
            torch.cumsum(counts, 0) - counts, counts
        )
        return self._index_ids[starts + within], int(kept.numel()), total

    def _keyframe_depth(self, frame_index: int) -> torch.Tensor:
        if self._kf_depth_version != self.version:
            self._kf_depth = {}
            self._kf_depth_version = self.version
        kf = frame_index
        if kf not in self._kf_depth:
            frame = self.frames[frame_index]
            ids, _kept, _total = self.frustum_ids(frame["c2w"], frame["intr"])
            fb = self.cfg.finer_bias if self.cfg.read_finer else 0.0
            fused, _index = self._render_ids(frame["c2w"], frame["intr"], ids, finer_bias=fb,
                                             disk_clamp=self.cfg.disk_clamp)
            fused = median_depth(fused)
            raw = frame["depth"]
            both = (fused > 0) & (raw > 1e-4)
            scale = torch.median(fused[both] / raw[both]) if both.any() else torch.tensor(1.0, device=self.device)
            self._kf_depth[kf] = torch.where(fused > 0, fused, raw * scale)
        return self._kf_depth[kf]

    @torch.no_grad()
    def prepare_read_anchor(self, c2w: np.ndarray, intr) -> dict:
        """Freeze surfel adjacencies that are seamless in a target chunk's first camera pose.

        The anchor uses only the camera and the already-written map.  It never reads target RGB or
        target depth.  ``recent`` support below means that both surfels were observed as one
        continuous layer in the final real write before this target chunk.
        """

        started = time.perf_counter()
        cfg = self.cfg
        c2w_t = torch.as_tensor(np.asarray(c2w, np.float32), device=self.device)
        intr_np = np.asarray(intr, np.float64).reshape(-1)[:4]
        fx, fy, cx, cy = (float(value) for value in intr_np)
        ids = self.alive.nonzero().squeeze(1)
        empty = torch.zeros(0, 2, dtype=torch.long, device=self.device)
        if ids.numel() < 2:
            self._read_anchor = {"pairs": empty}
            self.read_anchor_stats = {"pairs": 0, "recent_pairs": 0, "anchor_ms": 0.0}
            return dict(self.read_anchor_stats)

        fb = cfg.finer_bias if cfg.read_finer else 0.0
        anchor_depth, anchor_index = self._render_ids(
            c2w_t,
            intr_np,
            ids,
            finer_bias=fb,
            disk_clamp=cfg.disk_clamp,
            radius_scale=cfg.read_radius_scale,
            max_radius_px=cfg.read_max_radius_px,
        )
        pair_keys = []
        capacity = int(self.alive.shape[0]) + 1
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            shifted = torch.roll(anchor_index, shifts=(dy, dx), dims=(0, 1))
            valid = (anchor_index >= 0) & (shifted >= 0) & (anchor_index != shifted)
            if dy > 0:
                valid[:dy] = False
            if dx > 0:
                valid[:, :dx] = False
            elif dx < 0:
                valid[:, dx:] = False
            a = anchor_index[valid]
            b = shifted[valid]
            low = torch.minimum(a, b)
            high = torch.maximum(a, b)
            pair_keys.append(low * capacity + high)
        if not pair_keys:
            pairs = empty
        else:
            keys = torch.unique(torch.cat(pair_keys))
            pairs = torch.stack((keys // capacity, keys % capacity), -1)
        if pairs.numel() == 0:
            self._read_anchor = {"pairs": empty}
            self.read_anchor_stats = {
                "pairs": 0,
                "recent_pairs": 0,
                "anchor_ms": 1000.0 * (time.perf_counter() - started),
            }
            return dict(self.read_anchor_stats)

        pair_pos = self.pos[pairs]
        cam = to_camera(pair_pos.reshape(-1, 3), c2w_t).view(-1, 2, 3)
        z = cam[..., 2]
        safe_z = z.clamp_min(1e-3)
        uv = torch.stack((fx * cam[..., 0] / safe_z + cx, fy * cam[..., 1] / safe_z + cy), -1)
        radii = (self.radius[pairs] * fx / safe_z).clamp(0.75, float(cfg.max_radius_px))
        screen = (uv[:, 0] - uv[:, 1]).norm(dim=-1)
        gap = screen - radii.sum(-1)
        normals = self.normal[pairs]
        normal_cos = (normals[:, 0] * normals[:, 1]).sum(-1).abs()
        cam_normals = normals @ c2w_t[:3, :3]
        facing = (cam_normals * cam).sum(-1) < 0
        mid = uv.mean(1)
        mx = mid[:, 0].round().long().clamp(0, self.width - 1)
        my = mid[:, 1].round().long().clamp(0, self.height - 1)
        ref = anchor_depth[my, mx]
        mid_z = z.mean(-1)
        keep = (z > 1e-3).all(-1) & facing.all(-1)
        keep &= z.max(-1).values <= (1.0 + float(cfg.read_topology_depth_rel)) * z.min(-1).values
        keep &= normal_cos >= float(cfg.read_topology_normal)
        keep &= gap <= 1.0
        keep &= (ref > 1e-4) & ((ref - mid_z).abs() <= float(cfg.read_topology_depth_rel) * mid_z)
        pairs, uv, z, radii, screen, gap = (
            value[keep] for value in (pairs, uv, z, radii, screen, gap)
        )
        if pairs.numel() == 0:
            self._read_anchor = {"pairs": empty}
            self.read_anchor_stats = {
                "pairs": 0,
                "recent_pairs": 0,
                "anchor_ms": 1000.0 * (time.perf_counter() - started),
            }
            return dict(self.read_anchor_stats)

        # Select the newest common texture observation for the s0-only setting.
        if hasattr(self, "view_ok"):
            a, b = pairs[:, 0], pairs[:, 1]
            fa, fb = self.view_frame[a], self.view_frame[b]
            oka, okb = self.view_ok[a], self.view_ok[b]
            common = oka[:, :, None] & okb[:, None, :] & (fa[:, :, None] == fb[:, None, :]) & (fa[:, :, None] >= 0)
            score = torch.where(common, fa[:, :, None].expand_as(common), torch.full_like(common, -1, dtype=torch.long))
            flat_score = score.flatten(1)
            common_frame, common_at = flat_score.max(-1)
            slots = int(fa.shape[1])
            slot_a = common_at // slots
            slot_b = common_at % slots
            row = torch.arange(pairs.shape[0], device=self.device)
            common_uv_a = self.view_uv[a, slot_a]
            common_uv_b = self.view_uv[b, slot_b]
            common_uv = torch.stack((common_uv_a, common_uv_b), 1)
        else:
            common_frame = torch.full((pairs.shape[0],), -1, dtype=torch.long, device=self.device)
            common_uv = torch.zeros(pairs.shape[0], 2, 2, device=self.device)

        # Stronger setting: the final real write must observe both endpoints and the complete line
        # between them as one dense depth layer.
        recent_frame = len(self.frames) - 1
        recent_same = torch.zeros(pairs.shape[0], dtype=torch.bool, device=self.device)
        recent_uv = torch.zeros_like(common_uv)
        if recent_frame >= 0 and hasattr(self, "view_ok"):
            a, b = pairs[:, 0], pairs[:, 1]
            hit_a = self.view_ok[a] & (self.view_frame[a] == recent_frame)
            hit_b = self.view_ok[b] & (self.view_frame[b] == recent_frame)
            has_a, has_b = hit_a.any(-1), hit_b.any(-1)
            at_a, at_b = hit_a.float().argmax(-1), hit_b.float().argmax(-1)
            row = torch.arange(pairs.shape[0], device=self.device)
            recent_uv[:, 0] = self.view_uv[a, at_a]
            recent_uv[:, 1] = self.view_uv[b, at_b]
            line_t = torch.linspace(0.0, 1.0, 7, device=self.device).view(1, 7, 1)
            line_uv = recent_uv[:, 0:1] * (1.0 - line_t) + recent_uv[:, 1:2] * line_t
            px = line_uv[..., 0].round().long().clamp(0, self.width - 1)
            py = line_uv[..., 1].round().long().clamp(0, self.height - 1)
            values = self.frames[recent_frame]["depth"][py, px]
            low, high = values.min(-1).values, values.max(-1).values
            recent_same = has_a & has_b & (low > 1e-4)
            recent_same &= high <= low * (1.0 + float(cfg.read_topology_depth_rel))
            recent_same &= (recent_uv[:, 0] - recent_uv[:, 1]).norm(dim=-1) < 3.0 * float(cfg.stride)

        self._read_anchor = {
            "pairs": pairs,
            "anchor_uv": uv,
            "anchor_z": z,
            "anchor_radii": radii,
            "anchor_screen": screen,
            "anchor_gap": gap,
            "common_frame": common_frame,
            "common_uv": common_uv,
            "recent_frame": recent_frame,
            "recent_same": recent_same,
            "recent_uv": recent_uv,
        }
        torch.cuda.synchronize(self.device) if self.device.type == "cuda" else None
        self.read_anchor_stats = {
            "pairs": int(pairs.shape[0]),
            "recent_pairs": int(recent_same.sum()),
            "anchor_ms": 1000.0 * (time.perf_counter() - started),
        }
        return dict(self.read_anchor_stats)

    def _paint_anchor_surfaces(
        self,
        c2w: torch.Tensor,
        intr,
        depth: torch.Tensor,
        rgb: torch.Tensor,
        covered: torch.Tensor,
        *,
        require_recent: bool,
    ):
        """Interpolate only anchor-seamless pairs whose footprints open in this query."""

        data = self._read_anchor
        none = torch.zeros_like(covered)
        if not data or data["pairs"].numel() == 0:
            return rgb, covered, none
        select = data["recent_same"] if require_recent else torch.ones(
            data["pairs"].shape[0], dtype=torch.bool, device=self.device
        )
        if not bool(select.any()):
            return rgb, covered, none
        pairs = data["pairs"][select]
        anchor_gap = data["anchor_gap"][select]
        anchor_screen = data["anchor_screen"][select]
        if require_recent:
            source_frame = torch.full_like(anchor_gap, int(data["recent_frame"]), dtype=torch.long)
            source_uv = data["recent_uv"][select]
        else:
            source_frame = data["common_frame"][select]
            source_uv = data["common_uv"][select]

        cfg = self.cfg
        height, width = self.height, self.width
        fx, fy, cx, cy = (float(value) for value in np.asarray(intr).reshape(-1)[:4])
        cam = to_camera(self.pos[pairs.reshape(-1)], c2w).view(-1, 2, 3)
        z = cam[..., 2]
        safe_z = z.clamp_min(1e-3)
        uv = torch.stack((fx * cam[..., 0] / safe_z + cx, fy * cam[..., 1] / safe_z + cy), -1)
        radii = (self.radius[pairs] * fx / safe_z).clamp(0.75, float(cfg.max_radius_px))
        screen = (uv[:, 0] - uv[:, 1]).norm(dim=-1)
        query_gap = screen - radii.sum(-1)
        normals = self.normal[pairs]
        cam_normals = normals @ c2w[:3, :3]
        facing = (cam_normals * cam).sum(-1) < 0
        keep = (z > 1e-3).all(-1) & facing.all(-1)
        keep &= z.max(-1).values <= 1.25 * z.min(-1).values
        keep &= screen <= float(cfg.read_topology_max_px)
        keep &= screen <= float(cfg.read_topology_stretch) * anchor_screen.clamp_min(1.0)
        keep &= query_gap > torch.maximum(anchor_gap + 0.75, torch.full_like(query_gap, 0.5))
        if not bool(keep.any()):
            return rgb, covered, none
        pairs, source_frame, source_uv = pairs[keep], source_frame[keep], source_uv[keep]
        uv, z, radii, screen = uv[keep], z[keep], radii[keep], screen[keep]

        count, along, across = int(pairs.shape[0]), 49, 17
        t0 = (radii[:, 0] / screen.clamp_min(1.0)).clamp(0.0, 0.45)
        t1 = (1.0 - radii[:, 1] / screen.clamp_min(1.0)).clamp(0.55, 1.0)
        mix = torch.linspace(0, 1, along, device=self.device).view(1, along)
        tee = t0[:, None] * (1.0 - mix) + t1[:, None] * mix
        half = torch.minimum(radii.min(-1).values * 0.70 + 1.5, torch.full_like(screen, 12.0))
        across_t = torch.linspace(-1, 1, across, device=self.device).view(1, 1, across)
        du, dv = uv[:, 1, 0] - uv[:, 0, 0], uv[:, 1, 1] - uv[:, 0, 1]
        direction = torch.hypot(du, dv).clamp_min(1e-3)
        normal_x, normal_y = -dv / direction, du / direction
        sample_u = uv[:, 0, 0, None, None] + du[:, None, None] * tee[:, :, None]
        sample_v = uv[:, 0, 1, None, None] + dv[:, None, None] * tee[:, :, None]
        sample_u = sample_u + normal_x[:, None, None] * across_t * half[:, None, None]
        sample_v = sample_v + normal_y[:, None, None] * across_t * half[:, None, None]
        sample_z = (z[:, 0, None] * (1.0 - tee) + z[:, 1, None] * tee)[:, :, None].expand(count, along, across)
        colors = torch.zeros(count, along, across, 3, device=self.device)
        fallback = self.color[pairs[:, 0]].float()[:, None, :] * (1.0 - tee[:, :, None])
        fallback += self.color[pairs[:, 1]].float()[:, None, :] * tee[:, :, None]
        colors[:] = fallback[:, :, None, :]
        for frame_index in torch.unique(source_frame[source_frame >= 0]).tolist():
            pick = source_frame == frame_index
            image = self.frames[int(frame_index)].get("rgb")
            if image is None:
                image = self.frames[int(frame_index)].get("patch_rgb")
            if image is None:
                continue
            source_u = source_uv[pick, 0, 0, None] * (1.0 - tee[pick]) + source_uv[pick, 1, 0, None] * tee[pick]
            source_v = source_uv[pick, 0, 1, None] * (1.0 - tee[pick]) + source_uv[pick, 1, 1, None] * tee[pick]
            grid = torch.stack(
                (2.0 * source_u / (width - 1) - 1.0, 2.0 * source_v / (height - 1) - 1.0), -1
            ).reshape(1, 1, -1, 2)
            sampled = F.grid_sample(
                image.float()[None], grid, mode="bilinear", align_corners=True
            )[0, :, 0].T.reshape(int(pick.sum()), along, 3)
            colors[pick] = sampled[:, :, None, :].expand(-1, -1, across, -1)

        px, py = sample_u.round().long(), sample_v.round().long()
        valid = (px >= 0) & (px < width) & (py >= 0) & (py < height) & (sample_z > 1e-3)
        flat, zz, cc = (py * width + px)[valid], sample_z[valid], colors[valid]
        if flat.numel() == 0:
            return rgb, covered, none
        order = torch.argsort(zz, descending=True)
        zbuf = torch.full((height * width,), float("inf"), device=self.device)
        zbuf.scatter_reduce_(0, flat, zz, reduce="amin")
        painted = torch.zeros(height * width, 3, device=self.device)
        painted[flat[order]] = cc[order]
        bridge_z = zbuf.view(height, width)
        bridge_rgb = painted.view(height, width, 3)
        hit = torch.isfinite(bridge_z) & (bridge_z < 1e8)
        far = (depth <= 0) | (depth > bridge_z * (1.0 + float(cfg.read_disocclusion_far_rel)))
        closer = (depth > 1e-4) & (depth < bridge_z * (1.0 - float(cfg.read_topology_depth_rel)))
        write = hit & (~covered | far) & ~closer
        out_rgb = rgb.clone()
        out_rgb[write] = bridge_rgb[write]
        return out_rgb, covered | write, write

    @torch.no_grad()
    def prepare_read_mesh_anchor(self, c2w: np.ndarray, intr) -> dict:
        """Freeze the visible s0 surface as small screen-space triangles.

        This deliberately differs from :meth:`prepare_read_anchor`: vertices are dense samples of
        the rendered s0 surface, including multiple samples owned by one surfel.  Consequently a
        continuous thin or curved surface does not depend on a complete graph of surfel centres.
        No target RGB or target depth is used.
        """

        started = time.perf_counter()
        cfg = self.cfg
        step = max(1, int(cfg.read_anchor_mesh_step))
        c2w_t = torch.as_tensor(np.asarray(c2w, np.float32), device=self.device)
        intr_np = np.asarray(intr, np.float64).reshape(-1)[:4]
        fx, fy, cx, cy = (float(value) for value in intr_np)
        ids = self.alive.nonzero().squeeze(1)
        empty_world = torch.zeros(0, 3, 3, dtype=torch.float32, device=self.device)
        if ids.numel() == 0:
            self._read_mesh_anchor = {"world": empty_world}
            self.read_anchor_stats = {"triangles": 0, "recent_triangles": 0, "anchor_ms": 0.0}
            return dict(self.read_anchor_stats)

        fb = cfg.finer_bias if cfg.read_finer else 0.0
        anchor_depth, anchor_index = self._render_ids(
            c2w_t,
            intr_np,
            ids,
            finer_bias=fb,
            disk_clamp=cfg.disk_clamp,
            radius_scale=cfg.read_radius_scale,
            max_radius_px=cfg.read_max_radius_px,
        )
        ys = torch.arange(0, self.height, step, device=self.device)
        xs = torch.arange(0, self.width, step, device=self.device)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        grid_depth = anchor_depth[gy, gx]
        grid_sid = anchor_index[gy, gx]
        safe_depth = grid_depth.clamp_min(1e-3)
        grid_cam = torch.stack(
            ((gx.float() - cx) / fx * safe_depth, (gy.float() - cy) / fy * safe_depth, safe_depth), -1
        )
        grid_world = grid_cam @ c2w_t[:3, :3].T + c2w_t[:3, 3]
        grid_uv = torch.stack((gx.float(), gy.float()), -1)

        gh, gw = grid_depth.shape
        cells = torch.arange(gh * gw, device=self.device).view(gh, gw)
        tl = cells[:-1, :-1].reshape(-1)
        tr = cells[:-1, 1:].reshape(-1)
        bl = cells[1:, :-1].reshape(-1)
        br = cells[1:, 1:].reshape(-1)
        triangles = torch.cat((torch.stack((tl, tr, bl), -1), torch.stack((tr, br, bl), -1)), 0)
        flat_depth = grid_depth.reshape(-1)
        flat_sid = grid_sid.reshape(-1)
        tri_depth = flat_depth[triangles]
        tri_sid = flat_sid[triangles]
        valid = (tri_depth > 1e-4).all(-1) & (tri_sid >= 0).all(-1)
        valid &= tri_depth.max(-1).values <= (1.0 + float(cfg.read_topology_depth_rel)) * tri_depth.min(-1).values
        if not bool(valid.any()):
            self._read_mesh_anchor = {"world": empty_world}
            self.read_anchor_stats = {"triangles": 0, "recent_triangles": 0, "anchor_ms": 0.0}
            return dict(self.read_anchor_stats)

        triangles = triangles[valid]
        tri_sid = tri_sid[valid]
        tri_world = grid_world.reshape(-1, 3)[triangles]
        tri_uv = grid_uv.reshape(-1, 2)[triangles]
        normals = self.normal[tri_sid]
        normal_cos = torch.stack(
            (
                (normals[:, 0] * normals[:, 1]).sum(-1).abs(),
                (normals[:, 1] * normals[:, 2]).sum(-1).abs(),
                (normals[:, 2] * normals[:, 0]).sum(-1).abs(),
            ),
            -1,
        )
        keep = normal_cos.min(-1).values >= float(cfg.read_anchor_mesh_normal)
        area2 = (
            (tri_uv[:, 1, 0] - tri_uv[:, 0, 0]) * (tri_uv[:, 2, 1] - tri_uv[:, 0, 1])
            - (tri_uv[:, 1, 1] - tri_uv[:, 0, 1]) * (tri_uv[:, 2, 0] - tri_uv[:, 0, 0])
        )
        keep &= area2.abs() >= 0.5
        tri_world, tri_uv, tri_sid, normals = (
            value[keep] for value in (tri_world, tri_uv, tri_sid, normals)
        )
        if tri_world.numel() == 0:
            self._read_mesh_anchor = {"world": empty_world}
            self.read_anchor_stats = {"triangles": 0, "recent_triangles": 0, "anchor_ms": 0.0}
            return dict(self.read_anchor_stats)

        anchor_edges = torch.stack(
            (
                (tri_uv[:, 0] - tri_uv[:, 1]).norm(dim=-1),
                (tri_uv[:, 1] - tri_uv[:, 2]).norm(dim=-1),
                (tri_uv[:, 2] - tri_uv[:, 0]).norm(dim=-1),
            ),
            -1,
        )
        colors = self.color[tri_sid].float()
        recent_colors = colors.clone()
        recent_same = torch.zeros(tri_world.shape[0], dtype=torch.bool, device=self.device)
        recent_frame = len(self.frames) - 1
        if recent_frame >= 0:
            frame = self.frames[recent_frame]
            pose = frame["c2w"]
            rfx, rfy, rcx, rcy = (float(value) for value in frame["intr"])
            recent_cam = to_camera(tri_world.reshape(-1, 3), pose).view(-1, 3, 3)
            rz = recent_cam[..., 2]
            safe_rz = rz.clamp_min(1e-3)
            recent_uv = torch.stack(
                (rfx * recent_cam[..., 0] / safe_rz + rcx, rfy * recent_cam[..., 1] / safe_rz + rcy), -1
            )
            inside = (rz > 1e-3) & (recent_uv[..., 0] >= 0) & (recent_uv[..., 0] <= self.width - 1)
            inside &= (recent_uv[..., 1] >= 0) & (recent_uv[..., 1] <= self.height - 1)
            px = recent_uv[..., 0].round().long().clamp(0, self.width - 1)
            py = recent_uv[..., 1].round().long().clamp(0, self.height - 1)
            ref = frame["depth"][py, px]
            agree = (ref > 1e-4) & ((ref - rz).abs() <= float(cfg.read_topology_depth_rel) * rz)
            recent_same = inside.all(-1) & agree.all(-1)
            recent_same &= ref.max(-1).values <= (1.0 + float(cfg.read_topology_depth_rel)) * ref.min(-1).values
            image = frame.get("rgb")
            if image is not None:
                tex_grid = torch.stack(
                    (2.0 * recent_uv[..., 0] / (self.width - 1) - 1.0,
                     2.0 * recent_uv[..., 1] / (self.height - 1) - 1.0), -1
                ).view(1, 1, -1, 2)
                sampled = F.grid_sample(
                    image.float()[None], tex_grid, mode="bilinear", padding_mode="border", align_corners=True
                )[0, :, 0].T.view(-1, 3, 3)
                recent_colors[recent_same] = sampled[recent_same]

        self._read_mesh_anchor = {
            "world": tri_world,
            "normals": normals,
            "anchor_uv": tri_uv,
            "anchor_edges": anchor_edges,
            "colors": colors,
            "recent_colors": recent_colors,
            "recent_same": recent_same,
        }
        torch.cuda.synchronize(self.device) if self.device.type == "cuda" else None
        self.read_anchor_stats = {
            "triangles": int(tri_world.shape[0]),
            "recent_triangles": int(recent_same.sum()),
            "anchor_ms": 1000.0 * (time.perf_counter() - started),
            "mesh_step": step,
        }
        return dict(self.read_anchor_stats)

    def _paint_anchor_mesh(
        self,
        c2w: torch.Tensor,
        intr,
        depth: torch.Tensor,
        rgb: torch.Tensor,
        covered: torch.Tensor,
        *,
        require_recent: bool,
    ):
        """Project and rasterize the dense s0 micro-mesh over legacy holes and far leaks."""

        data = self._read_mesh_anchor
        none = torch.zeros_like(covered)
        if not data or data["world"].numel() == 0:
            return rgb, covered, none, depth
        select = data["recent_same"] if require_recent else torch.ones(
            data["world"].shape[0], dtype=torch.bool, device=self.device
        )
        if not bool(select.any()):
            return rgb, covered, none, depth
        world = data["world"][select]
        normals = data["normals"][select]
        anchor_uv = data["anchor_uv"][select]
        anchor_edges = data["anchor_edges"][select]
        colors = (data["recent_colors"] if require_recent else data["colors"])[select]

        cfg = self.cfg
        height, width = self.height, self.width
        fx, fy, cx, cy = (float(value) for value in np.asarray(intr).reshape(-1)[:4])
        cam = to_camera(world.reshape(-1, 3), c2w).view(-1, 3, 3)
        z = cam[..., 2]
        safe_z = z.clamp_min(1e-3)
        uv = torch.stack((fx * cam[..., 0] / safe_z + cx, fy * cam[..., 1] / safe_z + cy), -1)
        edges = torch.stack(
            (
                (uv[:, 0] - uv[:, 1]).norm(dim=-1),
                (uv[:, 1] - uv[:, 2]).norm(dim=-1),
                (uv[:, 2] - uv[:, 0]).norm(dim=-1),
            ),
            -1,
        )
        cam_normals = normals @ c2w[:3, :3]
        facing = (cam_normals * cam).sum(-1) < 0
        keep = (z > 1e-3).all(-1) & (facing.sum(-1) >= 2)
        keep &= edges.max(-1).values <= float(cfg.read_topology_max_px)
        keep &= edges.max(-1).values <= float(cfg.read_topology_stretch) * anchor_edges.max(-1).values
        anchor_area = (
            (anchor_uv[:, 1, 0] - anchor_uv[:, 0, 0]) * (anchor_uv[:, 2, 1] - anchor_uv[:, 0, 1])
            - (anchor_uv[:, 1, 1] - anchor_uv[:, 0, 1]) * (anchor_uv[:, 2, 0] - anchor_uv[:, 0, 0])
        )
        area = (
            (uv[:, 1, 0] - uv[:, 0, 0]) * (uv[:, 2, 1] - uv[:, 0, 1])
            - (uv[:, 1, 1] - uv[:, 0, 1]) * (uv[:, 2, 0] - uv[:, 0, 0])
        )
        keep &= (area * anchor_area > 0) & (area.abs() >= 0.25)
        if not bool(keep.any()):
            return rgb, covered, none, depth
        uv, z, colors = uv[keep], z[keep], colors[keep]

        surface_depth = torch.full((height * width,), float("inf"), device=self.device)
        surface_rgb = torch.zeros(height * width, 3, device=self.device)
        span_x = uv[..., 0].max(-1).values - uv[..., 0].min(-1).values
        span_y = uv[..., 1].max(-1).values - uv[..., 1].min(-1).values
        side = int(torch.maximum(span_x, span_y).max().ceil().item()) + 2
        side = max(3, min(side, int(np.ceil(float(cfg.read_topology_max_px))) + 2))
        batch = max(256, min(4096, 262_144 // (side * side)))
        axis = torch.arange(side, device=self.device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(axis, axis, indexing="ij")
        for start in range(0, uv.shape[0], batch):
            stop = min(start + batch, uv.shape[0])
            tuv, tz, tcolor = uv[start:stop], z[start:stop], colors[start:stop]
            x0 = tuv[..., 0].min(-1).values.floor().clamp(0, width - 1)
            y0 = tuv[..., 1].min(-1).values.floor().clamp(0, height - 1)
            x1 = tuv[..., 0].max(-1).values.ceil().clamp(0, width - 1)
            y1 = tuv[..., 1].max(-1).values.ceil().clamp(0, height - 1)
            x = x0[:, None, None] + grid_x
            y = y0[:, None, None] + grid_y
            ax, ay = tuv[:, 0, 0, None, None], tuv[:, 0, 1, None, None]
            bx, by = tuv[:, 1, 0, None, None], tuv[:, 1, 1, None, None]
            cx_, cy_ = tuv[:, 2, 0, None, None], tuv[:, 2, 1, None, None]
            denom = (by - cy_) * (ax - cx_) + (cx_ - bx) * (ay - cy_)
            w0 = ((by - cy_) * (x - cx_) + (cx_ - bx) * (y - cy_)) / denom
            w1 = ((cy_ - ay) * (x - cx_) + (ax - cx_) * (y - cy_)) / denom
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            inside &= (x <= x1[:, None, None]) & (y <= y1[:, None, None])
            if not bool(inside.any()):
                continue
            inv_z = w0 / tz[:, 0, None, None] + w1 / tz[:, 1, None, None] + w2 / tz[:, 2, None, None]
            sample_z = 1.0 / inv_z.clamp_min(1e-6)
            sample_color = (
                w0[..., None] * tcolor[:, 0, None, None]
                + w1[..., None] * tcolor[:, 1, None, None]
                + w2[..., None] * tcolor[:, 2, None, None]
            )
            px, py = x.round().long(), y.round().long()
            flat = (py * width + px)[inside]
            zz = sample_z[inside]
            cc = sample_color[inside]
            local_depth = torch.full((height * width,), float("inf"), device=self.device)
            local_depth.scatter_reduce_(0, flat, zz, reduce="amin")
            order = torch.argsort(zz, descending=True)
            local_rgb = torch.zeros(height * width, 3, device=self.device)
            local_rgb[flat[order]] = cc[order]
            better = local_depth < surface_depth
            surface_depth[better] = local_depth[better]
            surface_rgb[better] = local_rgb[better]

        surface_depth = surface_depth.view(height, width)
        surface_rgb = surface_rgb.view(height, width, 3)
        hit = torch.isfinite(surface_depth) & (surface_depth < 1e8)
        far = (depth <= 0) | (depth > surface_depth * (1.0 + float(cfg.read_disocclusion_far_rel)))
        closer = (depth > 1e-4) & (depth < surface_depth * (1.0 - float(cfg.read_topology_depth_rel)))
        write = hit & (~covered | far) & ~closer
        out_rgb = rgb.clone()
        out_depth = depth.clone()
        out_rgb[write] = surface_rgb[write]
        out_depth[write] = surface_depth[write]
        return out_rgb, covered | write, write, out_depth

    def _paint_topology_ribbons(self, c2w: torch.Tensor, intr, depth: torch.Tensor, rgb: torch.Tensor, covered: torch.Tensor):
        """Fill gaps between birth-adjacent surfels that stretched apart in this view.

        Color comes from the birth frame at the interpolated source pixel. Pixels that already
        show a closer surface are left unchanged, so legacy coverage outside the ribbon stays put.
        """

        cfg = self.cfg
        height, width = self.height, self.width
        none = torch.zeros_like(covered)
        ids = self.alive.nonzero().squeeze(1)
        if ids.numel() < 2:
            return rgb, covered, none
        # Identity surfels retain several observations.  Continuity in *any* common observation
        # is stronger (and much less brittle after merge/claim) than requiring the two surfels to
        # have been born in the same frame.  Fall back to birth topology for non-identity maps.
        if hasattr(self, "view_ok") and self.view_ok.ndim == 2 and self.view_ok.shape[0] == self.alive.shape[0]:
            observed = self.view_ok & self.alive[:, None] & (self.view_frame >= 0)
            obs_ids, obs_slots = observed.nonzero(as_tuple=True)
            source_uv = self.view_uv[obs_ids, obs_slots]
            birth = self.view_frame[obs_ids, obs_slots]
            ids = obs_ids
        else:
            source_uv = self._birth_uv(ids)
            birth = self.birth[ids]
        stride = float(cfg.stride)
        cell = torch.round(source_uv / stride)
        cell_dist = (source_uv - cell * stride).norm(dim=-1)
        cell_i = cell.long()
        cell_x = cell_i[:, 0] + 100
        cell_y = cell_i[:, 1] + 100
        key = birth * 1_000_003 + cell_y * 1_000 + cell_x
        order = torch.argsort(key.float() * 10_000 + cell_dist)
        key_s = key[order]
        keep = torch.ones(key_s.shape[0], dtype=torch.bool, device=self.device)
        keep[1:] = key_s[1:] != key_s[:-1]
        chosen = order[keep]
        ids_u = ids[chosen]
        uv_u = source_uv[chosen]
        birth_u = birth[chosen]
        cell_x = cell_x[chosen]
        cell_y = cell_y[chosen]
        key_u = key_s[keep]
        left, right = [], []
        # One missing grid sample is common after merge/claim.  Two-cell links are still safe when
        # the dense source depth at both endpoints and the midpoint confirms one continuous layer.
        for dx, dy in (
            (1, 0), (0, 1), (1, 1), (1, -1),
            (2, 0), (0, 2), (2, 1), (1, 2), (2, -1), (1, -2), (2, 2), (2, -2),
        ):
            neighbor = birth_u * 1_000_003 + (cell_y + dy) * 1_000 + (cell_x + dx)
            found = torch.searchsorted(key_u, neighbor).clamp(max=key_u.shape[0] - 1)
            hit = (key_u[found] == neighbor) & (cell_x + dx >= 0) & (cell_y + dy >= 0)
            if not bool(hit.any()):
                continue
            left.append(hit.nonzero().squeeze(1))
            right.append(found[hit])
        if not left:
            return rgb, covered, none
        left = torch.cat(left)
        right = torch.cat(right)
        first, second = ids_u[left], ids_u[right]
        uv_a, uv_b = uv_u[left], uv_u[right]
        birth_a = birth_u[left]
        source_dist = (uv_a - uv_b).norm(dim=-1)
        ok = (source_dist > 0.5 * stride) & (source_dist < 3.0 * stride)
        ok = ok & ((self.normal[first] * self.normal[second]).sum(-1).abs() >= float(cfg.read_topology_normal))
        rel = float(cfg.read_topology_depth_rel)
        for frame_index in torch.unique(birth_a).tolist():
            pick = birth_a == frame_index
            if not bool(pick.any()):
                continue
            frame_depth = self.frames[int(frame_index)].get("depth")
            if frame_depth is None:
                ok[pick] = False
                continue

            def at(points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                inside = (
                    (points[:, 0] >= 0) & (points[:, 0] <= width - 1) & (points[:, 1] >= 0) & (points[:, 1] <= height - 1)
                )
                x = points[:, 0].round().long().clamp(0, width - 1)
                y = points[:, 1].round().long().clamp(0, height - 1)
                return frame_depth[y, x], inside

            depth_a, inside_a = at(uv_a[pick])
            depth_b, inside_b = at(uv_b[pick])
            depth_m, inside_m = at(0.5 * (uv_a[pick] + uv_b[pick]))
            near = torch.minimum(depth_a, depth_b)
            far = torch.maximum(depth_a, depth_b)
            same = inside_a & inside_b & inside_m & (near > 1e-4)
            same = same & (far <= near * (1.0 + rel)) & (depth_m > 1e-4)
            same = same & (depth_m <= near * (1.0 + rel)) & (depth_m >= near / (1.0 + rel))
            ok[pick] = ok[pick] & same
        if not bool(ok.any()):
            return rgb, covered, none
        first, second = first[ok], second[ok]
        uv_a, uv_b = uv_a[ok], uv_b[ok]
        birth_a = birth_a[ok]
        source_dist = source_dist[ok]
        fx, fy, cx, cy = (float(value) for value in np.asarray(intr).reshape(-1)[:4])
        cam_a = to_camera(self.pos[first], c2w)
        cam_b = to_camera(self.pos[second], c2w)
        z_a = cam_a[:, 2]
        z_b = cam_b[:, 2]
        z_safe_a = z_a.clamp_min(1e-3)
        z_safe_b = z_b.clamp_min(1e-3)
        u_a = fx * cam_a[:, 0] / z_safe_a + cx
        v_a = fy * cam_a[:, 1] / z_safe_a + cy
        u_b = fx * cam_b[:, 0] / z_safe_b + cx
        v_b = fy * cam_b[:, 1] / z_safe_b + cy
        radius_a = (self.radius[first] * fx / z_safe_a).clamp(0.75, float(cfg.max_radius_px))
        radius_b = (self.radius[second] * fx / z_safe_b).clamp(0.75, float(cfg.max_radius_px))
        screen = torch.hypot(u_a - u_b, v_a - v_b)
        facing_a = (self.normal[first] @ c2w[:3, :3] * cam_a).sum(-1) < 0
        facing_b = (self.normal[second] @ c2w[:3, :3] * cam_b).sum(-1) < 0
        same_layer = torch.maximum(z_a, z_b) <= 1.25 * torch.minimum(z_a, z_b)
        keep = (z_a > 1e-3) & (z_b > 1e-3) & facing_a & facing_b & same_layer
        keep = keep & (screen > 0.85 * (radius_a + radius_b)) & (screen <= float(cfg.read_topology_max_px))
        keep = keep & (screen <= float(cfg.read_topology_stretch) * source_dist)
        if not bool(keep.any()):
            return rgb, covered, none
        u_a, v_a, u_b, v_b = u_a[keep], v_a[keep], u_b[keep], v_b[keep]
        z_a, z_b = z_a[keep], z_b[keep]
        radius_a, radius_b = radius_a[keep], radius_b[keep]
        uv_a, uv_b = uv_a[keep], uv_b[keep]
        birth_a = birth_a[keep]
        screen = screen[keep]
        count, along, across = int(u_a.shape[0]), 16, 7
        t0 = (radius_a / screen.clamp_min(1.0)).clamp(0.0, 0.45)
        t1 = (1.0 - radius_b / screen.clamp_min(1.0)).clamp(0.55, 1.0)
        mix = torch.linspace(0, 1, along, device=self.device).view(1, along)
        tee = t0[:, None] * (1.0 - mix) + t1[:, None] * mix
        half = torch.minimum(torch.minimum(radius_a, radius_b) * 0.70 + 1.5, torch.full_like(radius_a, 12.0))
        across_t = torch.linspace(-1, 1, across, device=self.device).view(1, 1, across)
        direction = torch.hypot(u_b - u_a, v_b - v_a).clamp_min(1e-3)
        normal_x = -(v_b - v_a) / direction
        normal_y = (u_b - u_a) / direction
        sample_u = u_a[:, None, None] + (u_b - u_a)[:, None, None] * tee[:, :, None]
        sample_v = v_a[:, None, None] + (v_b - v_a)[:, None, None] * tee[:, :, None]
        sample_u = sample_u + normal_x[:, None, None] * across_t * half[:, None, None]
        sample_v = sample_v + normal_y[:, None, None] * across_t * half[:, None, None]
        sample_z = (z_a[:, None] * (1.0 - tee) + z_b[:, None] * tee)[:, :, None].expand(count, along, across)
        source_u = uv_a[:, 0:1] * (1.0 - tee) + uv_b[:, 0:1] * tee
        source_v = uv_a[:, 1:2] * (1.0 - tee) + uv_b[:, 1:2] * tee
        color = torch.zeros(count, along, across, 3, device=self.device)
        for frame_index in torch.unique(birth_a).tolist():
            pick = birth_a == frame_index
            if not bool(pick.any()):
                continue
            frame = self.frames[int(frame_index)]
            image = frame.get("rgb")
            if image is None:
                image = frame.get("patch_rgb")
            taken = int(pick.sum())
            if image is None:
                mix = tee[pick][:, :, None]
                mixed = self.color[first[keep][pick]].float()[:, None, :] * (1.0 - mix) + self.color[second[keep][pick]].float()[:, None, :] * mix
                color[pick] = mixed[:, :, None, :].repeat(1, 1, across, 1)
                continue
            grid_u = 2.0 * source_u[pick] / (width - 1) - 1.0
            grid_v = 2.0 * source_v[pick] / (height - 1) - 1.0
            grid = torch.stack((grid_u, grid_v), -1).reshape(1, 1, -1, 2)
            sampled = F.grid_sample(image.float()[None], grid, mode="bilinear", align_corners=True)[0, :, 0]
            sampled = sampled.T.reshape(taken, along, 3)
            missing = sampled.sum(-1) <= 0
            if bool(missing.any()):
                mix = tee[pick][:, :, None]
                mixed = self.color[first[keep][pick]].float()[:, None, :] * (1.0 - mix) + self.color[second[keep][pick]].float()[:, None, :] * mix
                sampled = torch.where(missing[:, :, None], mixed, sampled)
            color[pick] = sampled[:, :, None, :].repeat(1, 1, across, 1)
        px = sample_u.round().long()
        py = sample_v.round().long()
        valid = (px >= 0) & (px < width) & (py >= 0) & (py < height) & (sample_z > 1e-3)
        flat = (py * width + px)[valid]
        zz = sample_z[valid]
        cc = color[valid]
        if flat.numel() == 0:
            return rgb, covered, none
        order = torch.argsort(zz, descending=True)
        zbuf = torch.full((height * width,), float("inf"), device=self.device)
        zbuf.scatter_reduce_(0, flat, zz, reduce="amin")
        painted = torch.zeros(height * width, 3, device=self.device)
        painted[flat[order]] = cc[order]
        ribbon_z = zbuf.view(height, width)
        ribbon_rgb = painted.view(height, width, 3)
        hit = torch.isfinite(ribbon_z) & (ribbon_z < 1e8)
        legacy = depth
        hole = ~covered
        far = (legacy <= 0) | (legacy > ribbon_z * (1.0 + float(cfg.read_disocclusion_far_rel)))
        closer = (legacy > 1e-4) & (legacy < ribbon_z * (1.0 - rel))
        write = hit & (hole | far) & ~closer
        rgb = rgb.clone()
        rgb[write] = ribbon_rgb[write]
        return rgb, covered | write, write

    def _paint_topology_surfaces(
        self,
        c2w: torch.Tensor,
        intr,
        depth: torch.Tensor,
        rgb: torch.Tensor,
        covered: torch.Tensor,
    ):
        """Rasterize source-continuous birth-frame cells over target-view holes/far leaks.

        Unlike :meth:`_paint_topology_ribbons`, this constructs two triangles for every complete
        2x2 birth-grid cell.  A cell is accepted only when its source depth and vertex normals are
        continuous.  The projected triangle supplies both an interpolated surface and an area mask;
        only pixels where legacy is empty/uncoloured or significantly farther are replaced.
        """

        cfg = self.cfg
        height, width = self.height, self.width
        none = torch.zeros_like(covered)
        ids = self.alive.nonzero().squeeze(1)
        if ids.numel() < 4:
            return rgb, covered, none, depth

        if hasattr(self, "view_ok") and self.view_ok.ndim == 2 and self.view_ok.shape[0] == self.alive.shape[0]:
            observed = self.view_ok & self.alive[:, None] & (self.view_frame >= 0)
            obs_ids, obs_slots = observed.nonzero(as_tuple=True)
            source_uv = self.view_uv[obs_ids, obs_slots]
            birth = self.view_frame[obs_ids, obs_slots]
            ids = obs_ids
        else:
            source_uv = self._birth_uv(ids)
            birth = self.birth[ids]
        stride = float(cfg.stride)
        cell = torch.round(source_uv / stride)
        cell_dist = (source_uv - cell * stride).norm(dim=-1)
        cell_i = cell.long()
        cell_x = cell_i[:, 0] + 100
        cell_y = cell_i[:, 1] + 100
        key = birth * 1_000_003 + cell_y * 1_000 + cell_x
        order = torch.argsort(key.double() * 10_000.0 + cell_dist.double())
        key_s = key[order]
        unique = torch.ones(key_s.shape[0], dtype=torch.bool, device=self.device)
        unique[1:] = key_s[1:] != key_s[:-1]
        chosen = order[unique]
        ids_u = ids[chosen]
        uv_u = source_uv[chosen]
        birth_u = birth[chosen]
        cell_x = cell_x[chosen]
        cell_y = cell_y[chosen]
        key_u = key_s[unique]

        def neighbor(dx: int, dy: int) -> tuple[torch.Tensor, torch.Tensor]:
            wanted = birth_u * 1_000_003 + (cell_y + dy) * 1_000 + (cell_x + dx)
            found = torch.searchsorted(key_u, wanted).clamp(max=key_u.shape[0] - 1)
            hit = (key_u[found] == wanted) & (cell_x + dx >= 0) & (cell_y + dy >= 0)
            return found, hit

        right, hit_r = neighbor(1, 0)
        down, hit_d = neighbor(0, 1)
        diag, hit_q = neighbor(1, 1)
        base = torch.arange(ids_u.shape[0], device=self.device)
        tri_indices = []
        first_ok = hit_r & hit_d
        if bool(first_ok.any()):
            tri_indices.append(torch.stack((base[first_ok], right[first_ok], down[first_ok]), -1))
        second_ok = hit_r & hit_d & hit_q
        if bool(second_ok.any()):
            tri_indices.append(torch.stack((right[second_ok], diag[second_ok], down[second_ok]), -1))
        if not tri_indices:
            return rgb, covered, none, depth
        triangles = torch.cat(tri_indices, 0)
        tri_ids = ids_u[triangles]
        tri_source_uv = uv_u[triangles]
        tri_birth = birth_u[triangles[:, 0]]

        # The three vertices must have remained neighbours on the birth surface.
        source_edges = torch.stack(
            (
                (tri_source_uv[:, 0] - tri_source_uv[:, 1]).norm(dim=-1),
                (tri_source_uv[:, 1] - tri_source_uv[:, 2]).norm(dim=-1),
                (tri_source_uv[:, 2] - tri_source_uv[:, 0]).norm(dim=-1),
            ),
            -1,
        )
        keep = (source_edges.min(-1).values >= 0.45 * stride) & (
            source_edges.max(-1).values <= 2.1 * stride
        )
        normals = self.normal[tri_ids]
        normal_cos = torch.stack(
            (
                (normals[:, 0] * normals[:, 1]).sum(-1).abs(),
                (normals[:, 1] * normals[:, 2]).sum(-1).abs(),
                (normals[:, 2] * normals[:, 0]).sum(-1).abs(),
            ),
            -1,
        )
        keep &= normal_cos.min(-1).values >= float(cfg.read_topology_normal)

        # Check vertices, edge midpoints and centroid against the dense birth-frame depth.
        rel = float(cfg.read_topology_depth_rel)
        source_probes = torch.cat(
            (
                tri_source_uv,
                0.5 * (tri_source_uv[:, 0:1] + tri_source_uv[:, 1:2]),
                0.5 * (tri_source_uv[:, 1:2] + tri_source_uv[:, 2:3]),
                0.5 * (tri_source_uv[:, 2:3] + tri_source_uv[:, 0:1]),
                tri_source_uv.mean(1, keepdim=True),
            ),
            1,
        )
        for frame_index in torch.unique(tri_birth).tolist():
            pick = tri_birth == frame_index
            frame_depth = self.frames[int(frame_index)].get("depth")
            if frame_depth is None:
                keep[pick] = False
                continue
            probes = source_probes[pick]
            px = probes[..., 0].round().long().clamp(0, width - 1)
            py = probes[..., 1].round().long().clamp(0, height - 1)
            values = frame_depth[py, px]
            low = values.min(-1).values
            high = values.max(-1).values
            keep[pick] &= (low > 1e-4) & (high <= low * (1.0 + rel))
        if not bool(keep.any()):
            return rgb, covered, none, depth
        tri_ids = tri_ids[keep]
        tri_source_uv = tri_source_uv[keep]
        tri_birth = tri_birth[keep]
        source_edges = source_edges[keep]

        fx, fy, cx, cy = (float(value) for value in np.asarray(intr).reshape(-1)[:4])
        cam = to_camera(self.pos[tri_ids.reshape(-1)], c2w).view(-1, 3, 3)
        tri_z = cam[..., 2]
        safe_z = tri_z.clamp_min(1e-3)
        tri_uv = torch.stack((fx * cam[..., 0] / safe_z + cx, fy * cam[..., 1] / safe_z + cy), -1)
        target_edges = torch.stack(
            (
                (tri_uv[:, 0] - tri_uv[:, 1]).norm(dim=-1),
                (tri_uv[:, 1] - tri_uv[:, 2]).norm(dim=-1),
                (tri_uv[:, 2] - tri_uv[:, 0]).norm(dim=-1),
            ),
            -1,
        )
        cam_normals = normals[keep] @ c2w[:3, :3]
        facing = (cam_normals * cam).sum(-1) < 0
        radii = (self.radius[tri_ids] * fx / safe_z).clamp(0.75, float(cfg.max_radius_px))
        radius_sums = torch.stack(
            (radii[:, 0] + radii[:, 1], radii[:, 1] + radii[:, 2], radii[:, 2] + radii[:, 0]), -1
        )
        gap_opened = (target_edges > 0.85 * radius_sums).any(-1)
        target_keep = (tri_z > 1e-3).all(-1) & facing.all(-1)
        target_keep &= tri_z.max(-1).values <= 1.25 * tri_z.min(-1).values
        target_keep &= target_edges.max(-1).values <= float(cfg.read_topology_max_px)
        target_keep &= target_edges.max(-1).values <= float(cfg.read_topology_stretch) * source_edges.max(-1).values
        target_keep &= gap_opened
        area2 = (
            (tri_uv[:, 1, 0] - tri_uv[:, 0, 0]) * (tri_uv[:, 2, 1] - tri_uv[:, 0, 1])
            - (tri_uv[:, 1, 1] - tri_uv[:, 0, 1]) * (tri_uv[:, 2, 0] - tri_uv[:, 0, 0])
        )
        target_keep &= area2.abs() >= 0.5
        if not bool(target_keep.any()):
            return rgb, covered, none, depth
        tri_uv = tri_uv[target_keep]
        tri_z = tri_z[target_keep]
        tri_source_uv = tri_source_uv[target_keep]
        tri_birth = tri_birth[target_keep]

        # Exact pixel-centre rasterization in small bounded boxes.  Perspective-correct source UV
        # gives an interpolated historical texture as well as the auxiliary foreground depth.
        surface_depth = torch.full((height * width,), float("inf"), device=self.device)
        surface_rgb = torch.zeros(height * width, 3, device=self.device)
        side = int(np.ceil(float(cfg.read_topology_max_px))) + 2
        axis = torch.arange(side, device=self.device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(axis, axis, indexing="ij")
        for start in range(0, tri_uv.shape[0], 128):
            stop = min(start + 128, tri_uv.shape[0])
            uv = tri_uv[start:stop]
            z = tri_z[start:stop]
            suv = tri_source_uv[start:stop]
            births = tri_birth[start:stop]
            x0 = uv[..., 0].min(-1).values.floor().clamp(0, width - 1)
            y0 = uv[..., 1].min(-1).values.floor().clamp(0, height - 1)
            x1 = uv[..., 0].max(-1).values.ceil().clamp(0, width - 1)
            y1 = uv[..., 1].max(-1).values.ceil().clamp(0, height - 1)
            x = x0[:, None, None] + grid_x
            y = y0[:, None, None] + grid_y
            ax, ay = uv[:, 0, 0, None, None], uv[:, 0, 1, None, None]
            bx, by = uv[:, 1, 0, None, None], uv[:, 1, 1, None, None]
            cx_, cy_ = uv[:, 2, 0, None, None], uv[:, 2, 1, None, None]
            denom = (by - cy_) * (ax - cx_) + (cx_ - bx) * (ay - cy_)
            w0 = ((by - cy_) * (x - cx_) + (cx_ - bx) * (y - cy_)) / denom
            w1 = ((cy_ - ay) * (x - cx_) + (ax - cx_) * (y - cy_)) / denom
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            inside &= (x <= x1[:, None, None]) & (y <= y1[:, None, None])
            if not bool(inside.any()):
                continue
            inv_z = w0 / z[:, 0, None, None] + w1 / z[:, 1, None, None] + w2 / z[:, 2, None, None]
            sample_z = 1.0 / inv_z.clamp_min(1e-6)
            sample_u = (
                w0 * suv[:, 0, 0, None, None] / z[:, 0, None, None]
                + w1 * suv[:, 1, 0, None, None] / z[:, 1, None, None]
                + w2 * suv[:, 2, 0, None, None] / z[:, 2, None, None]
            ) / inv_z.clamp_min(1e-6)
            sample_v = (
                w0 * suv[:, 0, 1, None, None] / z[:, 0, None, None]
                + w1 * suv[:, 1, 1, None, None] / z[:, 1, None, None]
                + w2 * suv[:, 2, 1, None, None] / z[:, 2, None, None]
            ) / inv_z.clamp_min(1e-6)
            px = x.round().long()
            py = y.round().long()
            tri_index = torch.arange(stop - start, device=self.device)[:, None, None].expand_as(inside)
            flat = (py * width + px)[inside]
            zz = sample_z[inside]
            su = sample_u[inside]
            sv = sample_v[inside]
            sample_birth = births[tri_index[inside]]
            colors = torch.zeros(flat.shape[0], 3, device=self.device)
            for frame_index in torch.unique(sample_birth).tolist():
                pick = sample_birth == frame_index
                image = self.frames[int(frame_index)].get("rgb")
                if image is None:
                    continue
                tex_grid = torch.stack(
                    (2.0 * su[pick] / (width - 1) - 1.0, 2.0 * sv[pick] / (height - 1) - 1.0), -1
                ).view(1, 1, -1, 2)
                sampled = F.grid_sample(image.float()[None], tex_grid, mode="bilinear", align_corners=True)[0, :, 0].T
                colors[pick] = sampled

            local_depth = torch.full((height * width,), float("inf"), device=self.device)
            local_depth.scatter_reduce_(0, flat, zz, reduce="amin")
            order_z = torch.argsort(zz, descending=True)
            local_rgb = torch.zeros(height * width, 3, device=self.device)
            local_rgb[flat[order_z]] = colors[order_z]
            better = local_depth < surface_depth
            surface_depth[better] = local_depth[better]
            surface_rgb[better] = local_rgb[better]

        surface_depth = surface_depth.view(height, width)
        surface_rgb = surface_rgb.view(height, width, 3)
        hit = torch.isfinite(surface_depth) & (surface_depth < 1e8)
        far = (depth <= 0) | (depth > surface_depth * (1.0 + float(cfg.read_disocclusion_far_rel)))
        write = hit & (~covered | far)
        out_rgb = rgb.clone()
        out_depth = depth.clone()
        out_rgb[write] = surface_rgb[write]
        out_depth[write] = surface_depth[write]
        return out_rgb, covered | write, write, out_depth

    @torch.no_grad()
    def read(self, c2w: np.ndarray, intr) -> dict:
        """Render the query camera from the fused surfels and a few keyframes."""

        start = time.perf_counter()
        cfg = self.cfg
        c2w_np = np.asarray(c2w, np.float64)
        c2w_t = torch.from_numpy(c2w_np.astype(np.float32)).to(self.device)
        intr = np.asarray(intr, np.float64).reshape(-1)[:4]
        ids, voxels_kept, voxels_total = self.frustum_ids(c2w_t, intr)
        if cfg.write_mode == "identity" and cfg.identity_read == "patch":
            depth, index = self._render_ids(c2w_t, intr, ids, finer_bias=cfg.finer_bias)
            out = self._read_patches(c2w_t, intr, depth, index)
            out.update(surfels_touched=int(ids.numel()), voxels_kept=voxels_kept, voxels_total=voxels_total,
                       read_ms=1000.0 * (time.perf_counter() - start))
            return out
        fb = cfg.finer_bias if cfg.read_finer else 0.0
        depth, index = self._render_ids(c2w_t, intr, ids, finer_bias=fb, disk_clamp=cfg.disk_clamp,
                                        radius_scale=cfg.read_radius_scale, max_radius_px=cfg.read_max_radius_px)
        depth = median_depth(depth, preserve_fg=cfg.depth_close_px > 0)
        if cfg.depth_close_px > 0:
            depth = close_depth_gaps(depth, size=cfg.depth_close_px, rel_tol=cfg.depth_close_rel)
        bridge = torch.zeros_like(depth, dtype=torch.bool)
        mode = str(getattr(cfg, "read_disocclusion", "legacy"))
        if mode == "front_bridge":
            depth, index, bridge = bridge_front_gaps(
                depth,
                index,
                size=int(cfg.read_disocclusion_px),
                front_rel=float(cfg.read_disocclusion_front_rel),
                far_rel=float(cfg.read_disocclusion_far_rel),
            )
        elif mode not in (
            "legacy", "topology", "surface", "surface_s0", "surface_s0_recent",
            "mesh_s0", "mesh_s0_recent",
        ):
            raise ValueError(
                "read_disocclusion must be 'legacy', 'front_bridge', 'topology', 'surface', "
                "'surface_s0', 'surface_s0_recent', 'mesh_s0', or 'mesh_s0_recent', "
                f"got {mode!r}"
            )
        valid = depth > 0
        k_pool = max(5, cfg.depth_close_px) if cfg.depth_close_px > 0 else 5
        pooled_idx = F.max_pool2d(index[None, None].float(), k_pool, 1, k_pool // 2)[0, 0].long()
        sid_map = torch.where(index >= 0, index, torch.where(valid, pooled_idx, index))
        map_rgb = torch.where((sid_map >= 0)[..., None], self.color[sid_map.clamp_min(0)], torch.zeros_like(self.color[:1]))
        points = pixel_rays(self.height, self.width, intr, self.device) * depth[..., None]
        world = points @ c2w_t[:3, :3].T + c2w_t[:3, 3]

        center = c2w_np[:3, 3]
        forward = c2w_np[:3, 2] / np.linalg.norm(c2w_np[:3, 2])
        patches = cfg.appearance == "patch"
        sources = self.patches if patches else self.keyframes
        scores = []
        for kf, frame_index in enumerate(sources):
            frame = self.frames[frame_index]
            dist = float(np.linalg.norm(frame["center"] - center))
            angle = float(np.degrees(np.arccos(np.clip(frame["forward"] @ forward, -1.0, 1.0))))
            scores.append((dist / cfg.kf_trans + angle / cfg.kf_rot_deg, kf))
        scores.sort(key=lambda item: (round(item[0], 6), -item[1] if cfg.read_tiebreak == "latest" else item[1]))
        candidates = list(scores[: cfg.read_candidates])
        votes = None
        if cfg.read_source == "vote" and not patches and sources and bool((sid_map >= 0).any()):
            vis_sids = sid_map[sid_map >= 0]
            lkf, hkf = self.last_kf[vis_sids], self.host_kf[vis_sids]
            votes = torch.bincount(lkf[lkf >= 0], minlength=len(sources))
            votes = votes + torch.bincount(hkf[(hkf >= 0) & (hkf != lkf)], minlength=len(sources))
            in_cand = {kf for _s, kf in candidates}
            score_by_kf = {kf: s for s, kf in scores}
            extra = [kf for kf in torch.argsort(votes, descending=True).tolist()
                     if kf not in in_cand and int(votes[kf]) >= 16][: cfg.read_vote_candidates]
            candidates.extend((score_by_kf[kf], kf) for kf in extra)

        errs, oks, loose_oks, owns, insides, grids, kf_pxs = [], [], [], [], [], [], []
        lkf_map = self.last_kf[sid_map.clamp_min(0)] if self.alive.any() else sid_map
        hkf_map = self.host_kf[sid_map.clamp_min(0)] if self.alive.any() else sid_map
        s_norm = self.normal[sid_map.clamp_min(0)] if self.alive.any() else torch.zeros_like(world)
        prio = cfg.read_priority == "owner_err"
        for _score, kf in candidates:
            frame = self.frames[sources[kf]]
            fx, fy, cx, cy = (float(value) for value in frame["intr"])
            cam = to_camera(world.view(-1, 3), frame["c2w"]).view(self.height, self.width, 3)
            z = cam[..., 2]
            zs = z.clamp_min(1e-3)
            u = fx * cam[..., 0] / zs + cx
            v = fy * cam[..., 1] / zs + cy
            inside = (z > 1e-3) & (u >= 0) & (u <= self.width - 1) & (v >= 0) & (v <= self.height - 1)
            kd = self._keyframe_depth(sources[kf])
            px = u.round().long().clamp(0, self.width - 1)
            py = v.round().long().clamp(0, self.height - 1)
            ref = kd[py, px]
            if patches:
                inside &= frame["patch_mask"][py, px]
            err = torch.where(valid & inside & (ref > 0), (z - ref).abs() / zs, torch.full_like(z, float("inf")))
            own = (cfg.read_source == "vote") & (not patches) & (sid_map >= 0) & ((lkf_map == kf) | (hkf_map == kf))
            loose_tol = torch.where(own, max(cfg.occlusion_loose, cfg.assign_depth), cfg.occlusion_loose)
            ok = (err < cfg.occlusion_rel) | (own & (err < cfg.occlusion_loose)) if prio else (err < cfg.occlusion_rel)
            ray_kf = world - frame["c2w"][:3, 3]
            ray_kf = ray_kf / ray_kf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            cos_kf = (-(s_norm * ray_kf).sum(-1)).clamp(0.25, 1.0)
            kf_pxs.append((zs / fx) / cos_kf)
            errs.append(err)
            oks.append(ok)
            loose_oks.append(err < loose_tol)
            owns.append(own)
            insides.append(valid & inside)
            grids.append(torch.stack((2.0 * u / (self.width - 1) - 1.0, 2.0 * v / (self.height - 1) - 1.0), -1))

        remaining = valid.clone()
        total = max(int(valid.sum()), 1)
        picks: list[int] = []
        max_picks = cfg.read_max_keyframes + (2 if cfg.read_source == "vote" else 0)
        while len(picks) < min(max_picks, len(candidates)):
            best, best_gain = -1, 0.0
            for slot, (score, _kf) in enumerate(candidates):
                if slot in picks:
                    continue
                hit = oks[slot] & remaining
                num = float(hit.sum()) + (float((hit & owns[slot]).sum()) if prio else 0.0)
                w_score = 0.15 * score if cfg.read_gain_mode == "area" else score
                gain = num / (1.0 + w_score)
                if gain > best_gain:
                    best, best_gain = slot, gain
            if best < 0 or best_gain < cfg.read_min_gain * total:
                break
            picks.append(best)
            remaining &= ~oks[best]

        rgb = torch.zeros(self.height, self.width, 3, device=self.device)
        source = torch.full((self.height, self.width), -1, dtype=torch.long, device=self.device)
        used_px = torch.full((self.height, self.width), float("inf"), device=self.device)
        if prio and candidates:
            best_cost = torch.full((self.height, self.width), float("inf"), device=self.device)
            best_slot = torch.full((self.height, self.width), -1, dtype=torch.long, device=self.device)
            pick_set = set(picks)
            inf = torch.full_like(best_cost, float("inf"))
            for slot, (score, _kf) in enumerate(candidates):
                base = errs[slot] + 0.02 * float(score)
                c_own_ok = torch.where(oks[slot] & owns[slot], errs[slot] + 0.01 * float(score), inf)
                c_pick_ok = torch.where(oks[slot], 1.0 + base, inf) if slot in pick_set else inf
                c_own_loose = torch.where(loose_oks[slot] & owns[slot], 2.0 + base, inf)
                c_loose = torch.where(loose_oks[slot], 3.0 + base, inf)
                cost = torch.minimum(torch.minimum(c_own_ok, c_pick_ok), torch.minimum(c_own_loose, c_loose))
                better = cost < best_cost
                best_cost = torch.where(better, cost, best_cost)
                best_slot = torch.where(better, slot, best_slot)
            for slot in torch.unique(best_slot[best_slot >= 0]).tolist():
                mask = best_slot == slot
                kf = candidates[slot][1]
                image = self.frames[sources[kf]]["patch_rgb" if patches else "rgb"][None].float()
                sampled = F.grid_sample(image, grids[slot][None], mode="bilinear", align_corners=True)[0].permute(1, 2, 0)
                rgb[mask] = sampled[mask]
                source[mask] = kf
                used_px[mask] = kf_pxs[slot][mask]
        else:
            rest = [slot for slot in range(len(candidates)) if slot not in picks]
            if votes is not None:
                rest.sort(key=lambda s: (-int(votes[candidates[s][1]]), candidates[s][0]))
            fill_order = picks + rest
            passes = [(slot, oks[slot]) for slot in picks]
            passes += [(slot, loose_oks[slot]) for slot in fill_order]
            for slot, allowed in passes:
                mask = allowed & (source < 0)
                if not bool(mask.any()):
                    continue
                kf = candidates[slot][1]
                image = self.frames[sources[kf]]["patch_rgb" if patches else "rgb"][None].float()
                sampled = F.grid_sample(image, grids[slot][None], mode="bilinear", align_corners=True)[0].permute(1, 2, 0)
                rgb[mask] = sampled[mask]
                source[mask] = kf
                used_px[mask] = kf_pxs[slot][mask]
        covered = source >= 0
        uncol = valid & ~covered
        cand_t = torch.tensor([kf for _s, kf in candidates], dtype=torch.long, device=self.device)
        has_cand = (sid_map >= 0) & (torch.isin(lkf_map, cand_t) | torch.isin(hkf_map, cand_t)) if cand_t.numel() else torch.zeros_like(valid)
        any_in = torch.stack(insides).any(0) if insides else torch.zeros_like(valid)
        val_n = float(max(int(valid.sum()), 1))
        uncol_stats = {
            "geom_cov": float(valid.float().mean()),
            "warp_cov": float((valid & covered).float().mean()),
            "uncolored": float(uncol.sum()) / val_n,
            "uncol_nocand": float((uncol & ~has_cand).sum()) / val_n,
            "uncol_fov": float((uncol & has_cand & ~any_in).sum()) / val_n,
            "uncol_occ": float((uncol & has_cand & any_in).sum()) / val_n,
        }
        if cfg.read_fill in ("nonkf_patch", "nonkf_only"):
            if self.patches and bool(uncol.any()):
                hole_sids = sid_map[uncol & (sid_map >= 0)]
                births = self.birth[hole_sids] if hole_sids.numel() else hole_sids
                patch_set = set(self.patches)
                voted_f = []
                if births.numel():
                    bc = torch.bincount(births[births >= 0], minlength=len(self.frames))
                    voted_f = [f for f in torch.argsort(bc, descending=True).tolist()
                               if f in patch_set and int(bc[f]) >= 4][:8]
                near_f = sorted(self.patches, key=lambda f: float(np.linalg.norm(self.frames[f]["center"] - center)))[:8]
                cand_f = list(dict.fromkeys(voted_f + near_f))
                for f in cand_f:
                    rem = valid & ~covered
                    if not bool(rem.any()):
                        break
                    pframe = self.frames[f]
                    if pframe.get("patch_rgb") is None or pframe.get("patch_mask") is None:
                        continue
                    fx, fy, cx, cy = (float(v) for v in pframe["intr"])
                    cam = to_camera(world.view(-1, 3), pframe["c2w"]).view(self.height, self.width, 3)
                    z = cam[..., 2]
                    zs = z.clamp_min(1e-3)
                    u = fx * cam[..., 0] / zs + cx
                    v = fy * cam[..., 1] / zs + cy
                    inside = (z > 1e-3) & (u >= 0) & (u <= self.width - 1) & (v >= 0) & (v <= self.height - 1)
                    px = u.round().long().clamp(0, self.width - 1)
                    py = v.round().long().clamp(0, self.height - 1)
                    inside &= pframe["patch_mask"][py, px]
                    kd = self._keyframe_depth(f)
                    ref = kd[py, px]
                    ok = rem & inside & (ref > 0) & ((z - ref).abs() / zs < max(cfg.occlusion_loose, cfg.assign_depth))
                    if not bool(ok.any()):
                        continue
                    grid = torch.stack((2.0 * u / (self.width - 1) - 1.0, 2.0 * v / (self.height - 1) - 1.0), -1)
                    sampled = F.grid_sample(pframe["patch_rgb"][None].float(), grid[None], mode="bilinear",
                                            align_corners=True)[0].permute(1, 2, 0)
                    w_mask = F.grid_sample(pframe["patch_mask"][None, None].float(), grid[None], mode="bilinear",
                                           align_corners=True)[0, 0, ..., None].clamp_min(1e-3)
                    rgb[ok] = (sampled / w_mask)[ok]
                    covered = covered | ok
            if cfg.read_fill == "nonkf_patch":
                rem_uncol = valid & ~covered
                hole_idx = torch.where(rem_uncol & (hkf_map < 0), sid_map, torch.full_like(sid_map, -1))
                if bool((hole_idx >= 0).any()):
                    patch_out = self._read_patches(c2w_t, intr, depth, hole_idx)
                    p_rgb = torch.from_numpy(patch_out["rgb"]).to(self.device).float()
                    p_mask = torch.from_numpy(patch_out["mask"]).to(self.device)
                    rgb[p_mask] = p_rgb[p_mask]
                    covered = covered | p_mask
                fill = valid & ~covered & (map_rgb.sum(-1) > 0)
                rgb[fill] = map_rgb[fill].float()
                covered = covered | fill
        elif cfg.read_fill == "patch":
            hole_idx = torch.where(uncol, sid_map, torch.full_like(sid_map, -1))
            if bool((hole_idx >= 0).any()):
                patch_out = self._read_patches(c2w_t, intr, depth, hole_idx)
                p_rgb = torch.from_numpy(patch_out["rgb"]).to(self.device).float()
                p_mask = torch.from_numpy(patch_out["mask"]).to(self.device)
                rgb[p_mask] = p_rgb[p_mask]
                covered = covered | p_mask
            fill = valid & ~covered & (map_rgb.sum(-1) > 0)
            rgb[fill] = map_rgb[fill].float()
            covered = covered | fill
        elif cfg.read_fill == "map":
            fill = valid & ~covered & (map_rgb.sum(-1) > 0)
            rgb[fill] = map_rgb[fill].float()
            covered = covered | fill
        elif cfg.read_fill != "none":
            raise ValueError(f"read_fill must be 'none', 'map', 'patch', or 'nonkf_patch', got {cfg.read_fill!r}")
        if mode == "topology":
            rgb, covered, bridge = self._paint_topology_ribbons(c2w_t, intr, depth, rgb, covered)
        elif mode == "surface":
            rgb, covered, bridge_area, depth = self._paint_topology_surfaces(c2w_t, intr, depth, rgb, covered)
            rgb, covered, bridge_strip = self._paint_topology_ribbons(c2w_t, intr, depth, rgb, covered)
            bridge = bridge_area | bridge_strip
        elif mode in ("surface_s0", "surface_s0_recent"):
            rgb, covered, bridge = self._paint_anchor_surfaces(
                c2w_t,
                intr,
                depth,
                rgb,
                covered,
                require_recent=mode == "surface_s0_recent",
            )
        elif mode in ("mesh_s0", "mesh_s0_recent"):
            rgb, covered, bridge, depth = self._paint_anchor_mesh(
                c2w_t,
                intr,
                depth,
                rgb,
                covered,
                require_recent=mode == "mesh_s0_recent",
            )
        confidence = torch.zeros(self.height, self.width, device=self.device)
        confidence = torch.where(covered, torch.ones_like(confidence), confidence)
        confidence = torch.where(covered & bridge, torch.full_like(confidence, 0.5), confidence)
        torch.cuda.synchronize(self.device) if self.device.type == "cuda" else None
        return {
            "rgb": rgb.round().clamp(0, 255).byte().cpu().numpy(),
            "mask": covered.cpu().numpy(),
            "confidence": confidence.cpu().numpy(),
            "bridge": bridge.cpu().numpy(),
            "map_rgb": map_rgb.cpu().numpy(),
            "depth": depth.cpu().numpy(),
            "source": source.cpu().numpy(),
            "picks": [candidates[slot][1] for slot in picks],
            "surfels_touched": int(ids.numel()),
            "voxels_kept": voxels_kept,
            "voxels_total": voxels_total,
            "read_ms": 1000.0 * (time.perf_counter() - start),
            **uncol_stats,
        }

    def _read_patches(self, c2w: torch.Tensor, intr, depth: torch.Tensor, index: torch.Tensor) -> dict:
        """Each visible pixel samples its z-buffer surfel's stored view closest to the query ray."""

        cfg = self.cfg
        fx, fy, cx, cy = (float(value) for value in intr)
        valid = index >= 0
        pix = valid.nonzero()
        sid = index[valid]
        surfels, inverse = torch.unique(sid, return_inverse=True)
        cam = to_camera(self.pos[surfels], c2w)
        ray = self.pos[surfels] - c2w[:3, 3]
        ray = ray / ray.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        if cfg.view_select == "camera":
            poses, _intrs = self._frame_cameras()
            frames = self.view_frame[surfels]
            dist = (poses[frames, :3, 3] - c2w[:3, 3]).norm(dim=-1)
            facing = (poses[frames, :3, 2] * c2w[:3, 2]).sum(-1).clamp(-1.0, 1.0)
            score = dist / cfg.kf_trans + torch.rad2deg(torch.arccos(facing)) / cfg.kf_rot_deg
            view = torch.where(self.view_ok[surfels], score, torch.full_like(score, float("inf"))).argmin(1)
        elif cfg.view_select == "recent":
            view = torch.where(self.view_ok[surfels], self.view_frame[surfels], torch.full_like(self.view_frame[surfels], -1)).argmax(1)
        else:
            cosine = (self.view_dir[surfels] * ray[:, None]).sum(-1)
            cosine = torch.where(self.view_ok[surfels], cosine, torch.full_like(cosine, -2.0))
            view = cosine.argmax(1)
        half = (cfg.patch_px - 1) * 0.5
        s = inverse
        # Pixel ray meets the surfel's plane; that point is projected into the frame the patch came from.
        ncam = self.normal[surfels] @ c2w[:3, :3]
        rx = (pix[:, 1].float() - cx) / fx
        ry = (pix[:, 0].float() - cy) / fy
        denom = ncam[s, 0] * rx + ncam[s, 1] * ry + ncam[s, 2]
        zc = cam[s, 2]
        zp = torch.where(denom.abs() > 1e-4, (ncam[s] * cam[s]).sum(-1) / denom, zc)
        zp = torch.minimum(torch.maximum(zp, 0.8 * zc), 1.25 * zc)
        if cfg.read_depth == "median":
            smooth = median_depth(depth)[valid]
            zp = torch.where(smooth > 0, smooth, zp)
        world = torch.stack((rx * zp, ry * zp, zp), -1) @ c2w[:3, :3].T + c2w[:3, 3]
        poses, intrs = self._frame_cameras()
        src = self.view_frame[surfels, view][s]
        local = torch.einsum("nk,nkj->nj", world - poses[src, :3, 3], poses[src, :3, :3])
        lz = local[:, 2].clamp_min(1e-3)
        pu = intrs[src, 0] * local[:, 0] / lz + intrs[src, 2]
        pv = intrs[src, 1] * local[:, 1] / lz + intrs[src, 3]
        center = self.view_uv[surfels, view][s]
        step = self.view_step[surfels, view][s].clamp_min(1e-6)
        x = ((pu - center[:, 0]) / step + half).clamp(0, cfg.patch_px - 1)
        y = ((pv - center[:, 1]) / step + half).clamp(0, cfg.patch_px - 1)
        depth = torch.zeros_like(depth)
        depth[valid] = zp
        x0, y0 = x.floor().long(), y.floor().long()
        x1, y1 = (x0 + 1).clamp_max(cfg.patch_px - 1), (y0 + 1).clamp_max(cfg.patch_px - 1)
        wx, wy = (x - x0.float())[:, None], (y - y0.float())[:, None]
        patch = self.view_patch[surfels[s], view[s]]
        rows = torch.arange(patch.shape[0], device=self.device)

        def tap(yy, xx):
            return patch[rows, yy, xx].float()

        color = (tap(y0, x0) * (1 - wx) + tap(y0, x1) * wx) * (1 - wy) + (tap(y1, x0) * (1 - wx) + tap(y1, x1) * wx) * wy
        if cfg.patch_source == "frame":
            for frame_index in torch.unique(src).tolist():
                pick = src == frame_index
                grid = torch.stack((2.0 * pu[pick] / (self.width - 1) - 1.0, 2.0 * pv[pick] / (self.height - 1) - 1.0), -1)
                image = self.frames[frame_index]["rgb"][None].float()
                color[pick] = F.grid_sample(image, grid[None, None], mode="bilinear", padding_mode="border",
                                            align_corners=True)[0, :, 0].T
        rgb = torch.zeros(self.height, self.width, 3, device=self.device)
        rgb[valid] = color
        source = torch.full((self.height, self.width), -1, dtype=torch.long, device=self.device)
        source[valid] = view[s]
        map_rgb = torch.where(valid[..., None], self.color[index.clamp_min(0)], torch.zeros_like(self.color[:1]))
        torch.cuda.synchronize(self.device) if self.device.type == "cuda" else None
        return {
            "rgb": rgb.round().clamp(0, 255).byte().cpu().numpy(),
            "mask": valid.cpu().numpy(),
            "map_rgb": map_rgb.cpu().numpy(),
            "depth": depth.cpu().numpy(),
            "source": source.cpu().numpy(),
            "picks": [],
        }

    def _frame_cameras(self):
        if getattr(self, "_cams_count", -1) != len(self.frames):
            self._cams = torch.stack([frame["c2w"] for frame in self.frames])
            self._cams_intr = torch.tensor(np.stack([frame["intr"] for frame in self.frames]), dtype=torch.float32,
                                           device=self.device)
            self._cams_count = len(self.frames)
        return self._cams, self._cams_intr

    @property
    def stored_views(self) -> int:
        if self.cfg.write_mode != "identity":
            return 0
        return int(self.view_ok[self.alive].sum())

    def export(self) -> dict:
        ids = self.alive.nonzero().squeeze(1)
        return {
            "pos": self.pos[ids],
            "normal": self.normal[ids],
            "radius": self.radius[ids],
            "color": self.color[ids],
            "nobs": self.nobs[ids],
        }

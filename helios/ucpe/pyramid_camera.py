"""Per-level UCPE cameras for stage-2 pyramid inference.

Stage-1 inference uses ``helios.ucpe.bridge``. Fast inference calls this module
when a DMD timestep contract is attached. Every pyramid level describes the same
frustum:

* intrinsics are rebuilt from that level's token grid so the field of view does
  not shrink;
* PRoPE positions are expressed on the finest grid;
* pixel centers are used to match the pyramid camera convention.
"""

from __future__ import annotations

from typing import Any

import torch
from einops import rearrange, repeat

import thirdparty.prope.torch as prope_torch
from helios.ucpe import camera_control as ucpe_cc
from helios.ucpe.bridge import _slice_pose_chunk


def pyramid_token_grids(reference_grid_h: int, reference_grid_w: int, num_stages: int) -> list[tuple[int, int]]:
    """Coarsest-first token grids. Uneven halving is rejected."""

    grids = [(int(reference_grid_h), int(reference_grid_w))]
    for level in range(1, int(num_stages)):
        prev_h, prev_w = grids[-1]
        if prev_h % 2 or prev_w % 2:
            raise ValueError(
                f"Cannot build {num_stages} pyramid levels from {reference_grid_h}x{reference_grid_w}: "
                f"level {level} would halve {prev_h}x{prev_w} unevenly."
            )
        grids.append((prev_h // 2, prev_w // 2))
    return list(reversed(grids))


def _rope_positions(num_patches: int, reference_num_patches: int, device) -> torch.Tensor:
    base = torch.arange(num_patches, device=device, dtype=torch.float32)
    scale = float(reference_num_patches) / float(num_patches)
    return (base + 0.5) * scale - 0.5


def _rope_coeffs(cameras, patches_y, patches_x, reference_h, reference_w, attn, device, dtype):
    base_x = _rope_positions(patches_x, reference_w, device)
    base_y = _rope_positions(patches_y, reference_h, device)
    x_positions = torch.tile(base_x, (patches_y * cameras,))
    y_positions = torch.tile(torch.repeat_interleave(base_y, patches_x), (cameras,))
    coeffs_x = prope_torch._rope_precompute_coeffs(
        x_positions,
        freq_base=attn.freq_base,
        freq_scale=attn.freq_scale,
        feat_dim=attn.head_dim // 4,
        dtype=dtype,
    )
    coeffs_y = prope_torch._rope_precompute_coeffs(
        y_positions,
        freq_base=attn.freq_base,
        freq_scale=attn.freq_scale,
        feat_dim=attn.head_dim // 4,
        dtype=dtype,
    )
    return coeffs_x, coeffs_y


def _pose_chunk(
    camera_control_panshot: dict[str, Any],
    *,
    num_latent_frames_per_chunk: int,
    chunk_index: int,
    vae_scale_factor_temporal: int,
    restart_each_chunk: bool,
    translation_scale: float,
    pose_is_chunk_aligned: bool = False,
):
    pose = camera_control_panshot["pose"]
    x_fov = camera_control_panshot["x_fov"]
    xi = camera_control_panshot["xi"]
    if pose.ndim == 3:
        pose = pose.unsqueeze(0)
    if torch.is_tensor(x_fov) and x_fov.ndim == 0:
        x_fov = x_fov.unsqueeze(0)
    if torch.is_tensor(xi) and xi.ndim == 0:
        xi = xi.unsqueeze(0)
    if pose_is_chunk_aligned:
        if pose.shape[1] < num_latent_frames_per_chunk:
            return None
        pose_chunk = pose[:, :num_latent_frames_per_chunk]
    else:
        window_num_frames = (num_latent_frames_per_chunk - 1) * vae_scale_factor_temporal + 1
        pose_chunk = _slice_pose_chunk(
            pose, chunk_index, window_num_frames, restart_each_chunk=restart_each_chunk
        )
        if pose_chunk is None:
            return None
        pose_chunk = pose_chunk[:, ::vae_scale_factor_temporal]
    if pose_chunk.shape[-2:] == (4, 4):
        pose_chunk = pose_chunk[..., :3, :4]
    elif pose_chunk.shape[-2:] != (3, 4):
        raise ValueError(f"pose chunk must be [B,T,3,4] or [B,T,4,4], got {tuple(pose_chunk.shape)}")
    if translation_scale != 1.0:
        pose_chunk = pose_chunk.clone()
        pose_chunk[..., 3] *= pose_chunk.new_tensor(float(translation_scale))
    return pose_chunk, x_fov, xi


def _one_level(transformer, pose_chunk, x_fov, xi, grid_h, grid_w, reference_h, reference_w):
    method = transformer.camera_condition
    if "relray" not in method:
        raise ValueError(f"pyramid camera inference supports relray, got {method}")
    if grid_h * reference_w != grid_w * reference_h:
        raise ValueError(
            f"pyramid level {grid_h}x{grid_w} does not share the aspect ratio of {reference_h}x{reference_w}"
        )
    attn = transformer.blocks[0].cam_self_attn
    c2w = torch.eye(4, device=pose_chunk.device, dtype=pose_chunk.dtype)
    c2w = repeat(c2w, "... -> B T ...", B=pose_chunk.shape[0], T=pose_chunk.shape[1]).clone()
    c2w[..., :3, :4] = pose_chunk
    d_cam = ucpe_cc.ucm_unproject_grid_fov(
        x_fov=x_fov,
        xi=xi,
        height=grid_h,
        width=grid_w,
        device=pose_chunk.device,
        dtype=pose_chunk.dtype,
        pixel_center=True,
    )
    raymats = ucpe_cc.world_to_ray_mats(d_cam, c2w)
    viewmats = rearrange(raymats, "B T H W ... -> B (T H W) ...")
    coeffs_x, coeffs_y = _rope_coeffs(
        pose_chunk.shape[1],
        grid_h,
        grid_w,
        reference_h,
        reference_w,
        attn,
        pose_chunk.device,
        pose_chunk.dtype,
    )
    camera_input = {
        "viewmats": viewmats,
        "coeffs_x": coeffs_x,
        "coeffs_y": coeffs_y,
        "patches_y": int(grid_h),
        "patches_x": int(grid_w),
    }
    if "absmap" in method:
        up_map, lat_map = ucpe_cc.compute_up_lat_map(
            R=pose_chunk[..., :3, :3],
            x_fov=x_fov,
            xi=xi,
            width=grid_w,
            height=grid_h,
            device=pose_chunk.device,
            pixel_center=True,
        )
        cam_emb = rearrange(torch.cat([up_map, lat_map], dim=-1), "B T H W C -> B (T H W) C")
        camera_input["cam_emb"] = cam_emb
    expected = pose_chunk.shape[1] * grid_h * grid_w
    if camera_input["viewmats"].shape[1] != expected:
        raise ValueError(
            f"camera tokens {camera_input['viewmats'].shape[1]} != {expected} for grid {grid_h}x{grid_w}"
        )
    return camera_input


def build_sequential_pyramid_attention_kwargs(
    transformer,
    camera_control_panshot: dict[str, Any] | None,
    *,
    num_latent_frames_per_chunk: int,
    chunk_index: int,
    latent_height: int,
    latent_width: int,
    num_stages: int,
    vae_scale_factor_temporal: int = 4,
    restart_each_chunk: bool = True,
    translation_scale: float = 1.0,
    pose_is_chunk_aligned: bool = False,
) -> list[dict[str, Any]] | None:
    """One camera kwargs dict per pyramid level, coarsest first."""

    if camera_control_panshot is None or getattr(transformer, "camera_condition", "none") == "none":
        return None
    patch_h, patch_w = transformer.config.patch_size[1], transformer.config.patch_size[2]
    if latent_height % patch_h or latent_width % patch_w:
        raise ValueError(
            f"latent {latent_height}x{latent_width} is not divisible by patch {patch_h}x{patch_w}"
        )
    reference_h = latent_height // patch_h
    reference_w = latent_width // patch_w
    grids = pyramid_token_grids(reference_h, reference_w, num_stages)
    resolved = _pose_chunk(
        camera_control_panshot,
        num_latent_frames_per_chunk=num_latent_frames_per_chunk,
        chunk_index=chunk_index,
        vae_scale_factor_temporal=vae_scale_factor_temporal,
        restart_each_chunk=restart_each_chunk,
        translation_scale=translation_scale,
        pose_is_chunk_aligned=pose_is_chunk_aligned,
    )
    if resolved is None:
        return None
    pose_chunk, x_fov, xi = resolved
    return [
        {
            "camera_control_ucpe_input": _one_level(
                transformer, pose_chunk, x_fov, xi, grid_h, grid_w, reference_h, reference_w
            )
        }
        for grid_h, grid_w in grids
    ]

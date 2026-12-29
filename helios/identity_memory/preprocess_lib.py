"""Freeze Helios nine-source draws and encode four target canvases."""

from __future__ import annotations

import numpy as np
import torch

from helios.dataset.lagernvs_sampling_contract import (
    LagerNVSSamplingSelection,
    sample_lagernvs_views,
)
from helios.identity_memory.sources import denormalize_intrinsics

_FREEZE_SEED_TAG = 0x49444E54


def identity_source_positions(source_raw_frames, count: int = 9) -> list[int]:
    """Choose ``count`` of the nine Helios sources. Index 0 is always kept.

    The default uses every retrieved latent. A smaller count still keeps index 0,
    the previous chunk's last latent, and spaces the rest evenly in raw-frame time.
    """

    frames = [int(value) for value in source_raw_frames]
    total = len(frames)
    count = int(count)
    if total < 1 or not 1 <= count <= total:
        raise ValueError(f"cannot choose {count} sources from {total}")
    if count == total:
        return list(range(total))
    rest = sorted(range(1, total), key=lambda index: (frames[index], index))
    need = count - 1
    chosen: list[int] = []
    used: set[int] = set()
    for spot in np.linspace(0, len(rest) - 1, need):
        cursor = int(round(float(spot)))
        while cursor < len(rest) and rest[cursor] in used:
            cursor += 1
        if cursor >= len(rest):
            cursor = int(round(float(spot)))
            while cursor >= 0 and rest[cursor] in used:
                cursor -= 1
        pick = rest[cursor]
        used.add(pick)
        chosen.append(pick)
    return [0, *chosen]


def freeze_feature_selections(
    feature,
    *,
    dataset_source: str,
    seed: int,
    chunks: list[int] | None = None,
) -> list[dict]:
    """One frozen nine-source draw per target chunk that has recent[-1]."""

    n_chunks = int(torch.as_tensor(feature["vae_latent"]).shape[0])
    if chunks is None:
        chunk_ids = list(range(1, n_chunks))
    else:
        chunk_ids = [int(chunk) for chunk in chunks if 0 < int(chunk) < n_chunks]
    selections = []
    errors = []
    for chunk in chunk_ids:
        rng = np.random.default_rng(
            np.random.SeedSequence([int(seed), int(chunk), _FREEZE_SEED_TAG])
        )
        try:
            selection = sample_lagernvs_views(
                feature,
                dataset_source=dataset_source,
                valid_target_chunks=(int(chunk),),
                rng=rng,
            )
        except Exception as error:
            errors.append(f"chunk {chunk}: {error}")
            continue
        if int(selection.target_chunk) != int(chunk):
            raise RuntimeError(
                f"frozen draw for chunk {chunk} returned target {selection.target_chunk}"
            )
        selections.append(selection.to_jsonable())
    if not selections:
        detail = "; ".join(errors[:4]) if errors else "no chunks"
        raise RuntimeError(f"no frozen identity selections could be drawn ({detail})")
    return selections


def time_order(raw_frames) -> np.ndarray:
    return np.argsort(np.asarray(raw_frames), kind="stable")


def views_from_selection(feature, selection: LagerNVSSamplingSelection, *, height: int, width: int):
    """Return source views in time order and the four target cameras in slot order."""

    poses = torch.as_tensor(feature["camera_pose_rel_video_c2w"], dtype=torch.float32).cpu().numpy()
    k_norm = torch.as_tensor(feature["camera_K_norm"], dtype=torch.float32).cpu().numpy()

    def collect(indices):
        c2ws = []
        intrs = []
        for chunk, slot in indices:
            c2ws.append(np.asarray(poses[int(chunk), int(slot)], np.float32))
            intrs.append(denormalize_intrinsics(k_norm[int(chunk), int(slot)], height, width))
        return c2ws, intrs

    source_c2ws, source_intrs = collect(selection.source_indices)
    target_c2ws, target_intrs = collect(selection.target_indices)
    order = time_order(selection.source_raw_frames)
    return {
        "order": order,
        "source_c2ws": [source_c2ws[int(index)] for index in order],
        "source_intrs": [source_intrs[int(index)] for index in order],
        "source_processed_frames": [int(selection.source_processed_frames[int(index)]) for index in order],
        "source_raw_frames": [int(selection.source_raw_frames[int(index)]) for index in order],
        "target_c2ws": target_c2ws,
        "target_intrs": target_intrs,
        "target_processed_frames": [int(frame) for frame in selection.target_processed_frames],
        "target_raw_frames": [int(frame) for frame in selection.target_raw_frames],
    }


def take_frames(stack: np.ndarray, frame_ids: list[int], kind: str) -> list[np.ndarray]:
    if stack.ndim < 1:
        raise ValueError(f"{kind} array must be indexed by frame")
    frames = []
    for frame_id in frame_ids:
        if frame_id < 0 or frame_id >= stack.shape[0]:
            raise IndexError(
                f"{kind} frame {frame_id} is outside [0,{stack.shape[0]})"
            )
        frames.append(np.asarray(stack[frame_id]))
    return frames


@torch.no_grad()
def pull_push_inpaint(rgb_chw: torch.Tensor, mask_hw: torch.Tensor) -> torch.Tensor:
    """Fill ``mask_hw == 0`` holes in ``rgb_chw [3,H,W]`` via multiscale average-pyramid pull-push.

    Observed pixels (``mask_hw > 0``) stay untouched; hole pixels receive a smooth boundary-consistent
    extrapolation from surrounding valid regions so the 8x8 Wan VAE receptive field never sees a black
    ``(0,0,0)`` step edge at visibility boundaries.
    """
    valid = (mask_hw > 0.5).to(dtype=rgb_chw.dtype)[None, None]  # [1,1,H,W]
    if bool(valid.all()):
        return rgb_chw
    if not bool(valid.any()):
        return torch.full_like(rgb_chw, 128.0)

    x = rgb_chw[None] * valid  # [1,3,H,W]
    w = valid
    pyr_x = [x]
    pyr_w = [w]
    for _ in range(6):
        if pyr_x[-1].shape[-2] < 2 or pyr_x[-1].shape[-1] < 2:
            break
        ks_h = 2 if pyr_x[-1].shape[-2] >= 2 else 1
        ks_w = 2 if pyr_x[-1].shape[-1] >= 2 else 1
        nx = torch.nn.functional.avg_pool2d(pyr_x[-1], (ks_h, ks_w), stride=(ks_h, ks_w))
        nw = torch.nn.functional.avg_pool2d(pyr_w[-1], (ks_h, ks_w), stride=(ks_h, ks_w))
        pyr_x.append(nx)
        pyr_w.append(nw)

    # Coarseest level fallback to global valid mean
    valid_sum = w.sum().clamp_min(1.0)
    global_mean = (x.sum(dim=(-2, -1), keepdim=True) / valid_sum)
    cur = torch.where(pyr_w[-1] > 1e-5, pyr_x[-1] / pyr_w[-1].clamp_min(1e-5), global_mean)

    for lvl in range(len(pyr_x) - 2, -1, -1):
        h_l, w_l = pyr_x[lvl].shape[-2:]
        up = torch.nn.functional.interpolate(cur, size=(h_l, w_l), mode="bilinear", align_corners=False)
        wl = pyr_w[lvl]
        xl = pyr_x[lvl] / wl.clamp_min(1e-5)
        cur = torch.where(wl > 1e-4, xl, up)

    out = torch.where(valid > 0.5, rgb_chw[None], cur)[0]
    return out.clamp(0.0, 255.0)


@torch.no_grad()
def encode_canvases(
    vae,
    canvases: list[np.ndarray],
    device: torch.device,
    *,
    masks: list[np.ndarray] | None = None,
    inpaint_holes: bool = False,
) -> torch.Tensor:
    """Encode RGB canvases (4 or 9 frames) independently into standardized ``[16,T,48,80]`` latents."""

    t_len = len(canvases)
    if t_len not in (4, 9):
        raise ValueError(f"expected 4 or 9 canvases, got {t_len}")
    if masks is not None and len(masks) != t_len:
        raise ValueError(f"masks length {len(masks)} != canvases length {t_len}")
    mean = torch.as_tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, 16, 1, 1, 1)
    std = torch.as_tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(1, 16, 1, 1, 1)
    if mean.shape != (1, 16, 1, 1, 1) or std.shape != mean.shape or bool((std <= 0).any()):
        raise ValueError("Wan VAE latents_mean/latents_std are invalid")
    weight_dtype = next(vae.parameters()).dtype
    latents = []
    for idx, canvas in enumerate(canvases):
        image = np.asarray(canvas)
        if image.shape != (384, 640, 3):
            raise ValueError(f"canvas must be 384x640x3, got {image.shape}")
        rgb = torch.from_numpy(image).permute(2, 0, 1).to(device=device, dtype=torch.float32)
        if inpaint_holes and masks is not None:
            m_t = torch.from_numpy(np.asarray(masks[idx], dtype=bool)).to(device=device)
            rgb = pull_push_inpaint(rgb, m_t)
        rgb = rgb.div(255.0).mul(2.0).sub(1.0).view(1, 3, 1, 384, 640)
        raw = vae.encode(rgb.to(dtype=weight_dtype)).latent_dist.mode()
        if tuple(raw.shape) != (1, 16, 1, 48, 80):
            raise RuntimeError(f"VAE encode returned {tuple(raw.shape)}")
        latents.append((raw.float() - mean) / std)
    encoded = torch.cat(latents, dim=2)[0].contiguous().cpu()
    if tuple(encoded.shape) != (16, t_len, 48, 80):
        raise RuntimeError(f"encoded memory shape {tuple(encoded.shape)}")
    if not torch.isfinite(encoded).all():
        raise FloatingPointError("encoded memory contains NaN or Inf")
    return encoded


@torch.no_grad()
def downsample_masks(masks: list[np.ndarray]) -> torch.Tensor:
    """Average-pool pixel masks ``[H=384, W=640]`` by 8x8 into soft latent coverage ``[1,T,48,80]`` in ``[0,1]``."""
    tensors = []
    for m in masks:
        arr = np.asarray(m, dtype=np.float32)
        if arr.shape != (384, 640):
            raise ValueError(f"mask must be 384x640, got {arr.shape}")
        tensors.append(torch.from_numpy(arr))
    stack = torch.stack(tensors, dim=0)[:, None]  # [T,1,384,640]
    pooled = torch.nn.functional.avg_pool2d(stack, kernel_size=8, stride=8)  # [T,1,48,80]
    return pooled.permute(1, 0, 2, 3).contiguous().to(dtype=torch.float16)  # [1,T,48,80]


@torch.no_grad()
def decode_latents(vae, latents: torch.Tensor, device: torch.device) -> list[np.ndarray]:
    """Decode standardized latents one frame at a time. ``latents`` is [16,T,48,80]."""

    tensor = torch.as_tensor(latents).detach()
    if tensor.ndim != 4 or tensor.shape[0] != 16:
        raise ValueError(f"latents must be [16,T,48,80], got {tuple(tensor.shape)}")
    mean = torch.as_tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, 16, 1, 1, 1)
    std = torch.as_tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(1, 16, 1, 1, 1)
    weight_dtype = next(vae.parameters()).dtype
    frames = []
    for view in range(tensor.shape[1]):
        raw = tensor[:, view : view + 1].to(device=device, dtype=torch.float32).unsqueeze(0)
        raw = raw * std + mean
        decoded = vae.decode(raw.to(dtype=weight_dtype), return_dict=False)[0]
        if decoded.shape[-2:] != (384, 640):
            raise RuntimeError(f"VAE decode returned {tuple(decoded.shape)}")
        image = decoded[0, :, 0].float()
        rgb = ((image + 1.0) * 0.5).clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
        frames.append(np.round(rgb * 255.0).astype(np.uint8))
    return frames

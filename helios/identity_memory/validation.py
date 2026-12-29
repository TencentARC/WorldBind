"""DL3DV generation validation with a selectable memory source.

Each case is a held-out DL3DV video: the first ground-truth frame, the
recorded camera trajectory and the stored prompt embedding drive a multi-chunk
Helios generation, and the output is scored against the ground-truth chunks.

Memory modes:

- ``identity``: the precomputed identity memory4 of each target chunk (the
  training cache, built from ground-truth frames).
- ``identity_causal``: strictly causal identity memory4 (only earlier chunks'
  write anchors ``(0, 4, 8)`` are written before reading target slots
  ``(2, 4, 6, 8)``; none of the 9 sampled source frames are added).
- ``repencoder``: native Helios, RepEncoder on the generated history.
- ``repencoder_gt``: RepEncoder on the ground-truth history, the input it sees
  during training.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import torch

from helios.dataset.storage_io import load_torch_pt, read_json, storage_join, path_exists
from helios.identity_memory.contract import (
    load_frozen_catalog,
    load_precomputed_memory4,
    load_precomputed_memory_bundle,
)
from helios.ucpe.camera_geometry import compute_fov_from_fx_xi

MEMORY_MODES = ("identity", "identity_causal", "repencoder", "repencoder_gt")
CAUSAL_IDENTITY_CFG = {
    "write_mode": "identity", "view_update": "latest", "identity_read": "warp",
    "claim_seed": "corr", "match_fallback": True, "spawn_bind_kf": True,
    "match_keyframes": 6, "corr_gate": "split", "corr_fb_px": 2.0,
    "read_source": "vote", "read_fill": "nonkf_patch", "read_finer": True,
    "disk_clamp": 0.05, "depth_close_px": 7, "depth_close_rel": 0.08,
    "edge_spawn": "fg",
}
LATENTS_PER_CHUNK = 9
FRAMES_PER_CHUNK = 33
TEMPORAL_STRIDE = 4
WIDTH = 640
PROMPT_TOKENS = 512


@dataclass
class ValidationCase:
    video_id: str
    chunks: int
    gt_latents: torch.Tensor  # [1,16,chunks*9,48,80] standardized
    pose_local: torch.Tensor  # [1,chunks*33,4,4] chunk-relative c2w (UCPE input)
    pose_global: torch.Tensor  # [1,chunks*33,4,4] video-relative metric c2w (retrieval)
    x_fov: float
    prompt_embeds: torch.Tensor  # [1,512,4096]
    catalog: dict[int, dict]


def expand_anchor_poses(anchors: torch.Tensor) -> torch.Tensor:
    """``[C,9,4,4]`` latent-anchor poses to ``[C*33,4,4]`` frame poses.

    Anchor ``j`` of chunk ``c`` sits at frame ``c*33 + 4j``; the frames between
    two anchors repeat the earlier one. Helios only reads frames ``c*33 + 4j``.
    """

    chunks = int(anchors.shape[0])
    local = torch.arange(FRAMES_PER_CHUNK) // TEMPORAL_STRIDE
    index = local.clamp(max=LATENTS_PER_CHUNK - 1)
    return anchors[:, index].reshape(chunks * FRAMES_PER_CHUNK, 4, 4).contiguous()


def _homogeneous(pose: torch.Tensor) -> torch.Tensor:
    pose = torch.as_tensor(pose, dtype=torch.float32)
    if pose.shape[-2:] == (4, 4):
        return pose
    bottom = torch.zeros(*pose.shape[:-2], 1, 4, dtype=pose.dtype)
    bottom[..., 0, 3] = 1.0
    return torch.cat([pose[..., :3, :4], bottom], dim=-2)


def select_validation_videos(split_json: str, feature_root: str, memory_root: str, count: int, chunks: int) -> list[str]:
    """The first ``count`` split validation videos whose cache covers chunks ``1..chunks-1``."""

    split = read_json(split_json)
    wanted = set(range(1, int(chunks)))
    picked = []
    for video_id in split["val_videos"]:
        if len(picked) >= int(count):
            break
        if not path_exists(storage_join(memory_root, video_id, "DONE")):
            continue
        if not path_exists(storage_join(feature_root, f"{video_id}.pt")):
            continue
        covered = {int(entry["target_chunk"]) for entry in load_frozen_catalog(memory_root, video_id)}
        if wanted <= covered:
            picked.append(video_id)
    if len(picked) < int(count):
        raise RuntimeError(f"only {len(picked)} validation videos cover chunks 1..{int(chunks) - 1}, wanted {count}")
    return picked


def load_validation_case(feature_root: str, memory_root: str, video_id: str, chunks: int) -> ValidationCase:
    data = load_torch_pt(storage_join(feature_root, f"{video_id}.pt"), map_location="cpu", weights_only=False)
    latents = torch.as_tensor(data["vae_latent"])
    if latents.shape[0] < chunks:
        raise RuntimeError(f"{video_id} has {latents.shape[0]} chunks, validation needs {chunks}")
    valid = torch.as_tensor(data["camera_valid_mask"]).bool()[:chunks]
    if not bool(valid.all()):
        raise RuntimeError(f"{video_id} has invalid cameras in chunks 0..{chunks - 1}")
    gt = latents[:chunks].to(torch.float32)  # [C,16,9,48,80]
    gt = gt.permute(1, 0, 2, 3, 4).reshape(1, 16, chunks * LATENTS_PER_CHUNK, *gt.shape[-2:]).contiguous()

    pose_chunk = _homogeneous(torch.as_tensor(data["camera_pose_rel_chunk_c2w"])[:chunks])
    pose_video = _homogeneous(torch.as_tensor(data["camera_pose_rel_video_c2w"])[:chunks])
    k_norm = torch.as_tensor(data["camera_K_norm"], dtype=torch.float32)
    fx = float(k_norm[1, 0, 0]) * WIDTH
    x_fov = float(compute_fov_from_fx_xi(fx=fx, xi=0.0, width=WIDTH).item())

    embed = torch.as_tensor(data["prompt_embed"], dtype=torch.float32)[:PROMPT_TOKENS]
    padded = embed.new_zeros(PROMPT_TOKENS, embed.shape[-1])
    padded[: embed.shape[0]] = embed

    catalog = {int(entry["target_chunk"]): entry for entry in load_frozen_catalog(memory_root, video_id)}
    return ValidationCase(
        video_id=video_id,
        chunks=int(chunks),
        gt_latents=gt,
        pose_local=expand_anchor_poses(pose_chunk).unsqueeze(0),
        pose_global=expand_anchor_poses(pose_video).unsqueeze(0),
        x_fov=x_fov,
        prompt_embeds=padded.unsqueeze(0),
        catalog=catalog,
    )


def pack_masked_memory(memory: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Concatenate a ``[1,T,H,W]`` coverage mask onto ``[16,T,H,W]`` latents."""

    mask = mask.to(dtype=memory.dtype)
    if mask.shape[0] != 1 or tuple(mask.shape[1:]) != tuple(memory.shape[1:]):
        raise ValueError(f"mask {tuple(mask.shape)} does not match memory {tuple(memory.shape)}")
    return torch.cat([memory, mask], dim=0)


def pack_memory_add(memory9: torch.Tensor, mask9: torch.Tensor) -> torch.Tensor:
    """Build the 17-channel residual ``[memory9 * mask9, mask9]``."""

    mask9 = mask9.to(dtype=memory9.dtype)
    if tuple(memory9.shape) != (16, 9, 48, 80) or tuple(mask9.shape) != (1, 9, 48, 80):
        raise ValueError(
            f"memory_add inputs must be memory9 [16,9,48,80] and mask9 [1,9,48,80], "
            f"got {tuple(memory9.shape)} and {tuple(mask9.shape)}"
        )
    return torch.cat([memory9 * mask9, mask9], dim=0)


class CachedIdentityMemoryProvider:
    """Serve the cached memory of each target chunk. Ignores the generated history."""

    def __init__(
        self,
        memory_root: str,
        case: ValidationCase,
        *,
        slots: int = 4,
        use_mask: bool = False,
        inject_mode: str = "concat",
    ):
        self.memory_root = memory_root
        self.case = case
        self.slots = int(slots)
        self.use_mask = bool(use_mask)
        self.inject_mode = str(inject_mode)
        self.memory4: dict[int, torch.Tensor] = {}
        self.last_memory_add: torch.Tensor | None = None

    def render_memory(self, *, generated_latents, recent_latents, camera_control_panshot, chunk_index,
                      num_latent_frames_per_chunk, vae_scale_factor_temporal, generator=None):
        entry = self.case.catalog.get(int(chunk_index))
        if entry is None:
            raise RuntimeError(f"{self.case.video_id} has no cached memory4 for chunk {chunk_index}")
        needs_bundle = self.use_mask or self.slots == 9 or self.inject_mode in ("add", "add_only")
        if not needs_bundle:
            memory4 = load_precomputed_memory4(
                self.memory_root, self.case.video_id, entry["source_indices"], int(chunk_index)
            )
            self.memory4[int(chunk_index)] = memory4
            self.last_memory_add = None
            return memory4.unsqueeze(0).to(device=generated_latents.device, dtype=generated_latents.dtype)

        load_slots = 9 if self.slots == 9 or self.inject_mode in ("add", "add_only") else 4
        bundle = load_precomputed_memory_bundle(
            self.memory_root,
            self.case.video_id,
            entry["source_indices"],
            int(chunk_index),
            slots=load_slots,
            load_mask=True,
        )
        self.memory4[int(chunk_index)] = bundle["memory4"]
        if self.inject_mode == "concat" and self.slots == 9:
            memory = bundle["memory9"]
            mask = bundle["mask9"]
        else:
            memory = bundle["memory4"]
            mask = bundle["mask4"]
        if self.use_mask:
            memory = pack_masked_memory(memory, mask)
        if self.inject_mode in ("add", "add_only"):
            added = pack_memory_add(bundle["memory9"], bundle["mask9"])
            self.last_memory_add = added.unsqueeze(0).to(
                device=generated_latents.device, dtype=generated_latents.dtype
            )
        else:
            self.last_memory_add = None
        return memory.unsqueeze(0).to(device=generated_latents.device, dtype=generated_latents.dtype)


class CausalIdentityMemoryProvider:
    """Serve strictly causal identity ``memory4`` built only from earlier chunks."""

    def __init__(self, memory4_by_chunk: dict[int, torch.Tensor]):
        self.memory4: dict[int, torch.Tensor] = {
            int(k): v.detach().to(device="cpu", dtype=torch.float32).contiguous()
            for k, v in memory4_by_chunk.items()
        }

    def render_memory(self, *, generated_latents, recent_latents, camera_control_panshot, chunk_index,
                      num_latent_frames_per_chunk, vae_scale_factor_temporal, generator=None):
        chunk = int(chunk_index)
        if chunk not in self.memory4:
            raise RuntimeError(f"causal identity provider has no memory4 for chunk {chunk}")
        return self.memory4[chunk].unsqueeze(0).to(device=generated_latents.device, dtype=generated_latents.dtype)


def build_causal_identity_memory4(
    feature: dict,
    depth_payload: dict,
    vae,
    flow_fn,
    device,
    *,
    video_id: str,
    chunks: int,
    write_slots: tuple[int, ...] = (0, 4, 8),
    decode_memory: bool = True,
    read_disocclusion: str = "legacy",
) -> dict[int, dict]:
    """Build strictly causal identity ``memory4`` for chunks ``1..chunks-1``.

    Before reading target slots ``(2, 4, 6, 8)`` of chunk ``c``, the map holds
    only ``write_slots`` of chunks ``0..c-1``. The 9 sampled RepEncoder source
    frames are never written. After chunk ``c`` is read, its own ``write_slots``
    are written into the map for later chunks.
    """

    from helios.identity_memory.depth_scale import chunk_scale_factors
    from helios.identity_memory.preprocess_lib import decode_latents, encode_canvases
    from helios.identity_memory.sources import denormalize_intrinsics
    from helios.identity_memory.stream_depth import HEIGHT, anchor_frames, decode_chunk, resize_depth
    from helios.identity_memory.stream_memory import (
        DA3_HEIGHT,
        DA3_WIDTH,
        TARGET_SLOTS,
        _as_numpy_depth,
        normalization_scale,
        scaled_c2w,
    )
    from helios.identity_memory.surfel_map import SurfelConfig, SurfelMap

    device = torch.device(device)
    chunks = int(chunks)
    latents = torch.as_tensor(feature["vae_latent"])[:chunks]
    poses = torch.as_tensor(feature["camera_pose_rel_video_c2w"], dtype=torch.float32)[:chunks].cpu().numpy()
    k_norm = torch.as_tensor(feature["camera_K_norm"], dtype=torch.float32)[:chunks].cpu().numpy()
    valid = torch.as_tensor(feature["camera_valid_mask"]).bool()[:chunks].cpu().numpy()
    depth = _as_numpy_depth(depth_payload)[:chunks]
    if int(latents.shape[0]) < chunks or int(depth.shape[0]) < chunks:
        raise RuntimeError(f"{video_id} has fewer than {chunks} chunks")

    scale, _ = normalization_scale(depth[0])
    chunk_scale, _ = chunk_scale_factors(depth, poses, k_norm, valid)
    sx, sy = WIDTH / DA3_WIDTH, HEIGHT / DA3_HEIGHT
    anchors = [anchor_frames(decode_chunk(vae, latents[c], device)) for c in range(chunks)]

    def view_arrays(c: int, s: int):
        rgb = np.ascontiguousarray(anchors[c][s])
        d = resize_depth(np.asarray(depth[c, s], np.float32))
        d = np.ascontiguousarray(d * np.float32(scale * float(chunk_scale[c])))
        pose = scaled_c2w(poses[c, s], scale)
        fx, fy, cx, cy = (float(v) for v in denormalize_intrinsics(k_norm[c, s], HEIGHT, WIDTH))
        intr = np.asarray([fx * sx, fy * sy, cx * sx, cy * sy], np.float64)
        return rgb, d, pose, intr

    surfel_cfg = {**CAUSAL_IDENTITY_CFG, "read_disocclusion": str(read_disocclusion)}
    memory = SurfelMap(flow_fn, HEIGHT, WIDTH, SurfelConfig(**surfel_cfg), device=device)
    out: dict[int, dict] = {}
    for c in range(chunks):
        if c >= 1:
            _rgb0, _d0, anchor_pose, anchor_intr = view_arrays(c, 0)
            if str(read_disocclusion) in ("surface_s0", "surface_s0_recent"):
                memory.prepare_read_anchor(anchor_pose, anchor_intr)
            elif str(read_disocclusion) in ("mesh_s0", "mesh_s0_recent"):
                memory.prepare_read_mesh_anchor(anchor_pose, anchor_intr)

            canvases, masks, confidence, bridges, cov = [], [], [], [], []
            for s in TARGET_SLOTS:
                if not bool(valid[c, s]):
                    raise RuntimeError(f"{video_id} target {(c, s)} camera is invalid")
                _rgb, _d, pose, intr = view_arrays(c, s)
                read = memory.read(pose, intr)
                rgb_u8 = np.asarray(read["rgb"], dtype=np.uint8)
                mask_b = np.asarray(read["mask"], dtype=bool)
                canvases.append(rgb_u8)
                masks.append(mask_b)
                confidence.append(np.asarray(read.get("confidence", mask_b), dtype=np.float32))
                bridges.append(np.asarray(read.get("bridge", np.zeros_like(mask_b)), dtype=bool))
                cov.append(float(mask_b.mean()))
            mem4 = encode_canvases(vae, canvases, device)
            decoded = decode_latents(vae, mem4, device) if decode_memory else None
            out[c] = {
                "memory4": mem4,
                "raw_rgb": canvases,
                "mask": masks,
                "confidence": confidence,
                "bridge": bridges,
                "coverage": cov,
                "read_disocclusion": str(read_disocclusion),
                "anchor_stats": dict(memory.read_anchor_stats),
                "decoded": decoded,
                "history_frames": len(memory.frames),
                "surfels": int(memory.size),
            }
        for s in write_slots:
            if bool(valid[c, int(s)]):
                rgb, d, pose, intr = view_arrays(c, int(s))
                memory.write(rgb, d, pose, intr)
    del memory
    return out


class GroundTruthHistoryProvider:
    """Run an inner provider on the ground-truth latent history instead of the generated one."""

    def __init__(self, inner, case: ValidationCase):
        self.inner = inner
        self.case = case

    def render_memory(self, *, generated_latents, recent_latents, chunk_index, **kwargs):
        length = int(chunk_index) * LATENTS_PER_CHUNK
        history = self.case.gt_latents[:, :, :length].to(device=generated_latents.device, dtype=generated_latents.dtype)
        return self.inner.render_memory(
            generated_latents=history, recent_latents=history[:, :, -1:], chunk_index=chunk_index, **kwargs
        )

    def finalize_generated_chunk(self, **kwargs):
        finalize = getattr(self.inner, "finalize_generated_chunk", None)
        if callable(finalize):
            finalize(**kwargs)


def provider_memory4(provider) -> dict[int, torch.Tensor]:
    """Standardized ``[16,4,48,80]`` memory4 per chunk that a provider produced."""

    seen: set[int] = set()
    current = provider
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (CachedIdentityMemoryProvider, CausalIdentityMemoryProvider)):
            return dict(current.memory4)
        captures = getattr(current, "render_captures", None)
        if captures:
            return {
                int(capture.record.chunk_index): capture.memory4_std[0].float()
                for capture in captures
            }
        current = getattr(current, "inner", None)
    return {}


def psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    mse = float(np.mean((pred.astype(np.float64) - gt.astype(np.float64)) ** 2))
    return float("inf") if mse == 0.0 else float(10.0 * np.log10(255.0 ** 2 / mse))


def chunk_psnr(generated: np.ndarray, gt: np.ndarray, chunks: int) -> list[float]:
    """PSNR per 33-frame chunk over the frames both videos have."""

    frames = min(len(generated), len(gt))
    out = []
    for chunk in range(chunks):
        lo, hi = chunk * FRAMES_PER_CHUNK, min((chunk + 1) * FRAMES_PER_CHUNK, frames)
        out.append(psnr(generated[lo:hi], gt[lo:hi]) if hi > lo else float("nan"))
    return out


def write_metrics(path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

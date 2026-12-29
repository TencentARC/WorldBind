from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping, Sequence

import torch

from .camera import RAY_HW
from .retrieval import (
    CoverageRetrievalUnavailable,
    LatentSparseSfmBank,
)
from .model import RepEncoder


NUM_LATENT_FRAMES_PER_CHUNK = 9
VAE_SCALE_FACTOR_TEMPORAL = 4
WINDOW_NUM_FRAMES = 33
TARGET_SLOTS = (2, 4, 6, 8)
RECENT_LOCAL_SLOT = 8
EXPECTED_LATENT_CHW = (16, 48, 80)
SPARSE_SFM_HISTORY_BUDGET = 8


@dataclass(frozen=True)
class LagerNVSInferenceProviderConfig:
    """Fixed Sparse-SfM retrieval parameters for one online trajectory."""

    seed: int = 0
    sparse_sfm_horizontal_fov_degrees: float = 90.0
    sparse_sfm_vertical_fov_degrees: float = 90.0
    sparse_sfm_patch_size: int = 2
    sparse_sfm_reference_offset: int = NUM_LATENT_FRAMES_PER_CHUNK
    fov_coverage_near_m: float = 0.1
    fov_coverage_far_m: float = 30.0
    near_zero_baseline_m: float = 0.05

    def __post_init__(self) -> None:
        if int(self.seed) < 0:
            raise ValueError("seed must be non-negative")
        for name in (
            "sparse_sfm_horizontal_fov_degrees",
            "sparse_sfm_vertical_fov_degrees",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 < value < 180.0:
                raise ValueError(f"{name} must be finite and in (0, 180)")
        if int(self.sparse_sfm_patch_size) != 2:
            raise ValueError("the audited Sparse-SfM contract requires patch_size=2")
        if int(self.sparse_sfm_reference_offset) != NUM_LATENT_FRAMES_PER_CHUNK:
            raise ValueError("the audited Sparse-SfM contract requires reference_offset=9")
        if not math.isfinite(float(self.fov_coverage_near_m)) or float(
            self.fov_coverage_near_m
        ) <= 0:
            raise ValueError("fov_coverage_near_m must be finite and positive")
        if not math.isfinite(float(self.fov_coverage_far_m)) or float(
            self.fov_coverage_far_m
        ) <= float(self.fov_coverage_near_m):
            raise ValueError("fov_coverage_far_m must be finite and greater than near")
        if not math.isfinite(float(self.near_zero_baseline_m)) or float(
            self.near_zero_baseline_m
        ) < 0:
            raise ValueError("near_zero_baseline_m must be finite and non-negative")


@dataclass(frozen=True)
class LagerNVSInferenceBatchSelection:
    """CPU-only audit record for one strict source9/target4 selection."""

    batch_index: int
    mode: str
    retrieval_backend: str
    source_indices: tuple[tuple[int, int], ...]
    source_flat_indices: tuple[int, ...]
    source_raw_frames: tuple[int, ...]
    target_indices: tuple[tuple[int, int], ...]
    target_raw_frames: tuple[int, ...]
    selected_history_flat_indices: tuple[int, ...]
    source_unique_parent_count: int
    retrieval_diagnostics: Mapping[str, Any]

    def to_jsonable(self) -> dict[str, Any]:
        value = asdict(self)
        value["source_indices"] = [list(index) for index in self.source_indices]
        value["target_indices"] = [list(index) for index in self.target_indices]
        value["retrieval_diagnostics"] = dict(self.retrieval_diagnostics)
        return value


@dataclass(frozen=True)
class LagerNVSInferenceRenderRecord:
    chunk_index: int
    pose_key: str
    window_num_frames: int
    target_slots: tuple[int, ...]
    legacy_memory_fallback_disabled: bool
    source_retrieval_fallback_policy: str
    selections: tuple[LagerNVSInferenceBatchSelection, ...]

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "chunk_index": self.chunk_index,
            "pose_key": self.pose_key,
            "window_num_frames": self.window_num_frames,
            "target_slots": list(self.target_slots),
            "legacy_memory_fallback_disabled": self.legacy_memory_fallback_disabled,
            "source_retrieval_fallback_policy": self.source_retrieval_fallback_policy,
            "selections": [selection.to_jsonable() for selection in self.selections],
        }


@dataclass(frozen=True)
class LagerNVSInferenceRenderCapture:
    """Detached tensors used only by inference/validation visualizations."""

    record: LagerNVSInferenceRenderRecord
    source9_std: torch.Tensor
    memory4_std: torch.Tensor
    source_c2w_metric: torch.Tensor
    target_c2w_metric: torch.Tensor
    current9_std: torch.Tensor | None = None


def _as_global_metric_c2w(
    camera_control_panshot: Mapping[str, Any],
    *,
    batch_size: int,
) -> tuple[torch.Tensor, str]:
    if not isinstance(camera_control_panshot, Mapping):
        raise TypeError("camera_control_panshot must be a mapping")
    pose_key = "retrieval_pose"
    if camera_control_panshot.get(pose_key) is None:
        raise KeyError(
            "Sparse-SfM/LagerNVS inference requires an independent global metric "
            "camera_control_panshot['retrieval_pose']; UCPE pose fallback is disabled"
        )
    pose = torch.as_tensor(camera_control_panshot[pose_key])
    if pose.ndim == 3:
        pose = pose.unsqueeze(0)
    if pose.ndim != 4 or tuple(pose.shape[-2:]) not in {(3, 4), (4, 4)}:
        raise ValueError(
            f"{pose_key} must be [B,F,3,4] or [B,F,4,4], got {tuple(pose.shape)}"
        )
    if not torch.is_floating_point(pose):
        raise TypeError(f"{pose_key} must be floating point")
    pose = pose.to(dtype=torch.float32)
    if not torch.isfinite(pose).all():
        raise FloatingPointError(f"{pose_key} contains NaN or Inf")
    if pose.shape[-2:] == (3, 4):
        bottom = torch.zeros(*pose.shape[:-2], 1, 4, device=pose.device, dtype=pose.dtype)
        bottom[..., 0, 3] = 1.0
        pose = torch.cat([pose, bottom], dim=-2)
    else:
        expected_bottom = pose.new_tensor((0.0, 0.0, 0.0, 1.0)).expand(
            *pose.shape[:-2], 4
        )
        if not torch.allclose(pose[..., 3, :], expected_bottom, atol=1e-5, rtol=0):
            raise ValueError(f"{pose_key} has invalid homogeneous bottom rows")
    if pose.shape[0] != batch_size:
        raise ValueError(
            f"{pose_key} batch {pose.shape[0]} does not match Helios latent batch {batch_size}"
        )
    if batch_size != 1:
        raise ValueError("strict online Sparse-SfM retrieval currently supports batch_size=1")
    if pose.shape[1] % WINDOW_NUM_FRAMES:
        raise ValueError(
            f"retrieval_pose length must contain complete {WINDOW_NUM_FRAMES}-frame chunks, "
            f"got {pose.shape[1]}"
        )
    return pose, pose_key


def _anchor_raw_frames(num_chunks: int) -> torch.Tensor:
    return torch.as_tensor(
        [
            chunk * WINDOW_NUM_FRAMES + local * VAE_SCALE_FACTOR_TEMPORAL
            for chunk in range(int(num_chunks))
            for local in range(NUM_LATENT_FRAMES_PER_CHUNK)
        ],
        dtype=torch.int64,
    ).reshape(int(num_chunks), NUM_LATENT_FRAMES_PER_CHUNK)


def _fov_visibility_masks_c2w(
    query_poses: torch.Tensor,
    candidate_poses: torch.Tensor,
    *,
    fov_h_deg: float,
    fov_v_deg: float,
    near_m: float,
    far_m: float,
) -> torch.Tensor:
    """Return candidate visibility over sampled target-frustum volume cells."""

    if query_poses.ndim != 3 or tuple(query_poses.shape[-2:]) != (4, 4):
        raise ValueError(f"query_poses must be [T,4,4], got {tuple(query_poses.shape)}")
    if candidate_poses.ndim != 3 or tuple(candidate_poses.shape[-2:]) != (4, 4):
        raise ValueError(
            f"candidate_poses must be [C,4,4], got {tuple(candidate_poses.shape)}"
        )
    if query_poses.device != candidate_poses.device:
        raise ValueError("query and candidate poses must share one device")
    if not torch.isfinite(query_poses).all() or not torch.isfinite(candidate_poses).all():
        raise ValueError("query or candidate poses contain NaN or Inf")

    device = query_poses.device
    dtype = torch.float32
    queries = query_poses.to(dtype=dtype)
    candidates = candidate_poses.to(dtype=dtype)
    num_side = 10
    z_samples = torch.linspace(near_m, far_m, num_side, device=device, dtype=dtype)
    x_samples = torch.linspace(-1.0, 1.0, num_side, device=device, dtype=dtype)
    y_samples = torch.linspace(-1.0, 1.0, num_side, device=device, dtype=dtype)
    grid_x, grid_y, grid_z = torch.meshgrid(
        x_samples, y_samples, z_samples, indexing="ij"
    )
    tan_h = math.tan(math.radians(float(fov_h_deg)) / 2.0)
    tan_v = math.tan(math.radians(float(fov_v_deg)) / 2.0)
    points_cam = torch.stack(
        [
            grid_x.reshape(-1) * grid_z.reshape(-1) * tan_h,
            grid_y.reshape(-1) * grid_z.reshape(-1) * tan_v,
            grid_z.reshape(-1),
        ],
        dim=0,
    )
    points_world = torch.einsum(
        "tij,jp->tip", queries[:, :3, :3], points_cam
    ) + queries[:, :3, 3:4]
    candidate_rotation_inverse = candidates[:, :3, :3].transpose(1, 2)
    candidate_translation_inverse = -torch.bmm(
        candidate_rotation_inverse, candidates[:, :3, 3:4]
    )
    points_in_candidate = torch.einsum(
        "cij,tjp->ctip", candidate_rotation_inverse, points_world
    ) + candidate_translation_inverse[:, None]
    x, y, z = (
        points_in_candidate[:, :, 0],
        points_in_candidate[:, :, 1],
        points_in_candidate[:, :, 2],
    )
    in_view = (
        (z > near_m)
        & (z < far_m)
        & (x.abs() <= z * tan_h)
        & (y.abs() <= z * tan_v)
    )
    return in_view


def _select_fov_coverage_history(
    *,
    candidate_latents: Sequence[int],
    sparse_selected_latents: Sequence[int],
    recent_latent: int,
    controller_c2w: torch.Tensor,
    target_c2w: torch.Tensor,
    budget: int,
    near_m: float,
    far_m: float,
) -> tuple[tuple[int, ...], dict[str, Any]]:
    """Preserve Sparse-SfM views and greedily fill residual target4 coverage."""

    candidates = tuple(dict.fromkeys(int(value) for value in candidate_latents))
    sparse_selected = tuple(int(value) for value in sparse_selected_latents)
    budget = int(budget)
    if len(candidates) < int(budget):
        raise CoverageRetrievalUnavailable(
            "insufficient_history_for_fov_coverage_fill",
            {"candidate_count": len(candidates), "required": int(budget)},
        )
    candidate_set = set(candidates)
    if len(sparse_selected) > budget or len(set(sparse_selected)) != len(
        sparse_selected
    ):
        raise ValueError(
            f"sparse_selected_latents must be unique and <= {budget}: {sparse_selected}"
        )
    if any(value not in candidate_set for value in sparse_selected):
        raise ValueError("sparse_selected_latents must be a subset of candidate_latents")
    recent_latent = int(recent_latent)
    if recent_latent in candidate_set:
        raise ValueError("recent_latent must not also be a history candidate")
    if recent_latent < 0 or recent_latent >= int(controller_c2w.shape[0]):
        raise IndexError(f"recent_latent {recent_latent} is outside controller poses")

    ray_height, ray_width = RAY_HW
    nominal_focal_px = float(ray_width)
    fov_h_deg = math.degrees(
        2.0 * math.atan((float(ray_width) * 0.5) / nominal_focal_px)
    )
    fov_v_deg = math.degrees(
        2.0 * math.atan((float(ray_height) * 0.5) / nominal_focal_px)
    )
    candidate_tensor = torch.as_tensor(
        candidates, device=controller_c2w.device, dtype=torch.int64
    )
    candidate_poses = controller_c2w.index_select(0, candidate_tensor)
    masks = _fov_visibility_masks_c2w(
        target_c2w,
        candidate_poses,
        fov_h_deg=fov_h_deg,
        fov_v_deg=fov_v_deg,
        near_m=near_m,
        far_m=far_m,
    )
    recent_mask = _fov_visibility_masks_c2w(
        target_c2w,
        controller_c2w[recent_latent : recent_latent + 1],
        fov_h_deg=fov_h_deg,
        fov_v_deg=fov_v_deg,
        near_m=near_m,
        far_m=far_m,
    )[0]
    positions = {latent: position for position, latent in enumerate(candidates)}
    selected = list(sparse_selected)
    covered = recent_mask.clone()
    if selected:
        sparse_positions = torch.as_tensor(
            [positions[value] for value in selected],
            device=masks.device,
            dtype=torch.int64,
        )
        covered |= masks.index_select(0, sparse_positions).any(dim=0)

    available = torch.ones(len(candidates), device=masks.device, dtype=torch.bool)
    if selected:
        available[sparse_positions] = False
    fill_selected: list[int] = []
    residual_new_cell_counts: list[int] = []
    selected_total_cell_counts: list[int] = []
    selected_baseline_m: list[float] = []
    coverage_before_fill = int(covered.sum().item())
    reference_translation = controller_c2w[recent_latent, :3, 3].float()
    candidate_baseline = torch.linalg.vector_norm(
        candidate_poses[:, :3, 3].float() - reference_translation,
        dim=1,
    )
    total_cell_counts = masks.flatten(1).sum(dim=1)
    while len(selected) < budget:
        if not bool(available.any()):
            raise CoverageRetrievalUnavailable(
                "fov_coverage_fill_exhausted",
                {"selected": list(selected), "required": budget},
            )
        new_cell_counts = (masks & ~covered.unsqueeze(0)).flatten(1).sum(dim=1)
        eligible = available & (
            new_cell_counts
            == new_cell_counts.masked_fill(~available, -1).max()
        )
        eligible &= total_cell_counts == total_cell_counts.masked_fill(
            ~eligible, -1
        ).max()
        eligible &= candidate_baseline == candidate_baseline.masked_fill(
            ~eligible, torch.inf
        ).min()
        chosen_position = int(torch.where(eligible)[0][0].item())
        best_latent = candidates[chosen_position]
        best_new_cells = int(new_cell_counts[chosen_position].item())
        best_total_cells = int(total_cell_counts[chosen_position].item())
        best_baseline = float(candidate_baseline[chosen_position].item())
        selected.append(best_latent)
        fill_selected.append(best_latent)
        residual_new_cell_counts.append(best_new_cells)
        selected_total_cell_counts.append(best_total_cells)
        selected_baseline_m.append(best_baseline)
        covered |= masks[chosen_position]
        available[chosen_position] = False

    selected_tuple = tuple(selected)
    if len(selected_tuple) != budget or len(set(selected_tuple)) != budget:
        raise RuntimeError(f"FOV coverage fill did not return {budget} unique views")
    diagnostics = {
        "fallback_backend": "fov_residual_coverage",
        "candidate_indices_global": list(candidates),
        "fixed_context_indices_global": [recent_latent],
        "sparse_selected_indices_global": list(sparse_selected),
        "fill_selected_indices_global": fill_selected,
        "selected_indices_global": list(selected_tuple),
        "sparse_selected_count": len(sparse_selected),
        "fill_selected_count": len(fill_selected),
        "coverage_before_fill_cells": coverage_before_fill,
        "coverage_after_fill_cells": int(covered.sum().item()),
        "target_cell_count": int(covered.numel()),
        "fill_residual_new_cell_counts": residual_new_cell_counts,
        "fill_total_cell_counts": selected_total_cell_counts,
        "fill_baseline_m": selected_baseline_m,
        "target_slots": list(TARGET_SLOTS),
        "fov_horizontal_degrees": fov_h_deg,
        "fov_vertical_degrees": fov_v_deg,
        "fov_near_m": float(near_m),
        "fov_far_m": float(far_m),
    }
    return selected_tuple, diagnostics


class LagerNVSInferenceMemoryProvider:
    """Stateful strict Sparse-SfM provider implementing ``render_memory``."""

    def __init__(
        self,
        runtime: RepEncoder,
        config: LagerNVSInferenceProviderConfig | Mapping[str, Any] | None = None,
        *,
        capture_tensors: bool = False,
    ) -> None:
        if not callable(runtime):
            raise TypeError("runtime must be a callable LagerNVS memory runtime")
        if config is None:
            config = LagerNVSInferenceProviderConfig()
        elif isinstance(config, Mapping):
            config = LagerNVSInferenceProviderConfig(**dict(config))
        if not isinstance(config, LagerNVSInferenceProviderConfig):
            raise TypeError("config must be LagerNVSInferenceProviderConfig or a mapping")
        self.runtime = runtime
        self.config = config
        self.capture_tensors = bool(capture_tensors)
        self.last_render_record: LagerNVSInferenceRenderRecord | None = None
        self.render_records: list[LagerNVSInferenceRenderRecord] = []
        self.render_captures: list[LagerNVSInferenceRenderCapture] = []
        self._bank: LatentSparseSfmBank | None = None
        self._global_pose_latents: torch.Tensor | None = None

    def reset_sequence(self) -> None:
        """Clear one autoregressive sequence before its first rendered memory."""

        if self._bank is not None:
            self._bank.clear()
        self._bank = None
        self._global_pose_latents = None
        self.last_render_record = None
        self.render_records.clear()
        self.render_captures.clear()

    def _validate_latents(
        self,
        generated_latents: torch.Tensor,
        recent_latents: torch.Tensor,
        *,
        chunk_index: int,
    ) -> None:
        if not isinstance(generated_latents, torch.Tensor) or generated_latents.ndim != 5:
            raise TypeError("generated_latents must be a [B,16,T,48,80] torch tensor")
        channels, latent_height, latent_width = EXPECTED_LATENT_CHW
        expected_tail = (
            channels,
            chunk_index * NUM_LATENT_FRAMES_PER_CHUNK,
            latent_height,
            latent_width,
        )
        if tuple(generated_latents.shape[1:]) != expected_tail:
            raise ValueError(
                "generated_latents do not match the complete causal Helios history: "
                f"expected [B,{expected_tail[0]},{expected_tail[1]},{expected_tail[2]},"
                f"{expected_tail[3]}], got {tuple(generated_latents.shape)}"
            )
        expected_recent = (
            generated_latents.shape[0],
            generated_latents.shape[1],
            1,
            generated_latents.shape[3],
            generated_latents.shape[4],
        )
        if not isinstance(recent_latents, torch.Tensor) or tuple(
            recent_latents.shape
        ) != expected_recent:
            raise ValueError(f"recent_latents must be exact recent[-1] with shape {expected_recent}")
        if recent_latents.device != generated_latents.device or recent_latents.dtype != generated_latents.dtype:
            raise ValueError("recent_latents must share generated_latents device and dtype")
        if not torch.is_floating_point(generated_latents):
            raise TypeError("generated_latents must be floating point standardized Wan latents")
        if not torch.isfinite(generated_latents).all():
            raise FloatingPointError("generated_latents contain NaN or Inf")
        if not torch.equal(recent_latents, generated_latents[:, :, -1:, :, :]):
            raise ValueError("recent_latents is not exactly generated_latents recent[-1]")
        runtime_device = getattr(self.runtime, "device", generated_latents.device)
        if torch.device(runtime_device) != generated_latents.device:
            raise ValueError(
                "LagerNVS runtime and Helios latents must share one device; "
                f"runtime={runtime_device}, helios={generated_latents.device}"
            )

    def _initialize_or_validate_bank(
        self,
        *,
        pose: torch.Tensor,
        generated_latents: torch.Tensor,
        chunk_index: int,
    ) -> torch.Tensor:
        total_chunks = int(pose.shape[1] // WINDOW_NUM_FRAMES)
        anchor_raw_frames = _anchor_raw_frames(total_chunks)
        anchor_indices = anchor_raw_frames.reshape(-1).to(device=pose.device)
        global_pose_latents = pose[0].index_select(0, anchor_indices).contiguous()
        if chunk_index == 1:
            self.reset_sequence()
            self._global_pose_latents = global_pose_latents.detach().clone()
            self._bank = LatentSparseSfmBank(
                controller_c2w=self._global_pose_latents,
                horizontal_fov_degrees=float(
                    self.config.sparse_sfm_horizontal_fov_degrees
                ),
                vertical_fov_degrees=float(
                    self.config.sparse_sfm_vertical_fov_degrees
                ),
                latent_channels=int(generated_latents.shape[1]),
                latent_height=int(generated_latents.shape[3]),
                latent_width=int(generated_latents.shape[4]),
                patch_size=int(self.config.sparse_sfm_patch_size),
                reference_offset=int(self.config.sparse_sfm_reference_offset),
                device=generated_latents.device,
            )
        elif self._bank is None or self._global_pose_latents is None:
            raise RuntimeError(
                "Sparse-SfM sequence state is missing before a later chunk; chunk 1 must run first"
            )
        elif not torch.equal(self._global_pose_latents, global_pose_latents):
            raise RuntimeError("global retrieval_pose changed within one autoregressive sequence")
        return anchor_raw_frames

    def _register_missing_history(self, generated_latents: torch.Tensor) -> Mapping[str, Any]:
        if self._bank is None:
            raise RuntimeError("Sparse-SfM bank was not initialized")
        registered = tuple(sorted(int(index) for index in self._bank.descriptors))
        expected_registered = tuple(range(len(registered)))
        if registered != expected_registered:
            raise RuntimeError(f"Sparse-SfM descriptor indices are not contiguous: {registered[:20]}")
        start = len(registered)
        end = int(generated_latents.shape[2])
        if start > end:
            raise RuntimeError("Sparse-SfM bank contains future descriptors")
        if start == end:
            return {
                "added_latents": [],
                "descriptor_frame_count": end,
                "geometry_observation_count": self._bank.geometry_observation_count,
            }
        missing = tuple(range(start, end))
        result = self._bank.add_latents(
            missing,
            generated_latents[:, :, start:end]
            .detach()
            .permute(0, 2, 1, 3, 4)
            .contiguous(),
        )
        return result.to_json()

    def _select_history(
        self,
        *,
        history_length: int,
        target_full_chunk_c2w: torch.Tensor,
        registration: Mapping[str, Any],
    ) -> tuple[tuple[int, ...], str, dict[str, Any]]:
        if self._bank is None:
            raise RuntimeError("Sparse-SfM bank was not initialized")
        recent_index = int(history_length) - 1
        candidates = tuple(range(recent_index))
        if len(candidates) < SPARSE_SFM_HISTORY_BUDGET:
            raise CoverageRetrievalUnavailable(
                "insufficient_strict_history_for_source8",
                {
                    "candidate_count": len(candidates),
                    "required": SPARSE_SFM_HISTORY_BUDGET,
                    "recent_index": recent_index,
                },
            )
        if len(candidates) == SPARSE_SFM_HISTORY_BUDGET:
            # At chunk 1 there is no retrieval degree of freedom: the user's
            # contract explicitly requires all nine latents from chunk zero.
            # Project them for Sparse-SfM diagnostics, but never reject this
            # exact-budget bootstrap in favour of an old memory fallback.
            projection = self._bank.project_frame_masks(
                frame_latents=(*candidates, recent_index),
                target_c2w=target_full_chunk_c2w,
            )
            diagnostics = {
                "method": "latent_sparse_sfm",
                "selection_mode": "exact_budget_bootstrap_all_history",
                "retrieval_backend": "latent_sparse_sfm",
                "candidate_indices_global": list(candidates),
                "fixed_context_indices_global": [recent_index],
                "selected_indices_global": list(candidates),
                "candidate_nonempty": [
                    bool(value) for value in projection.nonempty[:-1].detach().cpu().tolist()
                ],
                "candidate_coverage_weight": [
                    float(value)
                    for value in projection.coverage_weight[:-1].detach().cpu().tolist()
                ],
                "point_observation_count": int(projection.point_observation_count),
                "bearing_observation_count": int(projection.bearing_observation_count),
                "registration": dict(registration),
                "fallback_used": False,
            }
            return candidates, "sparse_sfm_exact_budget_bootstrap", diagnostics
        result = self._bank.select(
            candidate_latents=candidates,
            fixed_context_latents=(recent_index,),
            target_c2w=target_full_chunk_c2w,
            budget=SPARSE_SFM_HISTORY_BUDGET,
        )
        sparse_selected = tuple(int(value) for value in result.selected_latents)
        if len(sparse_selected) > SPARSE_SFM_HISTORY_BUDGET or len(
            set(sparse_selected)
        ) != len(sparse_selected):
            raise RuntimeError(
                f"Sparse-SfM returned an invalid partial selection: {sparse_selected}"
            )
        if any(value not in candidates for value in sparse_selected):
            raise RuntimeError("Sparse-SfM selected a latent outside the history candidates")
        diagnostics = result.to_json()
        diagnostics.update(
            {
                "candidate_indices_global": list(candidates),
                "fixed_context_indices_global": [recent_index],
                "registration": dict(registration),
                "sparse_selected_count": len(sparse_selected),
            }
        )
        if len(sparse_selected) == SPARSE_SFM_HISTORY_BUDGET:
            diagnostics.update(
                {
                    "retrieval_backend": "latent_sparse_sfm",
                    "fallback_used": False,
                    "selected_indices_global": list(sparse_selected),
                }
            )
            return sparse_selected, "sparse_sfm_maximum_coverage", diagnostics

        if self._global_pose_latents is None:
            raise RuntimeError("global retrieval poses are unavailable for FOV coverage fill")
        target_slot_tensor = torch.as_tensor(
            TARGET_SLOTS,
            device=target_full_chunk_c2w.device,
            dtype=torch.int64,
        )
        target4_c2w = target_full_chunk_c2w.index_select(0, target_slot_tensor)
        selected, fill_diagnostics = _select_fov_coverage_history(
            candidate_latents=candidates,
            sparse_selected_latents=sparse_selected,
            recent_latent=recent_index,
            controller_c2w=self._global_pose_latents,
            target_c2w=target4_c2w,
            budget=SPARSE_SFM_HISTORY_BUDGET,
            near_m=float(self.config.fov_coverage_near_m),
            far_m=float(self.config.fov_coverage_far_m),
        )
        sparse_count = len(sparse_selected)
        mode = (
            "sparse_sfm_partial_fov_coverage_fill"
            if sparse_count
            else "fov_coverage_full_fallback"
        )
        diagnostics.update(
            {
                "retrieval_backend": (
                    "latent_sparse_sfm+fov_pose" if sparse_count else "fov_pose"
                ),
                "fallback_used": True,
                "fallback_reason": (
                    "partial_sparse_selection" if sparse_count else "no_sparse_selection"
                ),
                "fallback_trace": fill_diagnostics,
                "selected_indices_global": list(selected),
            }
        )
        return selected, mode, diagnostics

    def render_memory(
        self,
        *,
        generated_latents: torch.Tensor,
        recent_latents: torch.Tensor,
        camera_control_panshot: Mapping[str, Any],
        chunk_index: int,
        num_latent_frames_per_chunk: int,
        vae_scale_factor_temporal: int,
        generator: torch.Generator | Sequence[torch.Generator] | None = None,
    ) -> torch.Tensor:
        """Render standardized memory4 for one non-initial Helios chunk."""

        chunk_index = int(chunk_index)
        if chunk_index <= 0:
            raise ValueError("LagerNVS inference requires chunk_index >= 1")
        if int(num_latent_frames_per_chunk) != NUM_LATENT_FRAMES_PER_CHUNK:
            raise ValueError("LagerNVS inference is fixed to nine latent frames per chunk")
        if int(vae_scale_factor_temporal) != VAE_SCALE_FACTOR_TEMPORAL:
            raise ValueError("LagerNVS inference is fixed to Wan temporal scale factor 4")
        self._validate_latents(generated_latents, recent_latents, chunk_index=chunk_index)

        batch_size = int(generated_latents.shape[0])
        pose, pose_key = _as_global_metric_c2w(
            camera_control_panshot,
            batch_size=batch_size,
        )
        anchor_raw_frames = self._initialize_or_validate_bank(
            pose=pose,
            generated_latents=generated_latents,
            chunk_index=chunk_index,
        )
        if chunk_index >= anchor_raw_frames.shape[0]:
            raise ValueError(
                f"retrieval_pose has only {anchor_raw_frames.shape[0]} complete chunks, "
                f"cannot query chunk {chunk_index}"
            )
        registration = self._register_missing_history(generated_latents)
        target_full_chunk_c2w = self._global_pose_latents[
            chunk_index * NUM_LATENT_FRAMES_PER_CHUNK :
            (chunk_index + 1) * NUM_LATENT_FRAMES_PER_CHUNK
        ]
        selected_history, mode, retrieval_diagnostics = self._select_history(
            history_length=int(generated_latents.shape[2]),
            target_full_chunk_c2w=target_full_chunk_c2w,
            registration=registration,
        )
        if len(selected_history) != SPARSE_SFM_HISTORY_BUDGET or len(
            set(selected_history)
        ) != SPARSE_SFM_HISTORY_BUDGET:
            raise RuntimeError(f"Sparse-SfM did not return eight unique history views: {selected_history}")

        # ``LatentSparseSfmBank.select`` already returns the recommended
        # maximum-coverage order.  Preserve that order as source[1:9]; a
        # second random permutation discards the retrieval ranking.  During
        # the exact-budget bootstrap there is no retrieval choice, so the
        # eight chunk-0 candidates retain their chronological order.
        del generator
        recent_index = int(generated_latents.shape[2]) - 1
        source_flat_indices = (recent_index, *selected_history)
        if len(set(source_flat_indices)) != NUM_LATENT_FRAMES_PER_CHUNK:
            raise RuntimeError(f"source9 is not unique: {source_flat_indices}")
        flat_index_tensor = torch.as_tensor(
            source_flat_indices,
            device=generated_latents.device,
            dtype=torch.int64,
        )
        source_latents = (
            generated_latents.index_select(2, flat_index_tensor)
            .permute(0, 2, 1, 3, 4)
            .contiguous()
        )
        if not torch.equal(source_latents[:, 0], recent_latents[:, :, 0]):
            raise RuntimeError("assembled LagerNVS source[0] differs from Helios recent[-1]")

        source_c2w_metric = self._global_pose_latents.index_select(
            0, flat_index_tensor
        ).unsqueeze(0).to(device=generated_latents.device, dtype=torch.float32)
        target_local_tensor = torch.as_tensor(
            TARGET_SLOTS,
            device=generated_latents.device,
            dtype=torch.int64,
        )
        target_c2w_metric = target_full_chunk_c2w.index_select(
            0, target_local_tensor
        ).unsqueeze(0).to(device=generated_latents.device, dtype=torch.float32)

        memory4 = self.runtime(
            source_latents=source_latents,
            source_c2w_metric=source_c2w_metric,
            target_c2w_metric=target_c2w_metric,
            near_zero_baseline_m=float(self.config.near_zero_baseline_m),
        )
        expected_output = (batch_size, 16, 4, 48, 80)
        if not isinstance(memory4, torch.Tensor) or tuple(memory4.shape) != expected_output:
            raise RuntimeError(
                f"LagerNVS runtime must return standardized memory4 {expected_output}, "
                f"got {None if not isinstance(memory4, torch.Tensor) else tuple(memory4.shape)}"
            )
        if memory4.device != generated_latents.device:
            raise ValueError("LagerNVS memory4 must remain on the Helios latent device")
        if not torch.isfinite(memory4).all():
            raise FloatingPointError("LagerNVS memory4 contains NaN or Inf")
        # RepEncoder computes and merges in FP32. Cast exactly once at the
        # Helios boundary so inserting memory4 cannot promote the complete DiT
        # latent condition away from its configured inference dtype.
        memory4 = memory4.to(dtype=generated_latents.dtype)

        source_indices = tuple(
            (index // NUM_LATENT_FRAMES_PER_CHUNK, index % NUM_LATENT_FRAMES_PER_CHUNK)
            for index in source_flat_indices
        )
        target_indices = tuple((chunk_index, slot) for slot in TARGET_SLOTS)
        selection = LagerNVSInferenceBatchSelection(
            batch_index=0,
            mode=mode,
            retrieval_backend=str(retrieval_diagnostics["retrieval_backend"]),
            source_indices=source_indices,
            source_flat_indices=source_flat_indices,
            source_raw_frames=tuple(
                int(anchor_raw_frames[chunk, local]) for chunk, local in source_indices
            ),
            target_indices=target_indices,
            target_raw_frames=tuple(
                int(anchor_raw_frames[chunk, local]) for chunk, local in target_indices
            ),
            selected_history_flat_indices=selected_history,
            source_unique_parent_count=len({chunk for chunk, _ in source_indices}),
            retrieval_diagnostics=retrieval_diagnostics,
        )
        record = LagerNVSInferenceRenderRecord(
            chunk_index=chunk_index,
            pose_key=pose_key,
            window_num_frames=WINDOW_NUM_FRAMES,
            target_slots=TARGET_SLOTS,
            legacy_memory_fallback_disabled=True,
            source_retrieval_fallback_policy="sparse_then_fov_residual_coverage",
            selections=(selection,),
        )
        self.last_render_record = record
        self.render_records.append(record)
        if self.capture_tensors:
            self.render_captures.append(
                LagerNVSInferenceRenderCapture(
                    record=record,
                    source9_std=source_latents.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
                    memory4_std=memory4.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
                    source_c2w_metric=source_c2w_metric.detach().to(device="cpu", dtype=torch.float32).contiguous(),
                    target_c2w_metric=target_c2w_metric.detach().to(device="cpu", dtype=torch.float32).contiguous(),
                )
            )
        return memory4

    def finalize_generated_chunk(
        self,
        *,
        chunk_index: int,
        current_chunk_latents: torch.Tensor,
    ) -> None:
        """Attach the just-generated current9 scaffold to a visualization trace."""

        if not self.capture_tensors:
            return
        chunk_index = int(chunk_index)
        if chunk_index <= 0:
            return
        expected = (1, 16, NUM_LATENT_FRAMES_PER_CHUNK, 48, 80)
        if not isinstance(current_chunk_latents, torch.Tensor) or tuple(
            current_chunk_latents.shape
        ) != expected:
            raise ValueError(
                f"current_chunk_latents must be standardized current9 {expected}, "
                f"got {None if not isinstance(current_chunk_latents, torch.Tensor) else tuple(current_chunk_latents.shape)}"
            )
        if not self.render_captures:
            raise RuntimeError("no LagerNVS render capture exists for the generated chunk")
        capture = self.render_captures[-1]
        if capture.record.chunk_index != chunk_index:
            raise RuntimeError(
                "LagerNVS capture/current chunk mismatch: "
                f"render={capture.record.chunk_index}, generated={chunk_index}"
            )
        if capture.current9_std is not None:
            raise RuntimeError(f"chunk {chunk_index} was finalized more than once")
        self.render_captures[-1] = replace(
            capture,
            current9_std=current_chunk_latents.detach()
            .to(device="cpu", dtype=torch.bfloat16)
            .contiguous(),
        )


__all__ = [
    "LagerNVSInferenceBatchSelection",
    "LagerNVSInferenceMemoryProvider",
    "LagerNVSInferenceProviderConfig",
    "LagerNVSInferenceRenderCapture",
    "LagerNVSInferenceRenderRecord",
    "NUM_LATENT_FRAMES_PER_CHUNK",
    "RECENT_LOCAL_SLOT",
    "SPARSE_SFM_HISTORY_BUDGET",
    "TARGET_SLOTS",
    "VAE_SCALE_FACTOR_TEMPORAL",
    "WINDOW_NUM_FRAMES",
]

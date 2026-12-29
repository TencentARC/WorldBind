"""Latent-space Sparse-SfM maximum-coverage retrieval.

The module builds sparse tracks directly from VAE latents.  It never decodes
RGB frames and never estimates dense depth:

1. non-overlapping ``2 x 2`` latent patches become normalized descriptors;
2. batched mutual-nearest-neighbour matching gives continuous match weights;
3. known controller poses triangulate matches with translation, while
   numerically same-centre motion is represented by world-space bearings;
4. sparse observations are projected into target views and accumulated with a
   floating-point ``scatter_reduce(amax)`` reliability buffer;
5. memories are selected by hard residual support coverage, with reliability
   used only to rank newly covered cells, then assigned to target slots by
   exhaustive set-preserving matching.

There are deliberately no score, parallax, reprojection, or pixel-count
acceptance thresholds.  Geometry is rejected only for structural reasons
(missing observations, non-finite values, negative depth, or out-of-view
projection).  If fewer than the requested number of candidates have any legal
coverage, :class:`CoverageRetrievalUnavailable` is raised so the caller can
atomically use its trajectory proposal.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import permutations

import torch
import torch.nn.functional as F


_CAMERA_CENTRE_RTOL = 1e-5
_CAMERA_CENTRE_ATOL = 1e-6


class CoverageRetrievalUnavailable(RuntimeError):
    """Raised when sparse latent geometry cannot return a complete selection."""

    def __init__(self, reason: str, diagnostics: Mapping[str, object] | None = None):
        super().__init__(reason)
        self.reason = str(reason)
        self.diagnostics = dict(diagnostics or {})


@dataclass(frozen=True)
class DescriptorMatchBatch:
    """Batched MNN associations from source tokens to target tokens."""

    target_indices: torch.Tensor
    confidence: torch.Tensor
    cosine_similarity: torch.Tensor
    mutual: torch.Tensor

    def __post_init__(self) -> None:
        shape = tuple(self.target_indices.shape)
        for name, value in (
            ("confidence", self.confidence),
            ("cosine_similarity", self.cosine_similarity),
            ("mutual", self.mutual),
        ):
            if tuple(value.shape) != shape:
                raise ValueError(f"{name} shape {tuple(value.shape)} != {shape}")


@dataclass(frozen=True)
class KnownPoseGeometryBatch:
    """Known-pose geometry for every source descriptor in a pair batch."""

    points_world: torch.Tensor
    bearings_world: torch.Tensor
    confidence: torch.Tensor
    point_valid: torch.Tensor
    bearing_valid: torch.Tensor
    parallax: torch.Tensor
    ray_residual: torch.Tensor


@dataclass(frozen=True)
class LatentSfmRegistrationResult:
    """Diagnostics returned after one vectorized latent-bank update."""

    added_latents: tuple[int, ...]
    matched_pairs: tuple[tuple[int, int], ...]
    mutual_match_count: int
    triangulated_point_count: int
    bearing_count: int
    descriptor_frame_count: int
    geometry_observation_count: int

    def to_json(self) -> dict[str, object]:
        return {
            "added_latents": list(self.added_latents),
            "matched_pairs": [list(pair) for pair in self.matched_pairs],
            "mutual_match_count": int(self.mutual_match_count),
            "triangulated_point_count": int(self.triangulated_point_count),
            "bearing_count": int(self.bearing_count),
            "descriptor_frame_count": int(self.descriptor_frame_count),
            "geometry_observation_count": int(self.geometry_observation_count),
        }


@dataclass(frozen=True)
class LatentSfmProjectionResult:
    """Soft target-view masks for a requested set of historical frames."""

    frame_latents: tuple[int, ...]
    masks: torch.Tensor
    coverage_weight: torch.Tensor
    nonempty: torch.Tensor
    point_observation_count: int
    bearing_observation_count: int

    def __post_init__(self) -> None:
        if self.masks.ndim != 4:
            raise ValueError(f"masks must be FxTxHxW, got {tuple(self.masks.shape)}")
        if self.masks.shape[0] != len(self.frame_latents):
            raise ValueError("frame_latents and masks disagree")
        if tuple(self.coverage_weight.shape) != (len(self.frame_latents),):
            raise ValueError("coverage_weight and masks disagree")
        if tuple(self.nonempty.shape) != (len(self.frame_latents),):
            raise ValueError("nonempty and masks disagree")


@dataclass(frozen=True)
class LatentSfmSelectionResult:
    """A complete, unique maximum-coverage memory selection."""

    selected_latents: tuple[int, ...]
    greedy_selected_latents: tuple[int, ...]
    residual_gains: tuple[float, ...]
    residual_new_cell_counts: tuple[int, ...]
    slot_assignment_gains: tuple[float, ...]
    independent_selected_latents: tuple[int, ...]
    independent_final_covered_weight: float
    initial_covered_weight: float
    final_covered_weight: float
    oracle_covered_weight: float
    target_cell_count: int
    candidate_count: int
    valid_candidate_count: int
    fixed_context_count: int
    point_count: int
    bearing_count: int
    pairwise_support_iou: tuple[tuple[float, ...], ...]
    rejected_candidates: Mapping[int, str] = field(default_factory=dict)

    @property
    def initial_coverage_ratio(self) -> float:
        return float(self.initial_covered_weight / max(self.target_cell_count, 1))

    @property
    def final_coverage_ratio(self) -> float:
        return float(self.final_covered_weight / max(self.target_cell_count, 1))

    @property
    def oracle_coverage_ratio(self) -> float:
        return float(self.oracle_covered_weight / max(self.target_cell_count, 1))

    def to_json(self) -> dict[str, object]:
        return {
            "method": "latent_sparse_sfm",
            "selected_latents": list(self.selected_latents),
            "greedy_selected_latents": list(self.greedy_selected_latents),
            "residual_gains": [float(value) for value in self.residual_gains],
            "residual_new_cell_counts": [
                int(value) for value in self.residual_new_cell_counts
            ],
            "slot_assignment_gains": [float(value) for value in self.slot_assignment_gains],
            "independent_selected_latents": list(self.independent_selected_latents),
            "independent_final_covered_weight": float(self.independent_final_covered_weight),
            "initial_covered_weight": float(self.initial_covered_weight),
            "final_covered_weight": float(self.final_covered_weight),
            "oracle_covered_weight": float(self.oracle_covered_weight),
            "target_cell_count": int(self.target_cell_count),
            "coverage_semantics": "hard_sparse_support_cells",
            "initial_coverage_ratio": self.initial_coverage_ratio,
            "final_coverage_ratio": self.final_coverage_ratio,
            "oracle_coverage_ratio": self.oracle_coverage_ratio,
            "candidate_count": int(self.candidate_count),
            "valid_candidate_count": int(self.valid_candidate_count),
            "fixed_context_count": int(self.fixed_context_count),
            "point_count": int(self.point_count),
            "bearing_count": int(self.bearing_count),
            "pairwise_support_iou": [
                [float(value) for value in row] for row in self.pairwise_support_iou
            ],
            "rejected_candidates": {
                str(int(key)): str(value) for key, value in self.rejected_candidates.items()
            },
        }

    def to_json_line(self) -> str:
        return json.dumps(self.to_json(), ensure_ascii=False, sort_keys=True)


def token_intrinsics_from_fov(
    horizontal_fov_degrees: float,
    *,
    vertical_fov_degrees: float | None = None,
    width: int,
    height: int,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return centred OpenCV intrinsics on a latent-token grid."""

    fov_x = float(horizontal_fov_degrees)
    if not math.isfinite(fov_x) or not 0.0 < fov_x < 180.0:
        raise ValueError(f"horizontal_fov_degrees must be in (0, 180), got {fov_x}")
    fov_y = None if vertical_fov_degrees is None else float(vertical_fov_degrees)
    if fov_y is not None and (not math.isfinite(fov_y) or not 0.0 < fov_y < 180.0):
        raise ValueError(f"vertical_fov_degrees must be in (0, 180), got {fov_y}")
    if width <= 0 or height <= 0:
        raise ValueError(f"token grid must be positive, got {(height, width)}")
    focal_x = float(width) / (2.0 * math.tan(math.radians(fov_x) * 0.5))
    focal_y = (
        focal_x
        if fov_y is None
        else float(height) / (2.0 * math.tan(math.radians(fov_y) * 0.5))
    )
    return torch.tensor(
        [
            [focal_x, 0.0, (float(width) - 1.0) * 0.5],
            [0.0, focal_y, (float(height) - 1.0) * 0.5],
            [0.0, 0.0, 1.0],
        ],
        device=device,
        dtype=torch.float32,
    )


def latent_patch_descriptors(
    latents: torch.Tensor,
    *,
    patch_size: int = 2,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Vectorize non-overlapping latent patches into normalized descriptors.

    ``[B,T,48,30,52]`` with the formal ``patch_size=2`` becomes
    ``[B*T,390,192]``.  Normalization is computed in float32 even when the
    descriptor bank is stored as float16.
    """

    latent = torch.as_tensor(latents)
    if latent.ndim != 5:
        raise ValueError(f"latents must be BxTxCxHxW, got {tuple(latent.shape)}")
    batch, time, channels, height, width = latent.shape
    if patch_size <= 0 or height % patch_size or width % patch_size:
        raise ValueError(f"patch_size={patch_size} must divide latent grid {(height, width)}")
    if not bool(torch.isfinite(latent).all()):
        raise ValueError("latents contain non-finite values")

    unfolded = F.unfold(
        latent.reshape(batch * time, channels, height, width).to(torch.float32),
        kernel_size=patch_size,
        stride=patch_size,
    ).transpose(1, 2)
    # Layer-normalization removes the VAE latent's frame-dependent affine
    # scale; L2 normalization turns matching into cosine similarity.
    descriptors = F.layer_norm(unfolded, (unfolded.shape[-1],))
    descriptors = F.normalize(descriptors, dim=-1)
    return descriptors.to(dtype=output_dtype)


def match_patch_descriptors(
    source: torch.Tensor,
    target: torch.Tensor,
) -> DescriptorMatchBatch:
    """Batch mutual-nearest-neighbour matching with continuous confidence.

    No similarity threshold is applied.  Non-mutual associations receive
    exactly zero confidence; every mutual association keeps its dual-softmax
    probability and raw cosine similarity.
    """

    source_tensor = torch.as_tensor(source)
    target_tensor = torch.as_tensor(target, device=source_tensor.device)
    if source_tensor.ndim != 3 or target_tensor.ndim != 3:
        raise ValueError("source and target descriptors must be BxNxD")
    if source_tensor.shape[0] != target_tensor.shape[0]:
        raise ValueError("source and target batch sizes disagree")
    if source_tensor.shape[2] != target_tensor.shape[2]:
        raise ValueError("source and target descriptor dimensions disagree")
    if source_tensor.shape[1] == 0 or target_tensor.shape[1] == 0:
        raise ValueError("descriptor sets must be nonempty")

    source_float = F.normalize(source_tensor.to(torch.float32), dim=-1)
    target_float = F.normalize(target_tensor.to(torch.float32), dim=-1)
    similarity = torch.bmm(source_float, target_float.transpose(1, 2))
    target_indices = torch.argmax(similarity, dim=2)
    reverse_indices = torch.argmax(similarity, dim=1)
    source_indices = torch.arange(source_tensor.shape[1], device=source_tensor.device).unsqueeze(0)
    reverse_for_match = reverse_indices.gather(1, target_indices)
    mutual = reverse_for_match == source_indices

    scale = math.sqrt(float(source_tensor.shape[2]))
    scaled = similarity * scale
    row_probability = (
        torch.softmax(scaled, dim=2).gather(2, target_indices.unsqueeze(-1)).squeeze(-1)
    )
    column_probability = (
        torch.softmax(scaled, dim=1).gather(2, target_indices.unsqueeze(-1)).squeeze(-1)
    )
    confidence = torch.sqrt(row_probability * column_probability) * mutual
    chosen_similarity = similarity.gather(2, target_indices.unsqueeze(-1)).squeeze(-1)
    return DescriptorMatchBatch(
        target_indices=target_indices,
        confidence=confidence,
        cosine_similarity=chosen_similarity,
        mutual=mutual,
    )


def _token_centres(
    height: int,
    width: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    rows, columns = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return torch.stack((columns, rows), dim=-1).reshape(-1, 2)


def _world_bearings(
    pixels: torch.Tensor,
    c2w: torch.Tensor,
    intrinsics: torch.Tensor,
) -> torch.Tensor:
    homogeneous = torch.cat(
        (pixels.to(torch.float32), torch.ones_like(pixels[..., :1], dtype=torch.float32)),
        dim=-1,
    )
    camera = torch.linalg.solve(intrinsics.unsqueeze(1), homogeneous.unsqueeze(-1)).squeeze(-1)
    world = torch.einsum("bij,bnj->bni", c2w[:, :3, :3], camera)
    return F.normalize(world, dim=-1)


def _camera_centres_match(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Compare camera centres with floating-point, not scene-motion, tolerance."""

    return torch.isclose(
        left,
        right,
        rtol=_CAMERA_CENTRE_RTOL,
        atol=_CAMERA_CENTRE_ATOL,
    ).all(dim=-1)


def triangulate_known_pose_matches(
    *,
    source_pixels: torch.Tensor,
    target_pixels: torch.Tensor,
    source_c2w: torch.Tensor,
    target_c2w: torch.Tensor,
    source_intrinsics: torch.Tensor,
    target_intrinsics: torch.Tensor,
    match_confidence: torch.Tensor,
) -> KnownPoseGeometryBatch:
    """Triangulate a pair batch with a closed-form closest-rays solve.

    Numerically same-centre pairs (pure rotation) return world bearings instead
    of fake finite-depth points.  Translation pairs receive a differentiable
    confidence equal to descriptor confidence times parallax times a
    scale-invariant closest-ray residual weight.
    """

    source_pose = torch.as_tensor(source_c2w, dtype=torch.float32)
    target_pose = torch.as_tensor(target_c2w, device=source_pose.device, dtype=torch.float32)
    source_k = torch.as_tensor(source_intrinsics, device=source_pose.device, dtype=torch.float32)
    target_k = torch.as_tensor(target_intrinsics, device=source_pose.device, dtype=torch.float32)
    source_uv = torch.as_tensor(source_pixels, device=source_pose.device, dtype=torch.float32)
    target_uv = torch.as_tensor(target_pixels, device=source_pose.device, dtype=torch.float32)
    confidence = torch.as_tensor(match_confidence, device=source_pose.device, dtype=torch.float32)
    if source_pose.ndim != 3 or source_pose.shape[1:] != (4, 4):
        raise ValueError(f"source_c2w must be Bx4x4, got {tuple(source_pose.shape)}")
    batch, count = source_uv.shape[:2]
    expected_pixels = (batch, count, 2)
    if tuple(target_uv.shape) != expected_pixels:
        raise ValueError("source_pixels and target_pixels disagree")
    if tuple(confidence.shape) != (batch, count):
        raise ValueError("match_confidence and pixels disagree")
    if target_pose.shape != source_pose.shape:
        raise ValueError("source_c2w and target_c2w disagree")
    if source_k.ndim == 2:
        source_k = source_k.unsqueeze(0).expand(batch, -1, -1)
    if target_k.ndim == 2:
        target_k = target_k.unsqueeze(0).expand(batch, -1, -1)
    if source_k.shape != (batch, 3, 3) or target_k.shape != (batch, 3, 3):
        raise ValueError("intrinsics must be 3x3 or Bx3x3")

    source_bearing = _world_bearings(source_uv, source_pose, source_k)
    target_bearing = _world_bearings(target_uv, target_pose, target_k)
    source_origin = source_pose[:, None, :3, 3]
    target_origin = target_pose[:, None, :3, 3]
    delta_origin = target_origin - source_origin
    baseline = torch.linalg.vector_norm(delta_origin, dim=-1)
    same_centre = _camera_centres_match(source_origin, target_origin)

    cosine = (source_bearing * target_bearing).sum(dim=-1).clamp(-1.0, 1.0)
    source_delta = (source_bearing * delta_origin).sum(dim=-1)
    target_delta = (target_bearing * delta_origin).sum(dim=-1)
    denominator = (1.0 - cosine.square()).clamp_min(torch.finfo(torch.float32).eps)
    source_distance = (source_delta - cosine * target_delta) / denominator
    target_distance = (cosine * source_delta - target_delta) / denominator
    source_point = source_origin + source_distance.unsqueeze(-1) * source_bearing
    target_point = target_origin + target_distance.unsqueeze(-1) * target_bearing
    points_world = (source_point + target_point) * 0.5
    ray_residual = torch.linalg.vector_norm(source_point - target_point, dim=-1)
    parallax = torch.sqrt((1.0 - cosine.square()).clamp_min(0.0))
    residual_weight = torch.exp(-ray_residual / baseline.clamp_min(torch.finfo(torch.float32).eps))
    point_confidence = confidence * parallax * residual_weight

    finite_point = torch.isfinite(points_world).all(dim=-1)
    point_valid = (
        (~same_centre)
        & (confidence > 0.0)
        & (source_distance > 0.0)
        & (target_distance > 0.0)
        & (point_confidence > 0.0)
        & finite_point
    )
    common_bearing = F.normalize(source_bearing + target_bearing, dim=-1)
    bearing_error = torch.acos(cosine)
    one_source = torch.ones_like(source_k[:, 0, 0])
    one_target = torch.ones_like(target_k[:, 0, 0])
    source_token_angle = torch.linalg.vector_norm(
        torch.stack(
            (
                torch.atan2(one_source, source_k[:, 0, 0].abs()),
                torch.atan2(one_source, source_k[:, 1, 1].abs()),
            ),
            dim=-1,
        ),
        dim=-1,
    )
    target_token_angle = torch.linalg.vector_norm(
        torch.stack(
            (
                torch.atan2(one_target, target_k[:, 0, 0].abs()),
                torch.atan2(one_target, target_k[:, 1, 1].abs()),
            ),
            dim=-1,
        ),
        dim=-1,
    )
    token_angle = ((source_token_angle + target_token_angle) * 0.5).clamp_min(
        torch.finfo(torch.float32).eps
    )
    bearing_consistency = torch.exp(
        -0.5 * (bearing_error / token_angle.unsqueeze(1)).square()
    )
    bearing_confidence = confidence * bearing_consistency
    bearing_valid = (
        same_centre
        & (bearing_confidence > 0.0)
        & torch.isfinite(common_bearing).all(dim=-1)
        & torch.isfinite(bearing_confidence)
    )
    geometry_confidence = torch.where(bearing_valid, bearing_confidence, point_confidence)
    return KnownPoseGeometryBatch(
        points_world=points_world,
        bearings_world=common_bearing,
        confidence=geometry_confidence,
        point_valid=point_valid,
        bearing_valid=bearing_valid,
        parallax=parallax,
        ray_residual=ray_residual,
    )


def _validate_c2w(c2w: torch.Tensor, *, name: str) -> torch.Tensor:
    value = torch.as_tensor(c2w, dtype=torch.float32)
    if value.ndim != 3 or value.shape[1:] != (4, 4):
        raise ValueError(f"{name} must be Nx4x4, got {tuple(value.shape)}")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} contains non-finite values")
    return value


def soft_residual_gains(
    candidate_masks: torch.Tensor,
    covered: torch.Tensor,
) -> torch.Tensor:
    """Measure the exact increase induced by a floating-point max union."""

    candidates = torch.as_tensor(candidate_masks)
    current = torch.as_tensor(covered, device=candidates.device, dtype=candidates.dtype)
    if candidates.ndim != current.ndim + 1:
        raise ValueError("candidate_masks must have one leading candidate dimension")
    if tuple(candidates.shape[1:]) != tuple(current.shape):
        raise ValueError(
            f"candidate masks {tuple(candidates.shape)} do not cover {tuple(current.shape)}"
        )
    return (candidates - current.unsqueeze(0)).clamp_min(0.0).flatten(1).sum(dim=1)


def _expand_projected_masks_one_token(masks: torch.Tensor) -> torch.Tensor:
    """Absorb one-token projection jitter without adding a scene threshold."""

    value = torch.as_tensor(masks)
    if value.ndim != 4:
        raise ValueError(f"projected masks must be FxTxHxW, got {tuple(value.shape)}")
    if value.shape[0] == 0:
        return value
    frames, targets, height, width = value.shape
    expanded = F.max_pool2d(
        value.reshape(frames * targets, 1, height, width),
        kernel_size=3,
        stride=1,
        padding=1,
    )
    return expanded.reshape(frames, targets, height, width)


def _best_coverage_position(
    weighted_gains: torch.Tensor,
    new_cell_counts: torch.Tensor,
    available: torch.Tensor,
) -> torch.Tensor:
    """Choose by weighted new support, then new-cell count, then stable order."""

    if weighted_gains.ndim != 1 or new_cell_counts.shape != weighted_gains.shape:
        raise ValueError("coverage gains must be equally shaped vectors")
    if available.shape != weighted_gains.shape or available.dtype != torch.bool:
        raise ValueError("available must be a boolean vector matching coverage gains")
    if not bool(available.any()):
        raise ValueError("at least one candidate must be available")
    eligible_gains = weighted_gains.masked_fill(~available, -torch.inf)
    best_gain = eligible_gains.max()
    gain_ties = available & (weighted_gains == best_gain)
    eligible_counts = new_cell_counts.masked_fill(~gain_ties, -1)
    best_count = eligible_counts.max()
    return torch.where(gain_ties & (new_cell_counts == best_count))[0][0]


class LatentSparseSfmBank:
    """Single-trajectory CUDA/CPU latent descriptor and sparse geometry bank.

    ``controller_c2w`` is indexed directly by global latent index.  The formal
    pipeline already provides this representation through
    ``action_tensors_to_endpoint_latent_c2w``.
    """

    def __init__(
        self,
        *,
        controller_c2w: torch.Tensor,
        horizontal_fov_degrees: float = 80.0,
        vertical_fov_degrees: float | None = None,
        latent_channels: int = 48,
        latent_height: int = 30,
        latent_width: int = 52,
        patch_size: int = 2,
        reference_offset: int = 3,
        device: torch.device | str | None = None,
        descriptor_dtype: torch.dtype | None = None,
    ) -> None:
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.controller_c2w = _validate_c2w(controller_c2w, name="controller_c2w").to(self.device)
        self.latent_channels = int(latent_channels)
        self.latent_height = int(latent_height)
        self.latent_width = int(latent_width)
        self.patch_size = int(patch_size)
        if min(self.latent_channels, self.latent_height, self.latent_width) <= 0:
            raise ValueError("latent_channels, latent_height, and latent_width must be positive")
        if self.patch_size <= 0 or self.latent_height % self.patch_size:
            raise ValueError("patch_size must divide latent_height")
        if self.latent_width % self.patch_size:
            raise ValueError("patch_size must divide latent_width")
        self.token_height = self.latent_height // self.patch_size
        self.token_width = self.latent_width // self.patch_size
        self.token_count = self.token_height * self.token_width
        self.descriptor_dim = self.latent_channels * self.patch_size * self.patch_size
        if reference_offset <= 0:
            raise ValueError("reference_offset must be positive")
        self.reference_offset = int(reference_offset)
        self.descriptor_dtype = descriptor_dtype or (
            torch.float16 if self.device.type == "cuda" else torch.float32
        )
        if not self.descriptor_dtype.is_floating_point:
            raise ValueError(
                f"descriptor_dtype must be floating point, got {self.descriptor_dtype}"
            )
        self.intrinsics = token_intrinsics_from_fov(
            horizontal_fov_degrees,
            vertical_fov_degrees=vertical_fov_degrees,
            width=self.token_width,
            height=self.token_height,
            device=self.device,
        )
        self.token_centres = _token_centres(self.token_height, self.token_width, device=self.device)
        self.descriptors: dict[int, torch.Tensor] = {}
        self._point_chunks: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._bearing_chunks: list[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = []
        self._point_count = 0
        self._bearing_count = 0

    @property
    def point_count(self) -> int:
        return int(self._point_count)

    @property
    def bearing_count(self) -> int:
        return int(self._bearing_count)

    @property
    def geometry_observation_count(self) -> int:
        return int(2 * (self._point_count + self._bearing_count))

    def clear(self) -> None:
        self.descriptors.clear()
        self._point_chunks.clear()
        self._bearing_chunks.clear()
        self._point_count = 0
        self._bearing_count = 0

    @torch.inference_mode()
    def add_latents(
        self,
        latent_indices: Sequence[int],
        latents: torch.Tensor,
    ) -> LatentSfmRegistrationResult:
        """Register one latent chunk and batch all new history-pair matches."""

        indices = tuple(int(value) for value in latent_indices)
        latent = torch.as_tensor(latents, device=self.device)
        if not indices:
            raise ValueError("latent_indices must be nonempty")
        if latent.ndim != 5 or latent.shape[0] != 1:
            raise ValueError(
                f"a trajectory bank requires latents shaped 1xTxCxHxW, got {tuple(latent.shape)}"
            )
        expected = (
            1,
            len(indices),
            self.latent_channels,
            self.latent_height,
            self.latent_width,
        )
        if tuple(latent.shape) != expected:
            raise ValueError(f"latent shape {tuple(latent.shape)} != {expected}")
        if len(set(indices)) != len(indices):
            raise ValueError(f"latent_indices must be unique, got {indices}")
        duplicate_indices = sorted(set(indices).intersection(self.descriptors))
        if duplicate_indices:
            raise ValueError(f"latent indices are already registered: {duplicate_indices}")
        if any(index < 0 or index >= len(self.controller_c2w) for index in indices):
            raise ValueError("latent_indices are outside controller_c2w")

        descriptor_batch = latent_patch_descriptors(
            latent,
            patch_size=self.patch_size,
            output_dtype=self.descriptor_dtype,
        )
        previous_indices = set(self.descriptors)
        for position, latent_index in enumerate(indices):
            self.descriptors[latent_index] = descriptor_batch[position]

        pairs: list[tuple[int, int]] = []
        available_before_or_current: set[int] = set(previous_indices)
        for latent_index in indices:
            preferred = latent_index - self.reference_offset
            earlier = [value for value in available_before_or_current if value < latent_index]
            if preferred in available_before_or_current:
                reference = preferred
            elif earlier:
                reference = max(earlier)
            else:
                available_before_or_current.add(latent_index)
                continue
            pairs.append((reference, latent_index))
            available_before_or_current.add(latent_index)

        mutual_count = 0
        new_points = 0
        new_bearings = 0
        if pairs:
            source_descriptors = torch.stack(
                [self.descriptors[source] for source, _target in pairs], dim=0
            )
            target_descriptors = torch.stack(
                [self.descriptors[target] for _source, target in pairs], dim=0
            )
            matches = match_patch_descriptors(source_descriptors, target_descriptors)
            source_pixels = self.token_centres.unsqueeze(0).expand(len(pairs), -1, -1)
            gather_index = matches.target_indices.unsqueeze(-1).expand(-1, -1, 2)
            target_pixels = (
                self.token_centres.unsqueeze(0).expand(len(pairs), -1, -1).gather(1, gather_index)
            )
            source_ids = torch.tensor(
                [source for source, _target in pairs], device=self.device, dtype=torch.long
            )
            target_ids = torch.tensor(
                [target for _source, target in pairs], device=self.device, dtype=torch.long
            )
            geometry = triangulate_known_pose_matches(
                source_pixels=source_pixels,
                target_pixels=target_pixels,
                source_c2w=self.controller_c2w.index_select(0, source_ids),
                target_c2w=self.controller_c2w.index_select(0, target_ids),
                source_intrinsics=self.intrinsics,
                target_intrinsics=self.intrinsics,
                match_confidence=matches.confidence,
            )
            mutual_count = int(matches.mutual.sum().item())
            point_pair, point_token = torch.where(geometry.point_valid)
            bearing_pair, bearing_token = torch.where(geometry.bearing_valid)
            new_points = int(point_pair.numel())
            new_bearings = int(bearing_pair.numel())
            if new_points:
                point_frame_pairs = torch.stack((source_ids, target_ids), dim=1)
                point_frames = point_frame_pairs.index_select(0, point_pair).reshape(-1)
                point_world = geometry.points_world[point_pair, point_token].repeat_interleave(
                    2, dim=0
                )
                point_weight = geometry.confidence[point_pair, point_token].repeat_interleave(2)
                self._point_chunks.append((point_frames, point_world, point_weight))
                self._point_count += new_points
            if new_bearings:
                bearing_frame_pairs = torch.stack((source_ids, target_ids), dim=1)
                bearing_frames = bearing_frame_pairs.index_select(0, bearing_pair).reshape(-1)
                bearing_world = geometry.bearings_world[
                    bearing_pair, bearing_token
                ].repeat_interleave(2, dim=0)
                bearing_weight = geometry.confidence[bearing_pair, bearing_token].repeat_interleave(
                    2
                )
                bearing_origins = self.controller_c2w[bearing_frames, :3, 3]
                self._bearing_chunks.append(
                    (bearing_frames, bearing_world, bearing_origins, bearing_weight)
                )
                self._bearing_count += new_bearings

        return LatentSfmRegistrationResult(
            added_latents=indices,
            matched_pairs=tuple(pairs),
            mutual_match_count=mutual_count,
            triangulated_point_count=new_points,
            bearing_count=new_bearings,
            descriptor_frame_count=len(self.descriptors),
            geometry_observation_count=self.geometry_observation_count,
        )

    def _project_observations(
        self,
        *,
        frame_count: int,
        frame_slots: torch.Tensor,
        vectors_world: torch.Tensor,
        weights: torch.Tensor,
        target_c2w: torch.Tensor,
        target_intrinsics: torch.Tensor,
        origins_world: torch.Tensor | None,
    ) -> torch.Tensor:
        target_count = target_c2w.shape[0]
        cell_count = self.token_height * self.token_width
        if frame_count == 0:
            return torch.zeros(
                (0, target_count, self.token_height, self.token_width),
                device=self.device,
                dtype=torch.float32,
            )
        target_rotation_inverse = target_c2w[:, :3, :3].transpose(1, 2)
        target_centres = target_c2w[:, :3, 3]
        if origins_world is None:
            relative = vectors_world.unsqueeze(0) - target_centres.unsqueeze(1)
            camera = torch.einsum("tij,tej->tei", target_rotation_inverse, relative)
            geometrically_valid = torch.ones(
                (target_count, vectors_world.shape[0]),
                device=self.device,
                dtype=torch.bool,
            )
        else:
            camera = torch.einsum("tij,ej->tei", target_rotation_inverse, vectors_world)
            # A bearing has no translation scale/depth.  It is legal only for
            # a numerically same-centre target (pure rotation).
            geometrically_valid = _camera_centres_match(
                target_centres.unsqueeze(1), origins_world.unsqueeze(0)
            )
        projected = torch.einsum("tij,tej->tei", target_intrinsics, camera)
        depth = camera[..., 2]
        safe_depth = torch.where(depth != 0.0, depth, torch.ones_like(depth))
        columns = projected[..., 0] / safe_depth
        rows = projected[..., 1] / safe_depth
        column_indices = torch.round(columns).to(torch.long)
        row_indices = torch.round(rows).to(torch.long)
        valid = (
            geometrically_valid
            & torch.isfinite(columns)
            & torch.isfinite(rows)
            & (depth > 0.0)
            & (column_indices >= 0)
            & (column_indices < self.token_width)
            & (row_indices >= 0)
            & (row_indices < self.token_height)
            & (weights.unsqueeze(0) > 0.0)
        )
        target_slots = (
            torch.arange(target_count, device=self.device, dtype=torch.long)
            .unsqueeze(1)
            .expand_as(valid)
        )
        observation_slots = frame_slots.unsqueeze(0).expand_as(valid)
        flat_indices = (
            observation_slots * (target_count * cell_count)
            + target_slots * cell_count
            + row_indices.clamp(0, self.token_height - 1) * self.token_width
            + column_indices.clamp(0, self.token_width - 1)
        )
        flat = torch.zeros(
            frame_count * target_count * cell_count,
            device=self.device,
            dtype=torch.float32,
        )
        flat.scatter_reduce_(
            0,
            flat_indices[valid],
            weights.unsqueeze(0).expand_as(depth)[valid],
            reduce="amax",
            include_self=True,
        )
        return flat.reshape(frame_count, target_count, self.token_height, self.token_width)

    @torch.inference_mode()
    def project_frame_masks(
        self,
        *,
        frame_latents: Sequence[int],
        target_c2w: torch.Tensor,
        target_intrinsics: torch.Tensor | None = None,
    ) -> LatentSfmProjectionResult:
        """Project all sparse observations for ``frame_latents`` in one pass."""

        frames = tuple(int(value) for value in frame_latents)
        if len(set(frames)) != len(frames):
            raise ValueError(f"frame_latents must be unique, got {frames}")
        targets = _validate_c2w(target_c2w, name="target_c2w").to(self.device)
        if target_intrinsics is None:
            intrinsics = self.intrinsics.unsqueeze(0).expand(targets.shape[0], -1, -1)
        else:
            intrinsics = torch.as_tensor(target_intrinsics, device=self.device, dtype=torch.float32)
            if intrinsics.ndim == 2:
                intrinsics = intrinsics.unsqueeze(0).expand(targets.shape[0], -1, -1)
            if intrinsics.shape != (targets.shape[0], 3, 3):
                raise ValueError("target_intrinsics must be 3x3 or Tx3x3")
            if not bool(torch.isfinite(intrinsics).all()):
                raise ValueError("target_intrinsics contains non-finite values")

        requested = torch.tensor(frames, device=self.device, dtype=torch.long)
        masks = torch.zeros(
            (
                len(frames),
                targets.shape[0],
                self.token_height,
                self.token_width,
            ),
            device=self.device,
            dtype=torch.float32,
        )
        point_observations = 0
        bearing_observations = 0
        if frames and self._point_chunks:
            point_frames, point_world, point_weights = (
                torch.cat([chunk[position] for chunk in self._point_chunks], dim=0)
                for position in range(3)
            )
            equality = point_frames.unsqueeze(1) == requested.unsqueeze(0)
            observation_index, frame_slots = torch.where(equality)
            point_observations = int(observation_index.numel())
            if point_observations:
                masks = torch.maximum(
                    masks,
                    self._project_observations(
                        frame_count=len(frames),
                        frame_slots=frame_slots,
                        vectors_world=point_world.index_select(0, observation_index),
                        weights=point_weights.index_select(0, observation_index),
                        target_c2w=targets,
                        target_intrinsics=intrinsics,
                        origins_world=None,
                    ),
                )
        if frames and self._bearing_chunks:
            bearing_frames, bearing_world, bearing_origins, bearing_weights = (
                torch.cat([chunk[position] for chunk in self._bearing_chunks], dim=0)
                for position in range(4)
            )
            equality = bearing_frames.unsqueeze(1) == requested.unsqueeze(0)
            observation_index, frame_slots = torch.where(equality)
            bearing_observations = int(observation_index.numel())
            if bearing_observations:
                masks = torch.maximum(
                    masks,
                    self._project_observations(
                        frame_count=len(frames),
                        frame_slots=frame_slots,
                        vectors_world=bearing_world.index_select(0, observation_index),
                        weights=bearing_weights.index_select(0, observation_index),
                        target_c2w=targets,
                        target_intrinsics=intrinsics,
                        origins_world=bearing_origins.index_select(0, observation_index),
                    ),
                )
        coverage_weight = masks.flatten(1).sum(dim=1)
        return LatentSfmProjectionResult(
            frame_latents=frames,
            masks=masks,
            coverage_weight=coverage_weight,
            nonempty=coverage_weight > 0.0,
            point_observation_count=point_observations,
            bearing_observation_count=bearing_observations,
        )

    @torch.inference_mode()
    def select(
        self,
        *,
        candidate_latents: Sequence[int],
        fixed_context_latents: Sequence[int],
        target_c2w: torch.Tensor,
        target_intrinsics: torch.Tensor | None = None,
        budget: int = 3,
        assignment_target_indices: Sequence[int] | None = None,
    ) -> LatentSfmSelectionResult:
        """Return a legal, complete, unique hard-support coverage selection."""

        if budget <= 0:
            raise ValueError(f"budget must be positive, got {budget}")
        candidates = tuple(sorted({int(value) for value in candidate_latents}))
        fixed = tuple(sorted({int(value) for value in fixed_context_latents}))
        combined = (*fixed, *candidates)
        projection = self.project_frame_masks(
            frame_latents=combined,
            target_c2w=target_c2w,
            target_intrinsics=target_intrinsics,
        )
        expanded_masks = _expand_projected_masks_one_token(projection.masks)
        fixed_masks = expanded_masks[: len(fixed)]
        candidate_masks = expanded_masks[len(fixed) :]
        if fixed_masks.numel():
            covered_support = (fixed_masks > 0.0).any(dim=0)
            fixed_used = int((fixed_masks.flatten(1).sum(dim=1) > 0.0).sum().item())
        else:
            covered_support = (
                torch.zeros_like(expanded_masks[0], dtype=torch.bool)
                if combined
                else torch.zeros(
                    (
                        _validate_c2w(target_c2w, name="target_c2w").shape[0],
                        self.token_height,
                        self.token_width,
                    ),
                    device=self.device,
                    dtype=torch.bool,
                )
            )
            fixed_used = 0
        candidate_support = candidate_masks > 0.0
        candidate_valid = candidate_support.flatten(1).any(dim=1)
        valid_positions = torch.where(candidate_valid)[0]
        rejected = {
            latent: "missing_sparse_geometry_or_no_legal_projection"
            for latent, valid in zip(
                candidates,
                candidate_valid.detach().cpu().tolist(),
                strict=True,
            )
            if not valid
        }
        if int(valid_positions.numel()) < budget:
            diagnostics = {
                "method": "latent_sparse_sfm",
                "candidate_count": len(candidates),
                "valid_candidate_count": int(valid_positions.numel()),
                "required": int(budget),
                "point_count": self.point_count,
                "bearing_count": self.bearing_count,
                "rejected_candidates": rejected,
            }
            raise CoverageRetrievalUnavailable(
                "insufficient_nonempty_latent_sfm_candidates", diagnostics
            )

        valid_masks = candidate_masks.index_select(0, valid_positions)
        valid_support = candidate_support.index_select(0, valid_positions)
        valid_latents = torch.tensor(
            [candidates[position] for position in valid_positions.detach().cpu().tolist()],
            device=self.device,
            dtype=torch.long,
        )
        initial_covered_support = covered_support.clone()
        initial_weight = float(initial_covered_support.sum().item())
        initial_new_support = valid_support & (~initial_covered_support).unsqueeze(0)
        initial_gains = (valid_masks * initial_new_support).flatten(1).sum(dim=1)
        initial_counts = initial_new_support.flatten(1).sum(dim=1)
        independent_available = torch.ones(
            valid_masks.shape[0], device=self.device, dtype=torch.bool
        )
        independent_position_list: list[torch.Tensor] = []
        for _ in range(budget):
            chosen = _best_coverage_position(
                initial_gains, initial_counts, independent_available
            )
            independent_position_list.append(chosen)
            independent_available[chosen] = False
        independent_positions = torch.stack(independent_position_list)
        independent_latents_tensor = valid_latents.index_select(0, independent_positions)
        independent_covered = (
            initial_covered_support
            | valid_support.index_select(0, independent_positions).any(dim=0)
        )
        oracle_covered = initial_covered_support | valid_support.any(dim=0)

        available = torch.ones(valid_masks.shape[0], device=self.device, dtype=torch.bool)
        selected_positions: list[torch.Tensor] = []
        residual_gains: list[float] = []
        residual_new_cell_counts: list[int] = []
        for _ in range(budget):
            new_support = valid_support & (~covered_support).unsqueeze(0)
            gains = (valid_masks * new_support).flatten(1).sum(dim=1)
            new_cell_counts = new_support.flatten(1).sum(dim=1)
            chosen = _best_coverage_position(gains, new_cell_counts, available)
            chosen_new_cells = int(new_cell_counts[chosen].item())
            if chosen_new_cells == 0:
                diagnostics = {
                    "method": "latent_sparse_sfm",
                    "candidate_count": len(candidates),
                    "valid_candidate_count": int(valid_positions.numel()),
                    "required": int(budget),
                    "selected_so_far": [
                        int(valid_latents[position].item()) for position in selected_positions
                    ],
                    "initial_covered_cells": int(initial_weight),
                    "covered_cells": int(covered_support.sum().item()),
                    "oracle_covered_cells": int(oracle_covered.sum().item()),
                }
                raise CoverageRetrievalUnavailable(
                    "insufficient_residual_sparse_coverage", diagnostics
                )
            selected_positions.append(chosen)
            residual_gains.append(float(gains[chosen].item()))
            residual_new_cell_counts.append(chosen_new_cells)
            covered_support = covered_support | valid_support[chosen]
            available[chosen] = False
        selected_position_tensor = torch.stack(selected_positions)
        greedy_latents_tensor = valid_latents.index_select(0, selected_position_tensor)
        selected_masks = valid_masks.index_select(0, selected_position_tensor)
        selected_support = valid_support.index_select(0, selected_position_tensor)

        target_count = selected_masks.shape[1]
        if assignment_target_indices is None:
            assignment_indices = tuple(range(target_count)) if budget == target_count else ()
        else:
            assignment_indices = tuple(int(value) for value in assignment_target_indices)
            if len(assignment_indices) != budget or len(set(assignment_indices)) != budget:
                raise ValueError(
                    "assignment_target_indices must contain one unique target per memory slot"
                )
            if any(value < 0 or value >= target_count for value in assignment_indices):
                raise ValueError(
                    f"assignment_target_indices {assignment_indices} outside {target_count} targets"
                )
        if assignment_indices:
            assignment_tensor = torch.tensor(
                assignment_indices, device=self.device, dtype=torch.long
            )
            assignment_masks = selected_masks.index_select(1, assignment_tensor)
            assignment_uncovered = (~initial_covered_support).index_select(
                0, assignment_tensor
            )
            score_matrix = (
                (assignment_masks * assignment_uncovered.unsqueeze(0))
                .flatten(2)
                .sum(dim=2)
                .transpose(0, 1)
            )
            orders = sorted(
                permutations(range(budget)),
                key=lambda order: tuple(
                    int(greedy_latents_tensor[position].item()) for position in order
                ),
            )
            order_tensor = torch.tensor(orders, device=self.device, dtype=torch.long)
            target_slots = torch.arange(
                budget, device=self.device, dtype=torch.long
            ).unsqueeze(0)
            assignment_scores = score_matrix[
                target_slots.expand(order_tensor.shape[0], -1), order_tensor
            ].sum(dim=1)
            best_order = order_tensor[torch.argmax(assignment_scores)]
            selected_latents_tensor = greedy_latents_tensor.index_select(0, best_order)
            ordered_support = selected_support.index_select(0, best_order)
            slot_gains_tensor = score_matrix[
                torch.arange(budget, device=self.device), best_order
            ]
        else:
            selected_latents_tensor = greedy_latents_tensor
            ordered_support = selected_support
            slot_gains_tensor = torch.tensor(
                residual_gains, device=self.device, dtype=torch.float32
            )

        flat_support = ordered_support.flatten(1)
        pairwise_intersection = (
            flat_support.unsqueeze(1) & flat_support.unsqueeze(0)
        ).sum(dim=-1)
        pairwise_union = (
            flat_support.unsqueeze(1) | flat_support.unsqueeze(0)
        ).sum(dim=-1)
        pairwise_iou = torch.where(
            pairwise_union > 0,
            pairwise_intersection.to(torch.float32)
            / pairwise_union.clamp_min(1).to(torch.float32),
            torch.zeros_like(pairwise_union, dtype=torch.float32),
        )

        selected_latents = tuple(
            int(value) for value in selected_latents_tensor.detach().cpu().tolist()
        )
        if len(selected_latents) != budget or len(set(selected_latents)) != budget:
            raise CoverageRetrievalUnavailable(
                "latent_sfm_selection_not_complete_unique",
                {"selected_latents": list(selected_latents), "required": budget},
            )
        return LatentSfmSelectionResult(
            selected_latents=selected_latents,
            greedy_selected_latents=tuple(
                int(value) for value in greedy_latents_tensor.detach().cpu().tolist()
            ),
            residual_gains=tuple(residual_gains),
            residual_new_cell_counts=tuple(residual_new_cell_counts),
            slot_assignment_gains=tuple(
                float(value) for value in slot_gains_tensor.detach().cpu().tolist()
            ),
            independent_selected_latents=tuple(
                int(value) for value in independent_latents_tensor.detach().cpu().tolist()
            ),
            independent_final_covered_weight=float(independent_covered.sum().item()),
            initial_covered_weight=initial_weight,
            final_covered_weight=float(covered_support.sum().item()),
            oracle_covered_weight=float(oracle_covered.sum().item()),
            target_cell_count=int(covered_support.numel()),
            candidate_count=len(candidates),
            valid_candidate_count=int(valid_positions.numel()),
            fixed_context_count=fixed_used,
            point_count=self.point_count,
            bearing_count=self.bearing_count,
            pairwise_support_iou=tuple(
                tuple(float(value) for value in row)
                for row in pairwise_iou.detach().cpu().tolist()
            ),
            rejected_candidates=rejected,
        )


__all__ = [
    "CoverageRetrievalUnavailable",
    "DescriptorMatchBatch",
    "KnownPoseGeometryBatch",
    "LatentSfmProjectionResult",
    "LatentSfmRegistrationResult",
    "LatentSfmSelectionResult",
    "LatentSparseSfmBank",
    "latent_patch_descriptors",
    "match_patch_descriptors",
    "soft_residual_gains",
    "token_intrinsics_from_fov",
    "triangulate_known_pose_matches",
]

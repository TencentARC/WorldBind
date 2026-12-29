"""Sidecar contract for precomputed identity memory4.

The dataloader still draws a target chunk. The nine source cameras inside
that chunk come from a frozen catalog, so the offline UFM-G / VAE cache
hits on every epoch. RepEncoder remains the default and is not called when
``memory_backend`` is ``identity_precomputed``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from helios.dataset.lagernvs_sampling_contract import LagerNVSSamplingSelection
from helios.dataset.storage_io import (
    is_s3_uri,
    load_torch_pt,
    normalize_storage_path,
    path_exists,
    read_json,
    storage_join,
)

MEMORY_BACKEND_REPENCODER = "repencoder"
MEMORY_BACKEND_IDENTITY = "identity_precomputed"
MEMORY_SHAPE = (16, 4, 48, 80)
MEMORY9_SHAPE = (16, 9, 48, 80)
MASK4_SHAPE = (1, 4, 48, 80)
MASK9_SHAPE = (1, 9, 48, 80)
TARGET_AGE_BUCKET_NAMES = ("1", "2", "3-5", "6+")


class IdentityMemorySelectionUnavailable(RuntimeError):
    """The selected cache/age policy has no usable target in this record."""


def target_age_bucket(target_chunk: int) -> int:
    """Map a causal target chunk to [1], [2], [3..5], or [6+]."""

    chunk = int(target_chunk)
    if chunk <= 0:
        raise ValueError(f"identity target chunk must be positive, got {chunk}")
    if chunk == 1:
        return 0
    if chunk == 2:
        return 1
    if chunk <= 5:
        return 2
    return 3


def memory_cache_key(source_indices, target_chunk: int) -> str:
    """Stable name for one frozen nine-source draw."""

    array = np.asarray(source_indices)
    if array.shape != (9, 2):
        raise ValueError(f"source_indices must be [9,2], got {array.shape}")
    body = ",".join(f"{int(a)}-{int(b)}" for a, b in array.tolist())
    digest = hashlib.sha1(f"{int(target_chunk)}:{body}".encode()).hexdigest()[:16]
    return f"c{int(target_chunk)}_{digest}"


def catalog_path(root: str | Path, video_id: str) -> Path:
    return Path(root) / video_id / "frozen_selections.json"


def sidecar_path(root: str | Path, video_id: str, source_indices, target_chunk: int) -> Path:
    return Path(root) / video_id / f"{memory_cache_key(source_indices, target_chunk)}.pt"


def save_frozen_catalog(root: str | Path, video_id: str, selections: list[dict]) -> Path:
    if not selections:
        raise ValueError("frozen selection catalog is empty")
    path = catalog_path(root, video_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(selections, indent=2) + "\n", encoding="utf-8")
    return path


def _remote_root(root: str | Path) -> str | None:
    text = normalize_storage_path(str(root))
    if is_s3_uri(text):
        return text
    return None


def load_frozen_catalog(root: str | Path, video_id: str) -> list[dict]:
    remote = _remote_root(root)
    if remote is not None:
        path = storage_join(remote, video_id, "frozen_selections.json")
        if not path_exists(path):
            raise FileNotFoundError(
                "missing frozen identity selections at "
                f"{path}. Run scripts/identity_memory/preprocess_identity_cache.py "
                "for this feature file before training."
            )
        payload = read_json(path)
    else:
        path = catalog_path(normalize_storage_path(str(root)), video_id)
        if not path.is_file():
            raise FileNotFoundError(
                "missing frozen identity selections at "
                f"{path}. Run scripts/identity_memory/preprocess_identity_cache.py "
                "for this feature file before training."
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"frozen selection catalog at {path} is empty")
    return payload


def choose_frozen_selection(
    catalog: list[dict],
    valid_chunks,
    rng: np.random.Generator,
    *,
    age_bucket: int | None = None,
) -> dict:
    """Pick one precomputed chunk while preserving its frozen nine sources.

    ``age_bucket`` is ``None`` for the historical natural draw or an index
    into ``TARGET_AGE_BUCKET_NAMES``.  Bucket selection happens outside this
    function so a DL3DV retry can keep the requested age fixed while changing
    only the video record.
    """

    if not isinstance(rng, np.random.Generator):
        raise TypeError(f"rng must be numpy.random.Generator, got {type(rng).__name__}")
    valid = {int(chunk) for chunk in valid_chunks}
    eligible = [item for item in catalog if int(item["target_chunk"]) in valid]
    if age_bucket is not None:
        bucket = int(age_bucket)
        if not 0 <= bucket < len(TARGET_AGE_BUCKET_NAMES):
            raise ValueError(
                f"identity target age bucket must be in [0,{len(TARGET_AGE_BUCKET_NAMES)}), "
                f"got {bucket}"
            )
        eligible = [
            item
            for item in eligible
            if target_age_bucket(int(item["target_chunk"])) == bucket
        ]
    if not eligible:
        suffix = (
            ""
            if age_bucket is None
            else f" in age bucket {TARGET_AGE_BUCKET_NAMES[int(age_bucket)]}"
        )
        raise IdentityMemorySelectionUnavailable(
            "no frozen identity selection intersects the sample's valid chunks "
            f"{sorted(valid)}{suffix}"
        )
    return eligible[int(rng.integers(0, len(eligible)))]


def _pairs(value) -> tuple[tuple[int, int], ...]:
    return tuple((int(pair[0]), int(pair[1])) for pair in value)


def selection_from_payload(payload: Mapping) -> LagerNVSSamplingSelection:
    required = (
        "domain",
        "mode",
        "target_chunk",
        "reference_index",
        "source_indices",
        "target_indices",
        "native_source_indices",
        "native_target_indices",
        "source_processed_frames",
        "target_processed_frames",
        "source_raw_frames",
        "target_raw_frames",
        "target_known_mask",
    )
    missing = [key for key in required if key not in payload]
    if missing:
        raise KeyError(f"frozen selection missing {missing}")
    reference = payload["reference_index"]
    return LagerNVSSamplingSelection(
        domain=str(payload["domain"]),
        mode=str(payload["mode"]),
        target_chunk=int(payload["target_chunk"]),
        reference_index=(int(reference[0]), int(reference[1])),
        source_indices=_pairs(payload["source_indices"]),
        target_indices=_pairs(payload["target_indices"]),
        native_source_indices=_pairs(payload["native_source_indices"]),
        native_target_indices=_pairs(payload["native_target_indices"]),
        source_processed_frames=tuple(int(value) for value in payload["source_processed_frames"]),
        target_processed_frames=tuple(int(value) for value in payload["target_processed_frames"]),
        source_raw_frames=tuple(int(value) for value in payload["source_raw_frames"]),
        target_raw_frames=tuple(int(value) for value in payload["target_raw_frames"]),
        target_known_mask=tuple(bool(value) for value in payload["target_known_mask"]),
    )


def validate_memory4(memory4: torch.Tensor) -> torch.Tensor:
    if not isinstance(memory4, torch.Tensor):
        raise TypeError(f"memory4 must be a tensor, got {type(memory4).__name__}")
    if tuple(memory4.shape) != MEMORY_SHAPE and (
        memory4.ndim != 5 or tuple(memory4.shape[1:]) != MEMORY_SHAPE
    ):
        raise ValueError(
            f"memory4 must be {MEMORY_SHAPE} or [B,{','.join(str(v) for v in MEMORY_SHAPE)}], "
            f"got {tuple(memory4.shape)}"
        )
    if not torch.isfinite(memory4).all():
        raise FloatingPointError("memory4 contains NaN or Inf")
    return memory4


def save_precomputed_memory4(
    root: str | Path,
    video_id: str,
    *,
    memory4: torch.Tensor,
    source_indices,
    target_chunk: int,
    target_indices=None,
) -> Path:
    tensor = torch.as_tensor(memory4).detach().to(device="cpu", dtype=torch.float32).contiguous()
    if tuple(tensor.shape) != MEMORY_SHAPE:
        raise ValueError(f"saved memory4 must be {MEMORY_SHAPE}, got {tuple(tensor.shape)}")
    validate_memory4(tensor)
    path = sidecar_path(root, video_id, source_indices, target_chunk)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "memory4": tensor,
        "source_indices": torch.as_tensor(source_indices, dtype=torch.int64),
        "target_chunk": int(target_chunk),
    }
    if target_indices is not None:
        payload["target_indices"] = torch.as_tensor(target_indices, dtype=torch.int64)
    torch.save(payload, path)
    return path


def load_precomputed_memory4(root: str | Path, video_id: str, source_indices, target_chunk: int) -> torch.Tensor:
    remote = _remote_root(root)
    if remote is not None:
        path = storage_join(
            remote,
            video_id,
            f"{memory_cache_key(source_indices, target_chunk)}.pt",
        )
        if not path_exists(path):
            raise FileNotFoundError(
                "missing precomputed identity memory4 at "
                f"{path} for target_chunk={int(target_chunk)} "
                f"sources={np.asarray(source_indices).tolist()}"
            )
        payload = load_torch_pt(path, map_location="cpu", weights_only=False)
    else:
        path = sidecar_path(normalize_storage_path(str(root)), video_id, source_indices, target_chunk)
        if not path.is_file():
            raise FileNotFoundError(
                "missing precomputed identity memory4 at "
                f"{path} for target_chunk={int(target_chunk)} "
                f"sources={np.asarray(source_indices).tolist()}"
            )
        payload = torch.load(path, map_location="cpu", weights_only=False)
    stored = torch.as_tensor(payload["source_indices"], dtype=torch.int64)
    expected = torch.as_tensor(source_indices, dtype=torch.int64)
    if stored.shape != expected.shape or not torch.equal(stored, expected):
        raise RuntimeError(f"sidecar {path} source_indices do not match the frozen draw")
    if int(payload["target_chunk"]) != int(target_chunk):
        raise RuntimeError(f"sidecar {path} target_chunk does not match the frozen draw")
    memory4 = torch.as_tensor(payload["memory4"]).to(dtype=torch.float32).contiguous()
    if tuple(memory4.shape) != MEMORY_SHAPE:
        raise ValueError(f"sidecar {path} memory4 must be {MEMORY_SHAPE}, got {tuple(memory4.shape)}")
    return validate_memory4(memory4)


def _sidecar_tensor(payload: Mapping, path, key: str, shape: tuple[int, ...]) -> torch.Tensor:
    if key not in payload:
        raise KeyError(
            f"sidecar {path} has no {key!r}. Coverage-mask and 9-frame runs need the "
            "v3_inpaint cache (identity_memory9_v3_inpaint)."
        )
    tensor = torch.as_tensor(payload[key]).to(dtype=torch.float32).contiguous()
    if tuple(tensor.shape) != shape:
        raise ValueError(f"sidecar {path} {key} must be {shape}, got {tuple(tensor.shape)}")
    if not torch.isfinite(tensor).all():
        raise FloatingPointError(f"sidecar {path} {key} contains NaN or Inf")
    return tensor


def load_precomputed_memory_bundle(
    root: str | Path,
    video_id: str,
    source_indices,
    target_chunk: int,
    *,
    slots: int = 4,
    load_mask: bool = False,
) -> dict[str, torch.Tensor]:
    """Load memory4 and, when requested, the inpaint cache's mask and memory9 tensors.

    ``slots=4`` reads ``memory4`` and, if ``load_mask``, ``mask4`` plus ``memory9``/``mask9``
    (the dataloader publishes all three whenever a mask is requested). ``slots=9`` always
    reads ``memory4``, ``memory9``, ``mask4`` and ``mask9`` so add-mode can keep the
    4-frame sequence while the 9-frame branch uses the aligned latents.
    """

    slots = int(slots)
    if slots not in (4, 9):
        raise ValueError(f"identity memory slots must be 4 or 9, got {slots}")
    remote = _remote_root(root)
    if remote is not None:
        path = storage_join(
            remote,
            video_id,
            f"{memory_cache_key(source_indices, target_chunk)}.pt",
        )
        if not path_exists(path):
            raise FileNotFoundError(
                "missing precomputed identity memory at "
                f"{path} for target_chunk={int(target_chunk)} "
                f"sources={np.asarray(source_indices).tolist()}"
            )
        payload = load_torch_pt(path, map_location="cpu", weights_only=False)
    else:
        path = sidecar_path(normalize_storage_path(str(root)), video_id, source_indices, target_chunk)
        if not path.is_file():
            raise FileNotFoundError(
                "missing precomputed identity memory at "
                f"{path} for target_chunk={int(target_chunk)} "
                f"sources={np.asarray(source_indices).tolist()}"
            )
        payload = torch.load(path, map_location="cpu", weights_only=False)
    stored = torch.as_tensor(payload["source_indices"], dtype=torch.int64)
    expected = torch.as_tensor(source_indices, dtype=torch.int64)
    if stored.shape != expected.shape or not torch.equal(stored, expected):
        raise RuntimeError(f"sidecar {path} source_indices do not match the frozen draw")
    if int(payload["target_chunk"]) != int(target_chunk):
        raise RuntimeError(f"sidecar {path} target_chunk does not match the frozen draw")

    bundle = {"memory4": _sidecar_tensor(payload, path, "memory4", MEMORY_SHAPE)}
    if slots == 9 or load_mask:
        bundle["mask4"] = _sidecar_tensor(payload, path, "mask4", MASK4_SHAPE)
        bundle["memory9"] = _sidecar_tensor(payload, path, "memory9", MEMORY9_SHAPE)
        bundle["mask9"] = _sidecar_tensor(payload, path, "mask9", MASK9_SHAPE)
    return bundle


def resolve_predicted_memory4(
    *,
    memory_backend: str,
    identity_memory4: torch.Tensor | None,
    repencoder_memory4: torch.Tensor | None,
) -> torch.Tensor:
    """Choose the long-term memory4 tensor. Mid and recent stay outside this function."""

    if memory_backend == MEMORY_BACKEND_IDENTITY:
        memory = identity_memory4
        label = "precomputed identity memory4"
    elif memory_backend == MEMORY_BACKEND_REPENCODER:
        memory = repencoder_memory4
        label = "RepEncoder memory4"
    else:
        raise ValueError(
            f"memory_backend must be {MEMORY_BACKEND_REPENCODER!r} or "
            f"{MEMORY_BACKEND_IDENTITY!r}, got {memory_backend!r}"
        )
    if memory is None:
        raise RuntimeError(f"{label} is missing")
    return validate_memory4(memory)

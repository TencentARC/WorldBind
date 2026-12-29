"""Stamp nested training datasets with the identity-memory cache root."""

from __future__ import annotations

from helios.identity_memory.contract import MEMORY_BACKEND_IDENTITY


def _age_weights(values, *, label: str) -> tuple[float, ...]:
    weights = tuple(float(value) for value in (values or ()))
    if weights and (len(weights) != 4 or any(value < 0 for value in weights) or sum(weights) <= 0):
        raise ValueError(
            f"{label} must be empty or four non-negative values with a positive sum, got {weights}"
        )
    return weights


def attach_identity_memory(
    dataset,
    root: str,
    *,
    slots: int = 4,
    load_mask: bool = False,
    secondary_root: str | None = None,
    secondary_ratio: float = 0.0,
    primary_age_weights=(),
    secondary_age_weights=(),
) -> int:
    """Set ``memory_backend`` on every feature dataset under ``dataset``."""

    from torch.utils.data import ConcatDataset

    from helios.dataset.dataloader_ucpe_random_chunk import DA3HeliosFeatureRandomChunkDataset
    from helios.dataset.lagernvs_two_source_mix import LagerNVSMultiDomainDataset

    if isinstance(dataset, DA3HeliosFeatureRandomChunkDataset):
        slots = int(slots)
        if slots not in (4, 9):
            raise ValueError(f"identity_memory_slots must be 4 or 9, got {slots}")
        secondary_ratio = float(secondary_ratio)
        if not 0.0 <= secondary_ratio <= 1.0:
            raise ValueError(
                f"identity_memory_secondary_ratio must be in [0,1], got {secondary_ratio}"
            )
        if secondary_ratio > 0 and not secondary_root:
            raise ValueError(
                "identity_memory_secondary_ratio > 0 requires identity_memory_secondary_root"
            )
        primary_weights = _age_weights(
            primary_age_weights,
            label="identity_memory_primary_age_weights",
        )
        secondary_weights = _age_weights(
            secondary_age_weights,
            label="identity_memory_secondary_age_weights",
        )
        if secondary_weights and not secondary_root:
            raise ValueError(
                "identity_memory_secondary_age_weights requires identity_memory_secondary_root"
            )
        dataset.memory_backend = MEMORY_BACKEND_IDENTITY
        dataset.identity_memory_root = str(root)
        dataset.identity_memory_secondary_root = (
            None if secondary_root is None else str(secondary_root)
        )
        dataset.identity_memory_secondary_ratio = secondary_ratio
        dataset.identity_memory_primary_age_weights = primary_weights
        dataset.identity_memory_secondary_age_weights = secondary_weights
        dataset.identity_memory_slots = slots
        dataset.identity_use_memory_mask = bool(load_mask)
        return 1
    if isinstance(dataset, LagerNVSMultiDomainDataset):
        children = list(dataset.datasets.values())
    elif isinstance(dataset, ConcatDataset):
        children = list(dataset.datasets)
    else:
        children = []
    stamped = 0
    for child in children:
        stamped += attach_identity_memory(
            child,
            root,
            slots=slots,
            load_mask=load_mask,
            secondary_root=secondary_root,
            secondary_ratio=secondary_ratio,
            primary_age_weights=primary_age_weights,
            secondary_age_weights=secondary_age_weights,
        )
    if stamped == 0:
        raise TypeError(
            "identity memory did not find a DA3HeliosFeatureRandomChunkDataset under "
            f"{type(dataset).__name__}"
        )
    return stamped

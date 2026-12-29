"""Deterministic distributed LagerNVS domain routing.

The implementation is a two-domain specialization of LagerNVS v4's
``three_source_mix.py``. A complete distributed step uses one domain on every
rank; ranks then consume disjoint slices from the same deterministic index
stream. The legacy mode uses an exact DL3DV:OSP = 1:3 deck. The natural mode
derives each domain's batch count from its dataset length, preserving the
unweighted union's source proportions without mixing domains within a step.
The weighted modes route DL3DV:OSP-v1:Mind in an exact 1:3:1 ratio or
DL3DV:OSP-v1:Mind:Mind-1st in an exact 2:6:1:1 ratio.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass
import math
from typing import Any, Iterator

import numpy as np
from torch.utils.data import ConcatDataset, Dataset, Sampler


MIX_FORMAT = "helios_lagernvs_dl3dv_osp_1_3_v1"
NATURAL_MIX_FORMAT = "helios_lagernvs_dl3dv_osp_natural_v1"
FIXED_1_3_1_MIX_FORMAT = "helios_lagernvs_dl3dv_osp_mind_1_3_1_v1"
FIXED_2_6_1_1_MIX_FORMAT = "helios_lagernvs_dl3dv_osp_mind_mind1st_2_6_1_1_v1"
DL3DV_ONLY_MIX_FORMAT = "helios_lagernvs_dl3dv_only_v1"
FIXED_1_3_SAMPLING_MODE = "fixed_1_3"
NATURAL_SAMPLING_MODE = "natural"
FIXED_1_3_1_SAMPLING_MODE = "fixed_1_3_1"
FIXED_2_6_1_1_SAMPLING_MODE = "fixed_2_6_1_1"
DL3DV_ONLY_SAMPLING_MODE = "dl3dv_only"
DL3DV_ONLY_DOMAIN_NAMES = ("dl3dv",)
DOMAIN_NAMES = ("dl3dv", "osp")
THREE_DOMAIN_NAMES = ("dl3dv", "osp", "mind")
FOUR_DOMAIN_NAMES = ("dl3dv", "osp", "mind", "mind_1st")
DOMAIN_TO_ID = {name: index for index, name in enumerate(DOMAIN_NAMES)}
DOMAIN_STEPS_PER_CYCLE = {"dl3dv": 1, "osp": 3}
THREE_DOMAIN_STEPS_PER_CYCLE = {"dl3dv": 1, "osp": 3, "mind": 1}
FOUR_DOMAIN_STEPS_PER_CYCLE = {
    "dl3dv": 2,
    "osp": 6,
    "mind": 1,
    "mind_1st": 1,
}
CYCLE_STEPS = 4
_SCHEDULE_SEED_TAG = 0x53434844
_INDEX_SEED_TAG = 0x494E4458


def _require_nonnegative(name: str, value: int) -> int:
    value = int(value)
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


@dataclass(frozen=True)
class LagerNVSRoute:
    domain: str
    domain_id: int
    epoch: int
    step_in_epoch: int
    block_index: int
    position_in_block: int


@dataclass(frozen=True)
class LagerNVSSampleKey:
    domain: str
    domain_id: int
    sample_index: int
    domain_draw_index: int
    epoch: int
    step_in_epoch: int
    rank: int
    local_batch_index: int

    def to_metadata(self) -> dict[str, int | str]:
        return asdict(self)


@dataclass(frozen=True)
class LagerNVSResumePlan:
    """How to resume a checkpoint relative to the deterministic data epoch.

    A stateful loader snapshot taken exactly after its final batch is an
    exhausted iterator.  Re-loading that snapshot for the next outer epoch
    would produce zero batches and skip an epoch.  Boundary checkpoints must
    therefore start a fresh loader at the next epoch; only mid-epoch
    checkpoints restore the loader snapshot.
    """

    first_epoch: int
    update_step_in_epoch: int
    restore_dataloader_state: bool


def plan_lagernvs_resume(
    *,
    global_step: int,
    update_steps_per_epoch: int,
) -> LagerNVSResumePlan:
    global_step = _require_nonnegative("global_step", global_step)
    update_steps_per_epoch = int(update_steps_per_epoch)
    if update_steps_per_epoch <= 0:
        raise ValueError("update_steps_per_epoch must be positive")
    first_epoch, update_step_in_epoch = divmod(
        global_step,
        update_steps_per_epoch,
    )
    return LagerNVSResumePlan(
        first_epoch=first_epoch,
        update_step_in_epoch=update_step_in_epoch,
        restore_dataloader_state=update_step_in_epoch != 0,
    )


class LagerNVSStepSchedule:
    """Shuffle one exact ``1 + 3`` domain deck per four steps."""

    def __init__(self, *, steps_per_epoch: int, seed: int) -> None:
        self.steps_per_epoch = int(steps_per_epoch)
        self.seed = _require_nonnegative("seed", seed)
        if self.steps_per_epoch <= 0:
            raise ValueError("steps_per_epoch must be positive")
        if self.steps_per_epoch % CYCLE_STEPS:
            raise ValueError(
                f"steps_per_epoch must be divisible by {CYCLE_STEPS} for exact 1:3 routing"
            )
        self._base_deck = np.asarray(
            [
                DOMAIN_TO_ID[domain]
                for domain in DOMAIN_NAMES
                for _ in range(DOMAIN_STEPS_PER_CYCLE[domain])
            ],
            dtype=np.int64,
        )
        self._deck_cache: dict[tuple[int, int], np.ndarray] = {}

    def __len__(self) -> int:
        return self.steps_per_epoch

    def _deck(self, *, epoch: int, block_index: int) -> np.ndarray:
        epoch = _require_nonnegative("epoch", epoch)
        block_index = _require_nonnegative("block_index", block_index)
        key = (epoch, block_index)
        if key not in self._deck_cache:
            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [self.seed, epoch, block_index, _SCHEDULE_SEED_TAG]
                )
            )
            self._deck_cache[key] = rng.permutation(self._base_deck)
        return self._deck_cache[key]

    def route_at(self, *, epoch: int, step_in_epoch: int) -> LagerNVSRoute:
        epoch = _require_nonnegative("epoch", epoch)
        step_in_epoch = int(step_in_epoch)
        if not 0 <= step_in_epoch < self.steps_per_epoch:
            raise IndexError(
                f"step_in_epoch {step_in_epoch} outside [0,{self.steps_per_epoch})"
            )
        block_index, position = divmod(step_in_epoch, CYCLE_STEPS)
        domain_id = int(self._deck(epoch=epoch, block_index=block_index)[position])
        return LagerNVSRoute(
            domain=DOMAIN_NAMES[domain_id],
            domain_id=domain_id,
            epoch=epoch,
            step_in_epoch=step_in_epoch,
            block_index=block_index,
            position_in_block=position,
        )

    def routes(
        self,
        *,
        epoch: int,
        start_step: int = 0,
        stop_step: int | None = None,
    ) -> Iterator[LagerNVSRoute]:
        start_step = _require_nonnegative("start_step", start_step)
        stop_step = self.steps_per_epoch if stop_step is None else int(stop_step)
        if not start_step <= stop_step <= self.steps_per_epoch:
            raise ValueError(
                f"invalid step interval [{start_step},{stop_step}) for epoch length {self.steps_per_epoch}"
            )
        for step in range(start_step, stop_step):
            yield self.route_at(epoch=epoch, step_in_epoch=step)

    def domain_step_counts(
        self, *, epoch: int, completed_steps: int | None = None
    ) -> dict[str, int]:
        completed_steps = (
            self.steps_per_epoch if completed_steps is None else int(completed_steps)
        )
        if not 0 <= completed_steps <= self.steps_per_epoch:
            raise ValueError(
                f"completed_steps must be in [0,{self.steps_per_epoch}]"
            )
        counts = Counter(
            route.domain
            for route in self.routes(epoch=epoch, stop_step=completed_steps)
        )
        return {domain: int(counts[domain]) for domain in DOMAIN_NAMES}

    @property
    def target_step_counts(self) -> dict[str, int]:
        blocks = self.steps_per_epoch // CYCLE_STEPS
        return {
            domain: blocks * DOMAIN_STEPS_PER_CYCLE[domain]
            for domain in DOMAIN_NAMES
        }

    @property
    def target_ratios(self) -> dict[str, float]:
        return {
            domain: DOMAIN_STEPS_PER_CYCLE[domain] / CYCLE_STEPS
            for domain in DOMAIN_NAMES
        }


class LagerNVSNaturalStepSchedule:
    """Shuffle domain-homogeneous batches in native dataset-size proportion."""

    def __init__(
        self,
        dataset_sizes: Mapping[str, int],
        *,
        global_batch_size: int,
        seed: int,
        steps_per_epoch: int | None = None,
    ) -> None:
        if set(dataset_sizes) != set(DOMAIN_NAMES):
            raise ValueError(
                f"dataset_sizes must contain exactly {DOMAIN_NAMES}, got {tuple(dataset_sizes)}"
            )
        self.dataset_sizes = {
            domain: int(dataset_sizes[domain]) for domain in DOMAIN_NAMES
        }
        if any(size <= 0 for size in self.dataset_sizes.values()):
            raise ValueError("both DL3DV and OSP datasets must be non-empty")
        self.global_batch_size = int(global_batch_size)
        self.seed = _require_nonnegative("seed", seed)
        if self.global_batch_size <= 0:
            raise ValueError("global_batch_size must be positive")
        self._target_step_counts = {
            domain: math.ceil(size / self.global_batch_size)
            for domain, size in self.dataset_sizes.items()
        }
        natural_steps = sum(self._target_step_counts.values())
        if steps_per_epoch is not None and int(steps_per_epoch) != natural_steps:
            raise ValueError(
                "natural sampling derives steps_per_epoch from dataset sizes: "
                f"expected {natural_steps}, got {steps_per_epoch}"
            )
        self.steps_per_epoch = natural_steps
        self._route_cache: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return self.steps_per_epoch

    @property
    def target_step_counts(self) -> dict[str, int]:
        return dict(self._target_step_counts)

    @property
    def target_ratios(self) -> dict[str, float]:
        total = sum(self.dataset_sizes.values())
        return {
            domain: self.dataset_sizes[domain] / total for domain in DOMAIN_NAMES
        }

    def _routes_for_epoch(self, epoch: int) -> np.ndarray:
        epoch = _require_nonnegative("epoch", epoch)
        cached = self._route_cache.get(epoch)
        if cached is not None:
            return cached
        deck = np.asarray(
            [
                DOMAIN_TO_ID[domain]
                for domain in DOMAIN_NAMES
                for _ in range(self._target_step_counts[domain])
            ],
            dtype=np.int64,
        )
        rng = np.random.default_rng(
            np.random.SeedSequence([self.seed, epoch, _SCHEDULE_SEED_TAG, 0x4E415455])
        )
        routes = rng.permutation(deck)
        self._route_cache[epoch] = routes
        return routes

    def route_at(self, *, epoch: int, step_in_epoch: int) -> LagerNVSRoute:
        epoch = _require_nonnegative("epoch", epoch)
        step_in_epoch = int(step_in_epoch)
        if not 0 <= step_in_epoch < self.steps_per_epoch:
            raise IndexError(
                f"step_in_epoch {step_in_epoch} outside [0,{self.steps_per_epoch})"
            )
        domain_id = int(self._routes_for_epoch(epoch)[step_in_epoch])
        return LagerNVSRoute(
            domain=DOMAIN_NAMES[domain_id],
            domain_id=domain_id,
            epoch=epoch,
            step_in_epoch=step_in_epoch,
            block_index=0,
            position_in_block=step_in_epoch,
        )

    def routes(
        self,
        *,
        epoch: int,
        start_step: int = 0,
        stop_step: int | None = None,
    ) -> Iterator[LagerNVSRoute]:
        start_step = _require_nonnegative("start_step", start_step)
        stop_step = self.steps_per_epoch if stop_step is None else int(stop_step)
        if not start_step <= stop_step <= self.steps_per_epoch:
            raise ValueError(
                f"invalid step interval [{start_step},{stop_step}) for epoch length {self.steps_per_epoch}"
            )
        for step in range(start_step, stop_step):
            yield self.route_at(epoch=epoch, step_in_epoch=step)

    def domain_step_counts(
        self, *, epoch: int, completed_steps: int | None = None
    ) -> dict[str, int]:
        completed_steps = (
            self.steps_per_epoch if completed_steps is None else int(completed_steps)
        )
        if not 0 <= completed_steps <= self.steps_per_epoch:
            raise ValueError(
                f"completed_steps must be in [0,{self.steps_per_epoch}]"
            )
        counts = Counter(
            route.domain
            for route in self.routes(epoch=epoch, stop_step=completed_steps)
        )
        return {domain: int(counts[domain]) for domain in DOMAIN_NAMES}


class LagerNVSWeightedStepSchedule:
    """Shuffle an exact positive-integer domain deck per cycle."""

    def __init__(
        self,
        domain_steps_per_cycle: Mapping[str, int],
        *,
        steps_per_epoch: int,
        seed: int,
        seed_tag: int = 0x313331,
    ) -> None:
        self.domain_names = tuple(str(domain) for domain in domain_steps_per_cycle)
        self.domain_steps_per_cycle = {
            domain: int(domain_steps_per_cycle[domain]) for domain in self.domain_names
        }
        if not self.domain_names:
            raise ValueError("weighted routing requires at least one domain")
        if any(weight <= 0 for weight in self.domain_steps_per_cycle.values()):
            raise ValueError("every domain step weight must be positive")
        self.steps_per_epoch = int(steps_per_epoch)
        self.seed = _require_nonnegative("seed", seed)
        self.seed_tag = _require_nonnegative("seed_tag", seed_tag)
        self.cycle_steps = sum(self.domain_steps_per_cycle.values())
        if self.steps_per_epoch <= 0:
            raise ValueError("steps_per_epoch must be positive")
        if self.steps_per_epoch % self.cycle_steps:
            raise ValueError(
                f"steps_per_epoch must be divisible by {self.cycle_steps} "
                "for exact weighted routing"
            )
        domain_to_id = {
            domain: domain_id for domain_id, domain in enumerate(self.domain_names)
        }
        self._base_deck = np.asarray(
            [
                domain_to_id[domain]
                for domain in self.domain_names
                for _ in range(self.domain_steps_per_cycle[domain])
            ],
            dtype=np.int64,
        )
        self._deck_cache: dict[tuple[int, int], np.ndarray] = {}

    def __len__(self) -> int:
        return self.steps_per_epoch

    def _deck(self, *, epoch: int, block_index: int) -> np.ndarray:
        epoch = _require_nonnegative("epoch", epoch)
        block_index = _require_nonnegative("block_index", block_index)
        key = (epoch, block_index)
        if key not in self._deck_cache:
            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [self.seed, epoch, block_index, _SCHEDULE_SEED_TAG, self.seed_tag]
                )
            )
            self._deck_cache[key] = rng.permutation(self._base_deck)
        return self._deck_cache[key]

    def route_at(self, *, epoch: int, step_in_epoch: int) -> LagerNVSRoute:
        epoch = _require_nonnegative("epoch", epoch)
        step_in_epoch = int(step_in_epoch)
        if not 0 <= step_in_epoch < self.steps_per_epoch:
            raise IndexError(
                f"step_in_epoch must be in [0,{self.steps_per_epoch}), "
                f"got {step_in_epoch}"
            )
        block_index, position = divmod(step_in_epoch, self.cycle_steps)
        domain_id = int(self._deck(epoch=epoch, block_index=block_index)[position])
        return LagerNVSRoute(
            domain=self.domain_names[domain_id],
            domain_id=domain_id,
            epoch=epoch,
            step_in_epoch=step_in_epoch,
            block_index=block_index,
            position_in_block=position,
        )

    def routes(
        self,
        *,
        epoch: int,
        start_step: int = 0,
        stop_step: int | None = None,
    ) -> Iterator[LagerNVSRoute]:
        start_step = _require_nonnegative("start_step", start_step)
        stop_step = self.steps_per_epoch if stop_step is None else int(stop_step)
        if not start_step <= stop_step <= self.steps_per_epoch:
            raise ValueError(
                f"expected 0 <= start_step <= stop_step <= {self.steps_per_epoch}, "
                f"got start_step={start_step}, stop_step={stop_step}"
            )
        for step in range(start_step, stop_step):
            yield self.route_at(epoch=epoch, step_in_epoch=step)

    def domain_step_counts(
        self,
        *,
        epoch: int,
        completed_steps: int | None = None,
    ) -> dict[str, int]:
        completed_steps = (
            self.steps_per_epoch if completed_steps is None else int(completed_steps)
        )
        if not 0 <= completed_steps <= self.steps_per_epoch:
            raise ValueError(
                f"completed_steps must be in [0,{self.steps_per_epoch}]"
            )
        counts = Counter(
            route.domain
            for route in self.routes(epoch=epoch, stop_step=completed_steps)
        )
        return {domain: int(counts[domain]) for domain in self.domain_names}

    @property
    def target_step_counts(self) -> dict[str, int]:
        cycles = self.steps_per_epoch // self.cycle_steps
        return {
            domain: cycles * self.domain_steps_per_cycle[domain]
            for domain in self.domain_names
        }

    @property
    def target_ratios(self) -> dict[str, float]:
        return {
            domain: self.domain_steps_per_cycle[domain] / self.cycle_steps
            for domain in self.domain_names
        }


class LagerNVSDistributedBatchSampler(Sampler[list[LagerNVSSampleKey]]):
    """Yield synchronized-domain, rank-sharded batches without collectives."""

    def __init__(
        self,
        dataset_sizes: Mapping[str, int],
        *,
        steps_per_epoch: int | None,
        batch_size_per_rank: int,
        num_replicas: int,
        rank: int,
        seed: int,
        sampling_mode: str = FIXED_1_3_SAMPLING_MODE,
        epoch: int = 0,
        start_step: int = 0,
    ) -> None:
        self.sampling_mode = str(sampling_mode)
        if self.sampling_mode == FIXED_1_3_1_SAMPLING_MODE:
            self.domain_names = THREE_DOMAIN_NAMES
        elif self.sampling_mode == FIXED_2_6_1_1_SAMPLING_MODE:
            self.domain_names = FOUR_DOMAIN_NAMES
        elif self.sampling_mode == DL3DV_ONLY_SAMPLING_MODE:
            self.domain_names = DL3DV_ONLY_DOMAIN_NAMES
        else:
            self.domain_names = DOMAIN_NAMES
        if set(dataset_sizes) != set(self.domain_names):
            raise ValueError(
                f"dataset_sizes must contain exactly {self.domain_names}, "
                f"got {tuple(dataset_sizes)}"
            )
        self.dataset_sizes = {
            domain: int(dataset_sizes[domain]) for domain in self.domain_names
        }
        if any(size <= 0 for size in self.dataset_sizes.values()):
            raise ValueError("every configured dataset domain must be non-empty")
        self.batch_size_per_rank = int(batch_size_per_rank)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = _require_nonnegative("seed", seed)
        if self.batch_size_per_rank <= 0:
            raise ValueError("batch_size_per_rank must be positive")
        if self.num_replicas <= 0:
            raise ValueError("num_replicas must be positive")
        if not 0 <= self.rank < self.num_replicas:
            raise ValueError(f"rank must be in [0,{self.num_replicas}), got {self.rank}")
        if any(size < self.global_batch_size for size in self.dataset_sizes.values()):
            raise ValueError(
                "each domain must contain at least one global batch so ranks can be disjoint"
            )
        if self.sampling_mode == FIXED_1_3_SAMPLING_MODE:
            if steps_per_epoch is None:
                raise ValueError("fixed_1_3 sampling requires steps_per_epoch")
            self.schedule = LagerNVSStepSchedule(
                steps_per_epoch=steps_per_epoch,
                seed=self.seed,
            )
            self.mix_format = MIX_FORMAT
        elif self.sampling_mode == NATURAL_SAMPLING_MODE:
            self.schedule = LagerNVSNaturalStepSchedule(
                self.dataset_sizes,
                global_batch_size=self.global_batch_size,
                seed=self.seed,
                steps_per_epoch=steps_per_epoch,
            )
            self.mix_format = NATURAL_MIX_FORMAT
        elif self.sampling_mode == FIXED_1_3_1_SAMPLING_MODE:
            if steps_per_epoch is None:
                raise ValueError("fixed_1_3_1 sampling requires steps_per_epoch")
            self.schedule = LagerNVSWeightedStepSchedule(
                THREE_DOMAIN_STEPS_PER_CYCLE,
                steps_per_epoch=steps_per_epoch,
                seed=self.seed,
            )
            self.mix_format = FIXED_1_3_1_MIX_FORMAT
        elif self.sampling_mode == FIXED_2_6_1_1_SAMPLING_MODE:
            if steps_per_epoch is None:
                raise ValueError("fixed_2_6_1_1 sampling requires steps_per_epoch")
            self.schedule = LagerNVSWeightedStepSchedule(
                FOUR_DOMAIN_STEPS_PER_CYCLE,
                steps_per_epoch=steps_per_epoch,
                seed=self.seed,
                seed_tag=0x32363131,
            )
            self.mix_format = FIXED_2_6_1_1_MIX_FORMAT
        elif self.sampling_mode == DL3DV_ONLY_SAMPLING_MODE:
            if steps_per_epoch is None:
                steps_per_epoch = math.ceil(self.dataset_sizes["dl3dv"] / self.global_batch_size)
            self.schedule = LagerNVSWeightedStepSchedule(
                {"dl3dv": 1},
                steps_per_epoch=steps_per_epoch,
                seed=self.seed,
                seed_tag=0x444C3344,
            )
            self.mix_format = DL3DV_ONLY_MIX_FORMAT
        else:
            raise ValueError(
                "sampling_mode must be one of "
                f"{FIXED_1_3_SAMPLING_MODE!r}, {NATURAL_SAMPLING_MODE!r}, "
                f"{FIXED_1_3_1_SAMPLING_MODE!r}, "
                f"{FIXED_2_6_1_1_SAMPLING_MODE!r}, {DL3DV_ONLY_SAMPLING_MODE!r}; "
                f"got {self.sampling_mode!r}"
            )
        self.epoch = 0
        self.start_step = 0
        self._next_step = 0
        self._index_stream_cache: dict[tuple[int, int], np.ndarray] = {}
        self.set_epoch(epoch, start_step=start_step)

    @property
    def global_batch_size(self) -> int:
        return self.batch_size_per_rank * self.num_replicas

    def __len__(self) -> int:
        return self.schedule.steps_per_epoch - self.start_step

    def set_epoch(self, epoch: int, *, start_step: int = 0) -> None:
        epoch = _require_nonnegative("epoch", epoch)
        start_step = _require_nonnegative("start_step", start_step)
        if start_step > self.schedule.steps_per_epoch:
            raise ValueError(
                f"start_step must not exceed {self.schedule.steps_per_epoch}"
            )
        self.epoch = epoch
        self.start_step = start_step
        self._next_step = start_step
        self._index_stream_cache.clear()

    def _domain_index_stream(self, *, domain_id: int) -> np.ndarray:
        key = (self.epoch, int(domain_id))
        cached = self._index_stream_cache.get(key)
        if cached is not None:
            return cached
        domain = self.domain_names[domain_id]
        size = self.dataset_sizes[domain]
        domain_steps = self.schedule.domain_step_counts(epoch=self.epoch)[domain]
        required = domain_steps * self.global_batch_size
        chunks: list[np.ndarray] = []
        filled = 0
        permutation_cycle = 0
        partial_batch_tail = np.empty(0, dtype=np.int64)
        while filled < required:
            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [
                        self.seed,
                        self.epoch,
                        domain_id,
                        permutation_cycle,
                        _INDEX_SEED_TAG,
                    ]
                )
            )
            permutation = rng.permutation(size)
            partial_count = filled % self.global_batch_size
            if partial_count:
                missing = self.global_batch_size - partial_count
                allowed = ~np.isin(permutation, partial_batch_tail)
                if int(allowed.sum()) < missing:
                    raise RuntimeError(
                        "cannot complete a duplicate-free global batch: "
                        f"domain={domain} size={size} global_batch={self.global_batch_size}"
                    )
                permutation = np.concatenate((permutation[allowed], permutation[~allowed]))
            take = min(size, required - filled)
            selected = permutation[:take]
            chunks.append(selected)
            filled += take
            new_partial_count = filled % self.global_batch_size
            if new_partial_count:
                partial_batch_tail = np.concatenate((partial_batch_tail, selected))[
                    -new_partial_count:
                ]
            else:
                partial_batch_tail = np.empty(0, dtype=np.int64)
            permutation_cycle += 1
        stream = np.concatenate(chunks)
        if stream.shape != (required,):
            raise RuntimeError(
                f"invalid {domain} index stream shape {stream.shape}, expected {(required,)}"
            )
        self._index_stream_cache[key] = stream
        return stream

    def _sample_key(
        self,
        *,
        route: LagerNVSRoute,
        domain_occurrence: int,
        local_batch_index: int,
    ) -> LagerNVSSampleKey:
        global_offset = self.rank * self.batch_size_per_rank + local_batch_index
        draw_index = domain_occurrence * self.global_batch_size + global_offset
        sample_index = int(
            self._domain_index_stream(domain_id=route.domain_id)[draw_index]
        )
        return LagerNVSSampleKey(
            domain=route.domain,
            domain_id=route.domain_id,
            sample_index=sample_index,
            domain_draw_index=draw_index,
            epoch=route.epoch,
            step_in_epoch=route.step_in_epoch,
            rank=self.rank,
            local_batch_index=local_batch_index,
        )

    def __iter__(self) -> Iterator[list[LagerNVSSampleKey]]:
        seen = Counter(
            route.domain
            for route in self.schedule.routes(epoch=self.epoch, stop_step=self.start_step)
        )
        for route in self.schedule.routes(epoch=self.epoch, start_step=self.start_step):
            occurrence = int(seen[route.domain])
            batch = [
                self._sample_key(
                    route=route,
                    domain_occurrence=occurrence,
                    local_batch_index=local_index,
                )
                for local_index in range(self.batch_size_per_rank)
            ]
            seen[route.domain] += 1
            self._next_step = route.step_in_epoch + 1
            yield batch

    def audit_record(self, *, completed_steps: int | None = None) -> dict[str, Any]:
        completed_steps = self._next_step if completed_steps is None else int(completed_steps)
        step_counts = self.schedule.domain_step_counts(
            epoch=self.epoch,
            completed_steps=completed_steps,
        )
        denominator = max(1, completed_steps)
        record = {
            "format": self.mix_format,
            "sampling_mode": self.sampling_mode,
            "seed": self.seed,
            "epoch": self.epoch,
            "completed_steps": completed_steps,
            "steps_per_epoch": self.schedule.steps_per_epoch,
            "start_step": self.start_step,
            "rank": self.rank,
            "num_replicas": self.num_replicas,
            "batch_size_per_rank": self.batch_size_per_rank,
            "global_batch_size": self.global_batch_size,
            "domain_names": list(self.domain_names),
            "dataset_sizes": dict(self.dataset_sizes),
            "target_step_counts_per_epoch": self.schedule.target_step_counts,
            "target_ratios": self.schedule.target_ratios,
            "domain_step_counts": step_counts,
            "domain_global_sample_counts": {
                domain: count * self.global_batch_size
                for domain, count in step_counts.items()
            },
            "realized_step_ratios": {
                domain: count / denominator for domain, count in step_counts.items()
            },
        }
        if self.sampling_mode == FIXED_1_3_SAMPLING_MODE:
            record["target_step_counts_per_cycle"] = dict(DOMAIN_STEPS_PER_CYCLE)
        elif self.sampling_mode == FIXED_1_3_1_SAMPLING_MODE:
            record["target_step_counts_per_cycle"] = dict(
                THREE_DOMAIN_STEPS_PER_CYCLE
            )
        return record

    def state_dict(self) -> dict[str, Any]:
        return self.audit_record()

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("format") != self.mix_format:
            raise ValueError(f"unexpected mix state format {state.get('format')!r}")
        expected = {
            "seed": self.seed,
            "steps_per_epoch": self.schedule.steps_per_epoch,
            "num_replicas": self.num_replicas,
            "batch_size_per_rank": self.batch_size_per_rank,
            "dataset_sizes": self.dataset_sizes,
        }
        # The saved rank is not part of the cursor. Distributed checkpoint can
        # hand every process one rank's snapshot; sampling still uses self.rank.
        if self.sampling_mode == FIXED_1_3_1_SAMPLING_MODE:
            expected["domain_names"] = list(self.domain_names)
        for name, value in expected.items():
            if state.get(name) != value:
                raise ValueError(
                    f"mix resume field {name!r} differs: checkpoint={state.get(name)!r}, runtime={value!r}"
                )
        self.set_epoch(
            int(state["epoch"]),
            start_step=int(state["completed_steps"]),
        )


def _set_epoch(dataset: Dataset, epoch: int) -> None:
    setter = getattr(dataset, "set_epoch", None)
    if callable(setter):
        setter(epoch)
        return
    if isinstance(dataset, ConcatDataset):
        for child in dataset.datasets:
            _set_epoch(child, epoch)


class LagerNVSMultiDomainDataset(Dataset):
    """Route typed sample keys to one configured dataset domain."""

    metadata_key = "_lagernvs_mix"

    def __init__(
        self,
        datasets: Mapping[str, Dataset],
        *,
        domain_names: tuple[str, ...],
    ) -> None:
        self.domain_names = tuple(str(domain) for domain in domain_names)
        if set(datasets) != set(self.domain_names):
            raise ValueError(
                f"datasets must contain exactly {self.domain_names}, got {tuple(datasets)}"
            )
        self.datasets = {domain: datasets[domain] for domain in self.domain_names}
        if any(len(dataset) <= 0 for dataset in self.datasets.values()):
            raise ValueError("every configured dataset domain must be non-empty")

    @property
    def dataset_sizes(self) -> dict[str, int]:
        return {domain: len(dataset) for domain, dataset in self.datasets.items()}

    def __len__(self) -> int:
        return sum(self.dataset_sizes.values())

    def set_epoch(self, epoch: int) -> None:
        epoch = _require_nonnegative("epoch", epoch)
        for dataset in self.datasets.values():
            _set_epoch(dataset, epoch)

    def __getitem__(self, key: LagerNVSSampleKey) -> dict[str, Any]:
        if not isinstance(key, LagerNVSSampleKey):
            raise TypeError(
                f"{type(self).__name__} requires LagerNVSSampleKey indices; "
                "plain integer sampling would bypass the distributed mix contract"
            )
        domain_dataset = self.datasets[key.domain]
        # Apply the schedule epoch inside the worker process.  This remains
        # correct with persistent DataLoader workers, whose dataset copies do
        # not observe a main-process ``dataset.set_epoch`` mutation.
        _set_epoch(domain_dataset, key.epoch)
        value = domain_dataset[key.sample_index]
        if not isinstance(value, Mapping):
            raise TypeError(
                f"{key.domain} child dataset must return a mapping, got {type(value).__name__}"
            )
        if self.metadata_key in value:
            raise KeyError(f"child sample already contains reserved key {self.metadata_key!r}")
        result = dict(value)
        result[self.metadata_key] = key.to_metadata()
        return result


class LagerNVSTwoDomainDataset(LagerNVSMultiDomainDataset):
    def __init__(self, datasets: Mapping[str, Dataset]) -> None:
        super().__init__(datasets, domain_names=DOMAIN_NAMES)


class LagerNVSThreeDomainDataset(LagerNVSMultiDomainDataset):
    def __init__(self, datasets: Mapping[str, Dataset]) -> None:
        super().__init__(datasets, domain_names=THREE_DOMAIN_NAMES)


class LagerNVSFourDomainDataset(LagerNVSMultiDomainDataset):
    def __init__(self, datasets: Mapping[str, Dataset]) -> None:
        super().__init__(datasets, domain_names=FOUR_DOMAIN_NAMES)


class LagerNVSDL3DVOnlyDataset(LagerNVSMultiDomainDataset):
    def __init__(self, datasets: Mapping[str, Dataset]) -> None:
        super().__init__(datasets, domain_names=DL3DV_ONLY_DOMAIN_NAMES)


__all__ = [
    "CYCLE_STEPS",
    "DL3DV_ONLY_DOMAIN_NAMES",
    "DL3DV_ONLY_MIX_FORMAT",
    "DL3DV_ONLY_SAMPLING_MODE",
    "DOMAIN_NAMES",
    "DOMAIN_STEPS_PER_CYCLE",
    "FIXED_1_3_1_MIX_FORMAT",
    "FIXED_1_3_1_SAMPLING_MODE",
    "FIXED_2_6_1_1_MIX_FORMAT",
    "FIXED_2_6_1_1_SAMPLING_MODE",
    "FIXED_1_3_SAMPLING_MODE",
    "FOUR_DOMAIN_NAMES",
    "FOUR_DOMAIN_STEPS_PER_CYCLE",
    "LagerNVSDL3DVOnlyDataset",
    "LagerNVSDistributedBatchSampler",
    "LagerNVSFourDomainDataset",
    "LagerNVSMultiDomainDataset",
    "LagerNVSNaturalStepSchedule",
    "LagerNVSResumePlan",
    "LagerNVSRoute",
    "LagerNVSSampleKey",
    "LagerNVSStepSchedule",
    "LagerNVSThreeDomainDataset",
    "LagerNVSTwoDomainDataset",
    "LagerNVSWeightedStepSchedule",
    "MIX_FORMAT",
    "NATURAL_MIX_FORMAT",
    "NATURAL_SAMPLING_MODE",
    "THREE_DOMAIN_NAMES",
    "THREE_DOMAIN_STEPS_PER_CYCLE",
    "plan_lagernvs_resume",
]

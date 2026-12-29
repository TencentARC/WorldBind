"""Build one chunk's identity bank from its nine source frames.

Slot identity comes from a caller-supplied matcher. With no matcher every
valid cell is a new slot. A read pastes the chosen observation at its own xyz.
"""

from __future__ import annotations

import numpy as np

from helios.identity_memory.bank import (
    CELL,
    IdentityMemoryBank,
    cell_center,
    cell_index,
)


def denormalize_intrinsics(k_norm, height: int, width: int) -> np.ndarray:
    """``camera_K_norm`` is ``[fx/W, fy/H, cx/W, cy/H]``."""

    values = np.asarray(k_norm, np.float64).reshape(-1)
    if values.shape != (4,):
        raise ValueError(f"K_norm must have 4 values, got {values.shape}")
    return np.array(
        [
            values[0] * float(width),
            values[1] * float(height),
            values[2] * float(width),
            values[3] * float(height),
        ],
        np.float32,
    )


def unproject_c2w(u: float, v: float, z: float, c2w, intr) -> np.ndarray | None:
    if z <= 1e-4 or not np.isfinite(z):
        return None
    fx, fy, cx, cy = (float(value) for value in np.asarray(intr).reshape(-1)[:4])
    if fx == 0.0 or fy == 0.0:
        return None
    local = np.array([(u - cx) / fx * z, (v - cy) / fy * z, z, 1.0], np.float64)
    world = np.asarray(c2w, np.float64) @ local
    return world[:3].astype(np.float32)


def cell_median_depth(depth: np.ndarray, cell: int = CELL) -> np.ndarray:
    image = np.asarray(depth, np.float32)
    if image.ndim != 2:
        raise ValueError(f"depth must be HxW, got {image.shape}")
    height, width = image.shape
    if height % cell or width % cell:
        raise ValueError(f"depth {height}x{width} is not divisible by cell {cell}")
    rows, cols = height // cell, width // cell
    patches = image.reshape(rows, cell, cols, cell)
    return np.median(patches, axis=(1, 3)).reshape(-1).astype(np.float32)


def cell_centers(height: int, width: int, cell: int = CELL) -> np.ndarray:
    rows, cols = height // cell, width // cell
    xy = np.zeros((rows * cols, 2), np.float32)
    for row in range(rows):
        for col in range(cols):
            xy[row * cols + col] = cell_center(row, col, cell)
    return xy


def build_bank_from_source_frames(
    rgbs: list[np.ndarray],
    depths: list[np.ndarray],
    c2ws: list[np.ndarray],
    intrs: list[np.ndarray],
    match_centers=None,
    cov_min: float = 0.5,
) -> IdentityMemoryBank:
    """Match nine source frames in the order given, then store pose-gated patches.

    ``match_centers(src_rgb, tgt_rgb, xy)`` returns ``(new_xy [N,2], score [N])``.
    A landing is kept when its score is strictly above ``cov_min``. Greedy
    assignment gives each destination cell and each slot at most one match.
    Cells that do not match give birth to a new slot.
    """

    count = len(rgbs)
    if count == 0 or not (count == len(depths) == len(c2ws) == len(intrs)):
        raise ValueError("rgb, depth, c2w and intrinsics lists must be non-empty and aligned")
    height, width = rgbs[0].shape[:2]
    bank = IdentityMemoryBank(height, width)
    xy = cell_centers(height, width, bank.cell)
    written: list[tuple[int, int, int]] = []

    def valid_cells(zrow: np.ndarray) -> list[int]:
        return [index for index, depth in enumerate(zrow.tolist()) if depth > 1e-4]

    def store(frame: int, cell: int, slot_id: int, zrow: np.ndarray) -> bool:
        u, v = float(xy[cell, 0]), float(xy[cell, 1])
        xyz = unproject_c2w(u, v, float(zrow[cell]), c2ws[frame], intrs[frame])
        if xyz is None:
            return False
        return bank.write(slot_id, frame, u, v, xyz, rgbs[frame], c2ws[frame])

    first_depth = cell_median_depth(depths[0], bank.cell)
    for cell in valid_cells(first_depth):
        slot_id = bank.open_slot(0)
        if store(0, cell, slot_id, first_depth):
            written.append((0, cell, slot_id))

    for frame in range(1, count):
        zrow = cell_median_depth(depths[frame], bank.cell)
        hits: dict[int, int] = {}
        if match_centers is not None and written:
            claims: list[tuple[float, int, int]] = []
            refs = sorted({ref for ref, _cell, _slot in written})
            for ref in refs:
                new_xy, score = match_centers(rgbs[ref], rgbs[frame], xy)
                new_xy = np.asarray(new_xy, np.float32)
                score = np.asarray(score, np.float32)
                owners: dict[int, list[int]] = {}
                for src_frame, cell, slot_id in written:
                    if src_frame != ref:
                        continue
                    owners.setdefault(cell, []).append(slot_id)
                for src, slot_ids in owners.items():
                    if float(score[src]) <= float(cov_min):
                        continue
                    nu, nv = float(new_xy[src, 0]), float(new_xy[src, 1])
                    if not (0.0 <= nu < width and 0.0 <= nv < height):
                        continue
                    dest = cell_index(nu, nv, width, bank.cell)
                    if dest < 0 or dest >= zrow.shape[0] or float(zrow[dest]) <= 1e-4:
                        continue
                    for slot_id in slot_ids:
                        claims.append((float(score[src]), slot_id, dest))
            claims.sort(key=lambda item: item[0], reverse=True)
            taken_cell: set[int] = set()
            taken_slot: set[int] = set()
            for _score, slot_id, dest in claims:
                if dest in taken_cell or slot_id in taken_slot:
                    continue
                taken_cell.add(dest)
                taken_slot.add(slot_id)
                hits[dest] = slot_id
        for dest, slot_id in hits.items():
            if store(frame, dest, slot_id, zrow):
                written.append((frame, dest, slot_id))
        for cell in valid_cells(zrow):
            if cell in hits:
                continue
            slot_id = bank.open_slot(frame)
            if store(frame, cell, slot_id, zrow):
                written.append((frame, cell, slot_id))
    return bank


def render_four_targets(bank: IdentityMemoryBank, target_c2ws, target_intrs) -> list[np.ndarray]:
    if len(target_c2ws) != 4 or len(target_intrs) != 4:
        raise ValueError("expected 4 target cameras")
    canvases = []
    for c2w, intr in zip(target_c2ws, target_intrs):
        canvas, _drawn = bank.read(np.asarray(c2w), np.asarray(intr))
        canvases.append(canvas)
    return canvases

"""Pose-gated identity memory.

A slot is an identity, not a fused xyz. Each stored observation keeps the
32x32 patch and the xyz of the frame that wrote it. A write is kept when the
camera center moves by more than ``trans_thresh`` or the optical axis turns
by more than ``rot_deg``. A read, inside one slot, keeps observations whose
xyz projects in front of the query camera with the patch center inside the
frame, then picks the observation whose source camera center is closest to
the query camera center. That patch is pasted at the projection of its own
xyz. One optical-axis z-buffer resolves overlap across slots.
"""

from __future__ import annotations

import numpy as np

CELL = 32
DEFAULT_TRANS_THRESH = 0.04
DEFAULT_ROT_DEG = 8.0
DEFAULT_OBS_CAP = 32
HELIOS_HEIGHT = 384
HELIOS_WIDTH = 640


def grid_shape(height: int, width: int, cell: int = CELL) -> tuple[int, int]:
    """Return ``(rows, cols)`` for a grid of ``cell`` pixels."""

    height = int(height)
    width = int(width)
    cell = int(cell)
    if cell <= 0:
        raise ValueError("cell must be positive")
    if height % cell or width % cell:
        raise ValueError(
            f"image {height}x{width} is not divisible by cell {cell}"
        )
    return height // cell, width // cell


def cell_center(row: int, col: int, cell: int = CELL) -> tuple[float, float]:
    """Pixel center of one grid cell. For cell 32 this is ``(col, row) * 32 + 15.5``."""

    half = float(cell) * 0.5 - 0.5
    return float(col) * cell + half, float(row) * cell + half


def cell_index(u: float, v: float, width: int, cell: int = CELL) -> int:
    """Row-major index of the cell that contains pixel ``(u, v)``."""

    cols = int(width) // int(cell)
    col = int(u) // int(cell)
    row = int(v) // int(cell)
    return row * cols + col


def camera_center_and_forward(c2w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Camera center and optical axis of a camera-to-world matrix.

    The center is ``c2w[:3, 3]``, which is ``-R^T t`` of the matching
    world-to-camera pose. The forward axis is the camera +Z column.
    """

    pose = np.asarray(c2w, np.float64)
    if pose.shape != (4, 4):
        raise ValueError(f"c2w must be 4x4, got {pose.shape}")
    center = pose[:3, 3].astype(np.float32)
    forward = pose[:3, 2].astype(np.float32)
    return center, forward


def project_xyz(xyz: np.ndarray, c2w: np.ndarray, intr: np.ndarray):
    """Project a world point through ``c2w``. Returns ``(u, v, z)`` or None."""

    pose = np.asarray(c2w, np.float64)
    point = pose[:3, :3].T @ (np.asarray(xyz, np.float64) - pose[:3, 3])
    z = float(point[2])
    if z <= 1e-4:
        return None
    fx, fy, cx, cy = (float(value) for value in np.asarray(intr).reshape(-1)[:4])
    u = fx * float(point[0]) / z + cx
    v = fy * float(point[1]) / z + cy
    return u, v, z


def pose_close(c0, f0, c1, f1, trans_thresh: float, rot_deg: float) -> bool:
    """True when two cameras are too similar to store another observation."""

    if float(np.linalg.norm(np.asarray(c0) - np.asarray(c1))) > float(trans_thresh):
        return False
    a = np.asarray(f0, np.float64)
    b = np.asarray(f1, np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-8)
    b = b / max(float(np.linalg.norm(b)), 1e-8)
    angle = np.degrees(np.arccos(np.clip(float(np.dot(a, b)), -1.0, 1.0)))
    return angle <= float(rot_deg)


def crop_patch(rgb: np.ndarray, u: float, v: float, cell: int = CELL):
    """``cell`` square whose center pixel is ``(u, v)``. Out-of-frame pixels stay 0."""

    height, width = rgb.shape[:2]
    x0 = int(round(float(u) - (cell * 0.5 - 0.5)))
    y0 = int(round(float(v) - (cell * 0.5 - 0.5)))
    patch = np.zeros((cell, cell, 3), np.uint8)
    valid = np.zeros((cell, cell), np.uint8)
    x1, y1 = x0 + cell, y0 + cell
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(width, x1), min(height, y1)
    if sx1 > sx0 and sy1 > sy0:
        patch[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
        valid[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = 1
    return patch, valid


class Slot:
    """One identity. The first xyz is only a hint; every observation keeps its own."""

    __slots__ = ("status", "fail", "last_uv", "xyz_samples", "n_xyz", "obs", "birth")

    def __init__(self, birth: int):
        self.status = "living"
        self.fail = 0
        self.last_uv = None
        self.xyz_samples: list[np.ndarray] = []
        self.n_xyz = 0
        self.obs: list[dict] = []
        self.birth = int(birth)

    def add_xyz(self, xyz: np.ndarray) -> None:
        if self.xyz_samples:
            return
        self.xyz_samples.append(np.asarray(xyz, np.float32).copy())
        self.n_xyz = 1

    def xyz(self):
        if not self.xyz_samples:
            return None
        return self.xyz_samples[0]


def _paste(canvas: np.ndarray, zbuf: np.ndarray, patch: np.ndarray, valid: np.ndarray,
           u: float, v: float, z: float, cell: int) -> None:
    height, width = canvas.shape[:2]
    x0 = int(round(float(u) - (cell * 0.5 - 0.5)))
    y0 = int(round(float(v) - (cell * 0.5 - 0.5)))
    x1, y1 = x0 + cell, y0 + cell
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(width, x1), min(height, y1)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    src = valid[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0].astype(bool)
    nearer = src & (z < zbuf[sy0:sy1, sx0:sx1])
    if not np.any(nearer):
        return
    region = canvas[sy0:sy1, sx0:sx1]
    colors = patch[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0]
    region[nearer] = colors[nearer]
    zbuf[sy0:sy1, sx0:sx1][nearer] = z


class IdentityMemoryBank:
    """Slot bank for one sequence. Callers decide which slot a new patch joins."""

    def __init__(
        self,
        height: int = HELIOS_HEIGHT,
        width: int = HELIOS_WIDTH,
        cell: int = CELL,
        trans_thresh: float = DEFAULT_TRANS_THRESH,
        rot_deg: float = DEFAULT_ROT_DEG,
        obs_cap: int = DEFAULT_OBS_CAP,
    ):
        self.height = int(height)
        self.width = int(width)
        self.cell = int(cell)
        self.rows, self.cols = grid_shape(self.height, self.width, self.cell)
        self.trans_thresh = float(trans_thresh)
        self.rot_deg = float(rot_deg)
        self.obs_cap = int(obs_cap)
        if self.obs_cap <= 0:
            raise ValueError("obs_cap must be positive")
        self.slots: list[Slot] = []

    def open_slot(self, birth: int) -> int:
        self.slots.append(Slot(birth))
        return len(self.slots) - 1

    def write(
        self,
        slot_id: int,
        frame: int,
        u: float,
        v: float,
        xyz: np.ndarray,
        rgb: np.ndarray,
        c2w: np.ndarray,
    ) -> bool:
        """Store one observation. Returns False when the pose gate skips it."""

        slot = self.slots[int(slot_id)]
        center, forward = camera_center_and_forward(c2w)
        for obs in slot.obs:
            if pose_close(
                center, forward, obs["cam"], obs["fwd"], self.trans_thresh, self.rot_deg
            ):
                return False
        patch, valid = crop_patch(rgb, u, v, self.cell)
        record = {
            "frame": int(frame),
            "uv": np.array([u, v], np.float32),
            "xyz": np.asarray(xyz, np.float32).copy(),
            "cam": center,
            "fwd": forward,
            "patch": patch,
            "valid": valid,
        }
        slot.add_xyz(xyz)
        slot.last_uv = record["uv"].copy()
        if len(slot.obs) < self.obs_cap:
            slot.obs.append(record)
            return True
        cameras = np.stack([obs["cam"] for obs in slot.obs], 0)
        distance = np.linalg.norm(cameras[:, None, :] - cameras[None, :, :], axis=-1)
        np.fill_diagonal(distance, np.inf)
        drop = int(np.argmin(distance.min(axis=1)))
        slot.obs[drop] = record
        return True

    def read(self, c2w: np.ndarray, intr: np.ndarray) -> tuple[np.ndarray, int]:
        """Render the query camera. Returns ``(rgb_u8, slots_drawn)``."""

        canvas = np.zeros((self.height, self.width, 3), np.uint8)
        zbuf = np.full((self.height, self.width), np.inf, np.float32)
        query_center, _ = camera_center_and_forward(c2w)
        drawn = 0
        for slot in self.slots:
            chosen = None
            chosen_proj = None
            best_dist = np.inf
            for obs in slot.obs:
                proj = project_xyz(obs["xyz"], c2w, intr)
                if proj is None:
                    continue
                u, v, z = proj
                if not (0.0 <= u < self.width and 0.0 <= v < self.height):
                    continue
                dist = float(np.linalg.norm(obs["cam"] - query_center))
                if dist < best_dist:
                    best_dist = dist
                    chosen = obs
                    chosen_proj = (u, v, z)
            if chosen is None:
                continue
            u, v, z = chosen_proj
            _paste(canvas, zbuf, chosen["patch"], chosen["valid"], u, v, z, self.cell)
            drawn += 1
        return canvas, drawn

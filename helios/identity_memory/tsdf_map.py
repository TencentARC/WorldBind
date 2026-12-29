"""Location-fused TSDF memory, the OctWorld-style baseline for ``SurfelMap``.

Every write integrates the frame's RGB-D into hashed voxel-block TSDF grids
(Open3D ``VoxelBlockGrid``, CUDA) with a weighted running average of signed
distance and colour; repeated observations of a surface merge only if they land
within the truncation band of the same voxels. Reads ray-cast the zero crossing.

``adaptive`` follows OctMap's allocation rule: levels have voxel sizes
``base * 2**k`` and each pixel is integrated only into the level whose voxel is
the finest one not smaller than ``footprint * z / f``; reads take the nearest hit
over levels. Otherwise a single grid uses ``fixed_footprint`` times the first
frame's median pixel footprint. Truncation is ``trunc_voxels`` voxels per level
(OctWorld uses 5).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np


@dataclass
class TSDFConfig:
    adaptive: bool = True
    footprint: float = 1.0
    max_levels: int = 6
    fixed_footprint: float = 4.0
    trunc_voxels: float = 5.0
    block_resolution: int = 8
    block_count: int = 200_000
    depth_max_quantile: float = 0.99
    depth_max_factor: float = 2.0
    weight_threshold: float = 1.0


class TSDFMap:
    def __init__(self, height: int, width: int, config: TSDFConfig | None = None, device: str = "CUDA:0"):
        import open3d as o3d
        import open3d.core as o3c

        o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
        self.height, self.width = height, width
        self.cfg = config or TSDFConfig()
        self.device = o3c.Device(device)
        self.grids = []
        self.voxels: list[float] = []
        self.depth_max = 0.0
        self.writes = 0
        self.keyframes: list[int] = []
        self.stored_views = 0

    def _init_grids(self, depth: np.ndarray, fx: float) -> None:
        import open3d as o3d
        import open3d.core as o3c

        valid = depth[depth > 1e-4]
        cfg = self.cfg
        if cfg.adaptive:
            base = cfg.footprint * float(np.quantile(valid, 0.02)) / fx
            voxels = [base * 2**k for k in range(cfg.max_levels)]
        else:
            voxels = [cfg.fixed_footprint * float(np.median(valid)) / fx]
        for voxel in voxels:
            self.voxels.append(voxel)
            self.grids.append(o3d.t.geometry.VoxelBlockGrid(
                attr_names=("tsdf", "weight", "color"),
                attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
                attr_channels=((1), (1), (3)),
                voxel_size=voxel,
                block_resolution=cfg.block_resolution,
                block_count=cfg.block_count,
                device=self.device,
            ))

    @staticmethod
    def _camera(c2w, intr):
        import open3d.core as o3c

        fx, fy, cx, cy = (float(v) for v in np.asarray(intr, np.float64).reshape(-1)[:4])
        k = o3c.Tensor(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64))
        w2c = o3c.Tensor(np.linalg.inv(np.asarray(c2w, np.float64)))
        return k, w2c, fx, fy

    def _level_of(self, depth: np.ndarray, fx: float, fy: float) -> np.ndarray:
        """OctMap rule: the coarsest level whose voxel does not exceed the pixel footprint."""

        if len(self.grids) == 1:
            return np.zeros(depth.shape, np.int64)
        footprint = self.cfg.footprint * depth / math.sqrt(fx * fy)
        level = np.floor(np.log2(np.maximum(footprint, 1e-12) / self.voxels[0])).astype(np.int64)
        return np.clip(level, 0, len(self.grids) - 1)

    def write(self, rgb, depth, c2w, intr, key=None) -> dict:
        import open3d as o3d
        import open3d.core as o3c

        start = time.perf_counter()
        depth = np.ascontiguousarray(np.asarray(depth, np.float32))
        k, w2c, fx, fy = self._camera(c2w, intr)
        if not self.grids:
            self._init_grids(depth, fx)
        valid = depth > 1e-4
        if valid.any():
            depth_max = float(np.quantile(depth[valid], self.cfg.depth_max_quantile)) * self.cfg.depth_max_factor
            self.depth_max = max(self.depth_max, depth_max)
        color_img = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(rgb, np.float32))).to(self.device)
        level = self._level_of(depth, fx, fy)
        for index, grid in enumerate(self.grids):
            masked = np.where(valid & (level == index) & (depth < self.depth_max), depth, 0.0).astype(np.float32)
            if not masked.any():
                continue
            depth_img = o3d.t.geometry.Image(o3c.Tensor(masked)).to(self.device)
            try:
                blocks = grid.compute_unique_block_coordinates(depth_img, k, w2c, 1.0, self.depth_max,
                                                               self.cfg.trunc_voxels)
            except RuntimeError as error:
                # Open3D samples pixels sparsely and aborts when a sparse level touches no block.
                if "No block is touched" not in str(error):
                    raise
                continue
            grid.integrate(blocks, depth_img, color_img, k, k, w2c, 1.0, self.depth_max, self.cfg.trunc_voxels)
        self.writes += 1
        return {"write_ms": 1000.0 * (time.perf_counter() - start), "spawned": 0, "tracked": 0}

    @property
    def size(self) -> int:
        """Allocated voxels over all levels."""

        per_block = self.cfg.block_resolution**3
        return int(sum(grid.hashmap().size() for grid in self.grids)) * per_block

    def read(self, c2w, intr) -> dict:
        start = time.perf_counter()
        rgb = np.zeros((self.height, self.width, 3), np.float32)
        depth = np.full((self.height, self.width), np.inf, np.float32)
        if self.grids:
            k, w2c, _fx, _fy = self._camera(c2w, intr)
            for grid in self.grids:
                hashmap = grid.hashmap()
                blocks = hashmap.key_tensor()[hashmap.active_buf_indices().to(hashmap.key_tensor().device)]
                if blocks.shape[0] == 0:
                    continue
                result = grid.ray_cast(blocks, k, w2c, self.width, self.height, ["depth", "color"], 1.0, 1e-3,
                                       self.depth_max, self.cfg.weight_threshold, self.cfg.trunc_voxels, 8)
                level_depth = result["depth"].cpu().numpy().reshape(self.height, self.width)
                level_rgb = result["color"].cpu().numpy().reshape(self.height, self.width, 3)
                hit = (level_depth > 0) & (level_depth < depth)
                rgb[hit] = level_rgb[hit]
                depth[hit] = level_depth[hit]
        mask = np.isfinite(depth)
        depth[~mask] = 0.0
        return {
            "rgb": np.clip(np.round(rgb), 0, 255).astype(np.uint8),
            "mask": mask,
            "depth": depth,
            "read_ms": 1000.0 * (time.perf_counter() - start),
        }

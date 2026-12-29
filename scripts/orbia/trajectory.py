"""Pure trajectory helpers for adapting ORBIA cases to 33-frame Helios chunks."""

from __future__ import annotations

import math

import numpy as np


FRAMES_PER_CHUNK = 33
CHUNK_STRIDE = FRAMES_PER_CHUNK - 1
LATENT_ANCHOR_OFFSETS = np.arange(0, FRAMES_PER_CHUNK, 4, dtype=np.int64)


def homogeneous_poses(poses: np.ndarray) -> np.ndarray:
    """Validate and return finite homogeneous camera-to-world poses."""

    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] not in ((3, 4), (4, 4)):
        raise ValueError(f"poses must be [T,3,4] or [T,4,4], got {poses.shape}")
    if not np.isfinite(poses).all():
        raise ValueError("poses contain non-finite values")
    if poses.shape[1:] == (4, 4):
        return poses.copy()
    output = np.zeros((len(poses), 4, 4), dtype=np.float64)
    output[:, :3] = poses
    output[:, 3, 3] = 1.0
    return output


def chunk_count(frame_count: int) -> int:
    """Number of overlapping Helios chunks needed to cover ``frame_count`` poses."""

    if frame_count < 1:
        raise ValueError(f"frame_count must be positive, got {frame_count}")
    return max(1, math.ceil((frame_count - 1) / CHUNK_STRIDE))


def chunk_trajectory(poses_c2w: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Build duplicated-boundary global and chunk-relative 33-frame pose streams.

    Helios decodes 33 frames per chunk and drops the repeated first frame of
    chunks 1..N when stitching.  ORBIA's long horizon maps exactly to 30 such
    chunks.  Its short horizon needs a padded twelfth chunk and is trimmed back
    to the requested 357 frames after generation.
    """

    poses = homogeneous_poses(poses_c2w)
    chunks = chunk_count(len(poses))
    blocks = []
    for index in range(chunks):
        start = index * CHUNK_STRIDE
        block = poses[start : start + FRAMES_PER_CHUNK]
        if not len(block):
            block = poses[-1:]
        if len(block) < FRAMES_PER_CHUNK:
            block = np.concatenate(
                [block, np.repeat(block[-1:], FRAMES_PER_CHUNK - len(block), axis=0)], axis=0
            )
        blocks.append(block)
    global_blocks = np.stack(blocks).astype(np.float32)
    local_blocks = np.stack([np.linalg.inv(block[0]) @ block for block in blocks]).astype(np.float32)
    return global_blocks, local_blocks, len(poses)


def chunk_trajectory_nonoverlap(poses_c2w: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Build training-aligned, non-overlapping 33-frame pose blocks.

    Adjacent blocks cover ``[0, 32]``, ``[33, 65]``, ... .  Only the final
    block is padded by repeating the terminal pose; generation trims that
    padding back to the requested ORBIA frame count.
    """

    poses = homogeneous_poses(poses_c2w)
    requested = len(poses)
    chunks = max(1, math.ceil(requested / FRAMES_PER_CHUNK))
    blocks = []
    for index in range(chunks):
        start = index * FRAMES_PER_CHUNK
        block = poses[start : start + FRAMES_PER_CHUNK]
        if len(block) < FRAMES_PER_CHUNK:
            block = np.concatenate(
                [block, np.repeat(block[-1:], FRAMES_PER_CHUNK - len(block), axis=0)], axis=0
            )
        blocks.append(block)
    global_blocks = np.stack(blocks).astype(np.float32)
    local_blocks = np.stack([np.linalg.inv(block[0]) @ block for block in blocks]).astype(np.float32)
    return global_blocks, local_blocks, requested


def worldcrafter_trajectory(poses_c2w: np.ndarray) -> tuple[np.ndarray, int]:
    """Pad an ORBIA trajectory to complete non-overlapping 33-frame chunks.

    Official WorldCrafter emits all 33 decoded frames from every chunk, unlike
    the local Helios runner which removes one repeated boundary frame.  The
    benchmark runner trims the terminal padding after generation.
    """

    poses = homogeneous_poses(poses_c2w)
    requested = len(poses)
    padded = int(math.ceil(requested / FRAMES_PER_CHUNK) * FRAMES_PER_CHUNK)
    if padded > requested:
        poses = np.concatenate(
            [poses, np.repeat(poses[-1:], padded - requested, axis=0)], axis=0
        )
    return poses.astype(np.float32), requested


def camera_fov_degrees(K: np.ndarray, width: int, height: int) -> tuple[float, float]:
    """Return horizontal and vertical pinhole FOV for the resized image."""

    K = np.asarray(K, dtype=np.float64)
    if K.shape != (3, 3) or width <= 0 or height <= 0 or not np.isfinite(K).all():
        raise ValueError("invalid camera intrinsics")
    fx, fy = float(K[0, 0]), float(K[1, 1])
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError("focal lengths must be positive")
    return (
        math.degrees(2.0 * math.atan(width / (2.0 * fx))),
        math.degrees(2.0 * math.atan(height / (2.0 * fy))),
    )


def stitched_frame_indices(frame_count: int) -> np.ndarray:
    """Target-pose index represented by every frame after boundary stitching."""

    chunks = chunk_count(frame_count)
    indices = []
    for index in range(chunks):
        block = np.arange(index * CHUNK_STRIDE, index * CHUNK_STRIDE + FRAMES_PER_CHUNK)
        block = np.minimum(block, frame_count - 1)
        indices.extend(block if index == 0 else block[1:])
    return np.asarray(indices, dtype=np.int64)


def anchor_poses(global_blocks: np.ndarray) -> np.ndarray:
    """Select the nine VAE-latent anchor poses from each 33-frame block."""

    blocks = np.asarray(global_blocks)
    if blocks.ndim != 4 or blocks.shape[1:] != (FRAMES_PER_CHUNK, 4, 4):
        raise ValueError(f"global_blocks must be [C,33,4,4], got {blocks.shape}")
    return blocks[:, LATENT_ANCHOR_OFFSETS].astype(np.float32, copy=True)


def normalized_intrinsics(K: np.ndarray, width: int, height: int) -> np.ndarray:
    """Return Helios' ``[fx/W, fy/H, cx/W, cy/H]`` intrinsics vector."""

    K = np.asarray(K, dtype=np.float64)
    if K.shape != (3, 3) or width <= 0 or height <= 0 or not np.isfinite(K).all():
        raise ValueError("invalid camera intrinsics")
    if K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("focal lengths must be positive")
    return np.asarray(
        [K[0, 0] / width, K[1, 1] / height, K[0, 2] / width, K[1, 2] / height],
        dtype=np.float32,
    )


def live_provider_intrinsics(
    K: np.ndarray,
    width: int,
    height: int,
    da3_width: int,
    da3_height: int,
) -> np.ndarray:
    """Encode intrinsics for ``LiveSurfelMemoryProvider._view_intr``.

    The legacy provider contract stores DA3-resolution pixel intrinsics while
    normalizing by the generated frame size.  The provider then scales them
    back to generated-frame pixels after DA3 depth is resized.
    """

    K = np.asarray(K, dtype=np.float64).copy()
    K[0] *= da3_width / width
    K[1] *= da3_height / height
    return normalized_intrinsics(K, width, height)


def memory4_timeline(
    decoded_by_chunk: dict[int, list[np.ndarray]],
    chunks: int,
    requested_frames: int,
    height: int,
    width: int,
    *,
    repeated_chunk_boundary: bool = True,
) -> list[np.ndarray]:
    """Expand four memory reads per chunk into a video-aligned 16-fps timeline.

    Chunk zero is black because no earlier generated chunk exists to read. For
    later chunks, memory slots 2/4/6/8 are each held for eight frames, matching
    their raw-frame offsets 8/16/24/32. Repeated chunk boundaries are omitted.
    """

    if chunks < 1 or requested_frames < 1 or height < 1 or width < 1:
        raise ValueError("invalid memory4 timeline dimensions")
    missing = set(range(1, chunks)) - set(decoded_by_chunk)
    if missing:
        raise ValueError(f"missing memory4 chunks {sorted(missing)}")
    black = np.zeros((height, width, 3), dtype=np.uint8)
    timeline: list[np.ndarray] = [black] * FRAMES_PER_CHUNK
    holds = (8, 8, 8, 8) if repeated_chunk_boundary else (9, 8, 8, 8)
    for chunk in range(1, chunks):
        frames = decoded_by_chunk[chunk]
        if len(frames) != 4:
            raise ValueError(f"chunk {chunk} has {len(frames)} memory4 frames, expected 4")
        for frame, hold in zip(frames, holds, strict=True):
            image = np.ascontiguousarray(np.asarray(frame, dtype=np.uint8))
            if image.shape != (height, width, 3):
                raise ValueError(f"chunk {chunk} memory4 frame has shape {image.shape}")
            timeline.extend([image] * hold)
    if len(timeline) < requested_frames:
        raise ValueError(f"memory4 timeline has {len(timeline)} frames, needs {requested_frames}")
    return timeline[:requested_frames]

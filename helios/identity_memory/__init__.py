"""Identity-slot memory: pose-gated writes and nearest-camera reads.

Correspondence that decides which patch belongs to which slot, and the
encoding of a read canvas into Helios memory4, sit outside this package.
"""

from .bank import (
    CELL,
    DEFAULT_OBS_CAP,
    DEFAULT_ROT_DEG,
    DEFAULT_TRANS_THRESH,
    HELIOS_HEIGHT,
    HELIOS_WIDTH,
    IdentityMemoryBank,
    Slot,
    camera_center_and_forward,
    cell_center,
    cell_index,
    grid_shape,
    project_xyz,
)

__all__ = [
    "CELL",
    "DEFAULT_OBS_CAP",
    "DEFAULT_ROT_DEG",
    "DEFAULT_TRANS_THRESH",
    "HELIOS_HEIGHT",
    "HELIOS_WIDTH",
    "IdentityMemoryBank",
    "Slot",
    "camera_center_and_forward",
    "cell_center",
    "cell_index",
    "grid_shape",
    "project_xyz",
]

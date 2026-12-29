"""Self-contained latent RepEncoder runtime."""

from .camera import (
    CAMERA_SCALE_MULTIPLIER,
    DEFAULT_NEAR_ZERO_BASELINE_M,
    LagerNVSCameraConditioning,
    normalize_source_target_cameras,
    prepare_lagernvs_camera_conditioning,
)
from .config import RepEncoderConfig
from .trajectory_memory_provider import (
    RepEncoderInferenceBatchSelection,
    RepEncoderInferenceMemoryProvider,
    RepEncoderInferenceProviderConfig,
    RepEncoderInferenceRenderCapture,
    RepEncoderInferenceRenderRecord,
)
from .trajectory_fov import TrajectoryFovSelection, select_trajectory_fov_history
from .model import RepEncoder
from .lora import LoRAConv2d, LoRALinear
from .visualization import (
    save_repencoder_inference_visualizations,
)

__all__ = [
    "CAMERA_SCALE_MULTIPLIER",
    "DEFAULT_NEAR_ZERO_BASELINE_M",
    "LagerNVSCameraConditioning",
    "RepEncoderInferenceBatchSelection",
    "RepEncoderInferenceMemoryProvider",
    "RepEncoderInferenceProviderConfig",
    "RepEncoderInferenceRenderCapture",
    "RepEncoderInferenceRenderRecord",
    "RepEncoder",
    "LoRAConv2d",
    "LoRALinear",
    "RepEncoderConfig",
    "TrajectoryFovSelection",
    "normalize_source_target_cameras",
    "prepare_lagernvs_camera_conditioning",
    "save_repencoder_inference_visualizations",
    "select_trajectory_fov_history",
]

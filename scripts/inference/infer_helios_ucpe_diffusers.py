#!/usr/bin/env python3
"""Diffusers UCPE I2V/T2V inference with strict RepEncoder memory4 rendering."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


os.environ["HF_ENABLE_PARALLEL_LOADING"] = "yes"
os.environ["HF_PARALLEL_LOADING_WORKERS"] = "8"

import numpy as np
import torch
from diffusers.models import AutoencoderKLWan
from diffusers.utils import export_to_video, load_image

from helios.diffusers_version.pipeline_helios_diffusers import HeliosPipeline
from helios.diffusers_version.scheduling_helios_diffusers import HeliosScheduler
from helios.diffusers_version.transformer_helios_diffusers import HeliosTransformer3DModel
from helios.repencoder import (
    RepEncoder,
    RepEncoderInferenceMemoryProvider,
    RepEncoderInferenceProviderConfig,
    save_repencoder_inference_visualizations,
)
from helios.modules.helios_kernels import (
    replace_all_norms_with_flash_norms,
    replace_rmsnorm_with_fp32,
    replace_rope_with_flash_rope,
)
from helios.ucpe.bridge import (
    enable_ucpe_inference_sdpa_attention,
    load_ucpe_camera_adapter_weights,
    patch_helios_transformer_ucpe,
)


AMAZON_AVIATOR_PROMPT = (
    "A third-person trailing gameplay-like view follows a majestic blue Amazonian parrot as it flies high "
    "through the vibrant Amazon rainforest on a beautiful clear sunny day. Sunlight dapples through the "
    "canopy, rays of light fall across the river below, and ahead a large ancient stone temple ruin emerges "
    "from a clearing, overgrown with vines, foliage, and dense lush jungle."
)
UNIVIEW_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
    "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, "
    "poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still "
    "picture, messy background, three legs, many people in the background, walking backwards"
)


REPENCODER_STEP5000_SHA256 = (
    "f4bfdad9ac4ec451a5d08ec19d94befc928032574367564143dce1cfe6f91504"
)



def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Helios diffusers I2V/T2V inference with UCPE and strict RepEncoder memory4"
    )
    parser.add_argument("--generation-mode", choices=["i2v", "t2v"], default="i2v")
    parser.add_argument("--base-model-path", required=True)
    parser.add_argument("--transformer-path", required=True)
    parser.add_argument(
        "--ckpt-path",
        default=None,
        help="UCPE checkpoint used when --joint-checkpoint-path is not supplied",
    )
    parser.add_argument(
        "--joint-checkpoint-path",
        type=Path,
        default=None,
        help=(
            "Optional Helios checkpoint directory containing the DiT LoRA and "
            "transformer_partial.pth. RepEncoder is always the fixed step-5000 model."
        ),
    )
    parser.add_argument("--image-path", type=Path, default=None)
    parser.add_argument(
        "--pose-path",
        type=Path,
        required=True,
        help="UCPE-local c2w trajectory as [B,T,3,4] or [B,T,4,4]",
    )
    parser.add_argument(
        "--retrieval-pose-path",
        type=Path,
        required=True,
        help="Independent global metric c2w trajectory for A-to-B FOV retrieval and RepEncoder",
    )
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument(
        "--chunk-output-dir",
        type=Path,
        default=None,
        help="Optional directory receiving one independently playable MP4 per completed chunk",
    )
    parser.add_argument(
        "--chunk-output-s3-prefix",
        default=None,
        help="Optional S3 prefix; each completed chunk MP4 and status JSON is uploaded immediately",
    )
    parser.add_argument(
        "--memory-visualization-dir",
        type=Path,
        default=None,
        help=(
            "Directory for source9/memory4/current9 traces; defaults beside the "
            "output video"
        ),
    )
    parser.add_argument("--prompt", default=AMAZON_AVIATOR_PROMPT)
    parser.add_argument("--negative-prompt", default=UNIVIEW_NEGATIVE_PROMPT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--weight-dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--num-frames", type=int, default=99)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--camera-condition", default="relray_absmap")
    parser.add_argument("--adaptation-method", choices=["before", "parallel", "after"], default="parallel")
    parser.add_argument("--attn-compress", type=int, default=8)
    parser.add_argument("--camera-x-fov", type=float, default=100.0)
    parser.add_argument("--camera-xi", type=float, default=0.0)
    parser.add_argument("--camera-translation-scale", type=float, default=1.0)
    parser.add_argument("--camera-restart-each-chunk", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--memory-fov-h-deg", type=float, default=100.0)
    parser.add_argument(
        "--memory-fov-v-deg", type=float, default=71.13349068444832
    )
    parser.add_argument("--memory-fov-samples-per-axis", type=int, default=10)
    # Compatibility-only flags for archived commands. They no longer affect
    # RepEncoder history retrieval.
    parser.add_argument(
        "--memory-sparse-sfm-patch-size", type=int, default=None, help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--memory-sparse-sfm-reference-offset",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--image-noise-sigma-min", type=float, default=0.111)
    parser.add_argument("--image-noise-sigma-max", type=float, default=0.135)
    parser.add_argument("--num-latent-frames-per-chunk", type=int, default=9)
    parser.add_argument("--memory-size", type=int, default=4)
    parser.add_argument(
        "--repencoder-checkpoint-path",
        type=Path,
        required=True,
        help="Directory containing model.safetensors, config.json and manifest.json",
    )
    parser.add_argument(
        "--repencoder-checkpoint-sha256",
        default=REPENCODER_STEP5000_SHA256,
    )
    parser.add_argument(
        "--repencoder-compute-dtype",
        choices=["bf16"],
        default="bf16",
        help=(
            "The exact RepEncoder forward contract. The self-contained checkpoint keeps "
            "the trained BF16 dense ownership and independent FP32 LoRA factors; "
            "inference defaults to the established BF16 RepEncoder runtime."
        ),
    )
    parser.add_argument(
        "--attention-backend",
        choices=["native", "auto", "flash_hub", "_flash_3_hub"],
        default="native",
    )
    parser.add_argument("--enable-compile", action="store_true")
    return parser.parse_args()


def resolve_dtype(name):
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def configure_attention_backend(transformer, backend):
    if backend != "auto":
        transformer.set_attention_backend(backend)
        return backend
    cuda_major = torch.cuda.get_device_capability()[0]
    candidates = ["native", "_flash_3_hub", "flash_hub"] if cuda_major >= 9 else ["native", "flash_hub"]
    for candidate in candidates:
        try:
            transformer.set_attention_backend(candidate)
            return candidate
        except Exception:
            continue
    raise RuntimeError("No supported attention backend was accepted by the Helios transformer")


def validate_entry_contract(args, pose_np, retrieval_pose_np):
    """Reject requests that cannot satisfy the fixed RepEncoder memory contract."""

    if args.height != 384 or args.width != 640:
        raise ValueError("RepEncoder memory inference is fixed to height=384 and width=640")
    if args.memory_size != 4:
        raise ValueError("RepEncoder replaces exactly four Helios memory slots")
    if args.num_latent_frames_per_chunk != 9:
        raise ValueError("RepEncoder target slots [2,4,6,8] require nine latent frames per chunk")
    if args.camera_condition != "relray_absmap":
        raise ValueError("The joint UCPE checkpoint is fixed to camera_condition=relray_absmap")
    if args.adaptation_method != "parallel" or args.attn_compress != 8:
        raise ValueError(
            "The joint UCPE checkpoint is fixed to adaptation_method=parallel and attn_compress=8"
        )
    if args.camera_restart_each_chunk:
        raise ValueError(
            "camera_restart_each_chunk=True is incompatible with global metric RepEncoder history poses"
        )
    if float(args.camera_translation_scale) != 1.0:
        raise ValueError(
            "UCPE local-pose conditioning is fixed to the trained translation scale 1.0"
        )
    if args.num_frames <= 0:
        raise ValueError("num_frames must be positive")
    if args.num_frames % 33 != 0:
        raise ValueError(
            "RepEncoder slots [2,4,6,8] require complete 33-frame Helios chunks"
        )
    pose_arrays = (
        ("UCPE local pose", pose_np),
        ("global metric retrieval pose", retrieval_pose_np),
    )
    for label, pose_array in pose_arrays:
        if pose_array.ndim != 4 or pose_array.shape[-2:] not in ((3, 4), (4, 4)):
            raise ValueError(
                f"{label} must be [B,T,3,4] or [B,T,4,4], got {pose_array.shape}"
            )
        if pose_array.shape[0] != 1:
            raise ValueError(
                f"This single-image inference entry requires one {label} trajectory"
            )
        if pose_array.shape[1] != args.num_frames:
            raise ValueError(
                f"{label} frames={pose_array.shape[1]} do not match "
                f"num_frames={args.num_frames}"
            )
        if not np.issubdtype(pose_array.dtype, np.floating):
            raise TypeError(f"{label} must be floating point, got {pose_array.dtype}")
        if not np.isfinite(pose_array).all():
            raise FloatingPointError(f"{label} contains NaN or Inf")
        rotations = np.asarray(pose_array[..., :3, :3], dtype=np.float64)
        gram = np.swapaxes(rotations, -1, -2) @ rotations
        identity = np.eye(3, dtype=gram.dtype)
        if not np.allclose(gram, identity, atol=5e-3, rtol=0.0):
            raise ValueError(f"{label} c2w rotations are not orthonormal")
        determinants = np.linalg.det(rotations)
        if not np.allclose(determinants, 1.0, atol=5e-3, rtol=0.0):
            raise ValueError(f"{label} c2w rotations must have determinant +1")
        if pose_array.shape[-2:] == (4, 4):
            expected_bottom = np.asarray(
                (0.0, 0.0, 0.0, 1.0), dtype=pose_array.dtype
            )
            if not np.allclose(
                pose_array[..., 3, :], expected_bottom, atol=1e-5, rtol=0.0
            ):
                raise ValueError(f"{label} homogeneous c2w poses have invalid bottom rows")
    if pose_np.shape[:2] != retrieval_pose_np.shape[:2]:
        raise ValueError(
            "UCPE local pose and global metric retrieval pose must have aligned B/T axes: "
            f"local={pose_np.shape[:2]}, retrieval={retrieval_pose_np.shape[:2]}"
        )


def resolve_joint_checkpoint(checkpoint_path):
    """Resolve the exact two-part trainable checkpoint layout, without fallback."""

    if checkpoint_path is None:
        return None
    root = Path(checkpoint_path).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Joint checkpoint must be a local directory: {root}")
    resolved = {
        "root": root,
        "ucpe_partial": root / "transformer_partial.pth",
    }
    missing = [str(path) for name, path in resolved.items() if name != "root" and not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Joint checkpoint is incomplete; legacy component fallback is disabled: "
            + ", ".join(missing)
        )
    lora_candidates = [
        root / "pytorch_lora_weights.safetensors",
        root / "pytorch_lora_weights.bin",
    ]
    existing_lora = [path for path in lora_candidates if path.is_file()]
    if len(existing_lora) != 1:
        raise FileNotFoundError(
            "Joint checkpoint must contain exactly one Helios DiT LoRA payload; "
            f"found={[str(path) for path in existing_lora]}"
        )
    resolved["helios_lora"] = existing_lora[0]
    return resolved


def load_joint_helios_lora(pipe, checkpoint_root):
    """Load the saved Helios DiT LoRA and verify that it excludes RepEncoder."""

    lora_state = HeliosPipeline.lora_state_dict(str(checkpoint_root))
    if not isinstance(lora_state, dict):
        raise TypeError(f"Unexpected Helios LoRA state type: {type(lora_state)!r}")
    transformer_keys = [key for key in lora_state if key.startswith("transformer.")]
    if not transformer_keys:
        raise RuntimeError(f"Joint checkpoint has no Helios transformer LoRA: {checkpoint_root}")
    leaked_repencoder = [key for key in transformer_keys if "lagernvs_memory." in key]
    if leaked_repencoder:
        raise RuntimeError(
            "Joint Helios LoRA illegally contains RepEncoder parameters: "
            f"{leaked_repencoder[:8]}"
        )
    adapter_name = "helios_joint"
    pipe.load_lora_weights(str(checkpoint_root), adapter_name=adapter_name)
    pipe.set_adapters([adapter_name], adapter_weights=[1.0])
    return {
        "adapter_name": adapter_name,
        "tensor_keys": len(transformer_keys),
    }


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Helios + RepEncoder inference requires an available CUDA device")
    torch.cuda.set_device(device)
    weight_dtype = resolve_dtype(args.weight_dtype)

    enable_ucpe_inference_sdpa_attention()

    if args.generation_mode == "i2v":
        if args.image_path is None or not args.image_path.is_file():
            raise FileNotFoundError(args.image_path)
    elif args.image_path is not None:
        raise ValueError("T2V requires image=None; do not pass --image-path")
    if not args.pose_path.is_file():
        raise FileNotFoundError(args.pose_path)
    if not args.retrieval_pose_path.is_file():
        raise FileNotFoundError(args.retrieval_pose_path)
    if not args.repencoder_checkpoint_path.exists():
        raise FileNotFoundError(args.repencoder_checkpoint_path)
    pose_np = np.load(args.pose_path, allow_pickle=False)
    retrieval_pose_np = np.load(args.retrieval_pose_path, allow_pickle=False)
    if pose_np.ndim == 3:
        pose_np = pose_np[None]
    if retrieval_pose_np.ndim == 3:
        retrieval_pose_np = retrieval_pose_np[None]

    validate_entry_contract(args, pose_np, retrieval_pose_np)
    joint_checkpoint = resolve_joint_checkpoint(args.joint_checkpoint_path)
    if joint_checkpoint is None and args.ckpt_path is None:
        raise ValueError("Either --ckpt-path or --joint-checkpoint-path must provide UCPE weights")
    if joint_checkpoint is None and not Path(args.ckpt_path).expanduser().exists():
        raise FileNotFoundError(f"UCPE checkpoint does not exist: {args.ckpt_path}")
    repencoder = RepEncoder.from_pretrained(
        args.repencoder_checkpoint_path,
        expected_sha256=str(args.repencoder_checkpoint_sha256).lower(),
        device=device,
        compute_dtype=args.repencoder_compute_dtype,
        target_microbatch=1,
    )
    repencoder_memory_provider = RepEncoderInferenceMemoryProvider(
        repencoder,
        RepEncoderInferenceProviderConfig(
            seed=args.seed,
            trajectory_fov_horizontal_fov_degrees=args.memory_fov_h_deg,
            trajectory_fov_vertical_fov_degrees=args.memory_fov_v_deg,
            trajectory_fov_samples_per_axis=args.memory_fov_samples_per_axis,
        ),
        capture_tensors=True,
    )

    transformer = HeliosTransformer3DModel.from_pretrained(
        args.transformer_path,
        subfolder="transformer",
        torch_dtype=weight_dtype,
    )
    patch_helios_transformer_ucpe(
        transformer=transformer,
        method=args.camera_condition,
        height=args.height,
        width=args.width,
        attn_compress=args.attn_compress,
        adaptation_method=args.adaptation_method,
    )
    ucpe_checkpoint_path = (
        joint_checkpoint["root"] if joint_checkpoint is not None else args.ckpt_path
    )
    load_info = load_ucpe_camera_adapter_weights(transformer, ucpe_checkpoint_path)
    if load_info["loaded_tensor_keys"] != load_info["expected_tensor_keys"]:
        raise RuntimeError(f"UCPE adapter load incomplete: {load_info}")
    adapter_dtypes = {
        str(parameter.dtype)
        for block in transformer.blocks
        for parameter in block.cam_self_attn.parameters()
    }
    if adapter_dtypes != {"torch.float32"}:
        raise RuntimeError(f"UCPE adapter must match the fp32 trainable-parameter path: {sorted(adapter_dtypes)}")

    if not args.enable_compile:
        transformer = replace_rmsnorm_with_fp32(transformer)
        transformer = replace_all_norms_with_flash_norms(transformer)
        replace_rope_with_flash_rope()
    attention_backend = configure_attention_backend(transformer, args.attention_backend)

    vae = AutoencoderKLWan.from_pretrained(
        args.base_model_path,
        subfolder="vae",
        torch_dtype=torch.float32,
    )
    scheduler = HeliosScheduler.from_pretrained(args.base_model_path, subfolder="scheduler")
    pipe = HeliosPipeline.from_pretrained(
        args.base_model_path,
        transformer=transformer,
        vae=vae,
        scheduler=scheduler,
        torch_dtype=weight_dtype,
    )
    joint_lora_load = None
    if joint_checkpoint is not None:
        joint_lora_load = load_joint_helios_lora(pipe, joint_checkpoint["root"])
    pipe = pipe.to(device)
    if args.enable_compile:
        torch.backends.cudnn.benchmark = True
        pipe.text_encoder.compile(mode="max-autotune-no-cudagraphs", dynamic=False)
        pipe.vae.compile(mode="max-autotune-no-cudagraphs", dynamic=False)
        pipe.transformer.compile(mode="max-autotune-no-cudagraphs", dynamic=False)

    ucpe_local_pose = torch.from_numpy(pose_np).to(
        device=device, dtype=torch.float32
    )
    global_metric_retrieval_pose = torch.from_numpy(retrieval_pose_np).to(
        device=device, dtype=torch.float32
    )
    camera_control_panshot = {
        # These are intentionally independent coordinate trajectories. UCPE
        # consumes only its local ``pose``; trajectory-FOV/RepEncoder consumes
        # only global metric ``retrieval_pose`` and normalizes it in RepEncoder.
        "pose": ucpe_local_pose,
        "retrieval_pose": global_metric_retrieval_pose,
        "x_fov": torch.full((pose_np.shape[0],), args.camera_x_fov, device=device, dtype=torch.float32),
        "xi": torch.full((pose_np.shape[0],), args.camera_xi, device=device, dtype=torch.float32),
    }
    image = (
        load_image(str(args.image_path)).resize((args.width, args.height))
        if args.image_path is not None
        else None
    )

    chunk_output_dir = args.chunk_output_dir
    if args.chunk_output_s3_prefix is not None and chunk_output_dir is None:
        raise ValueError("--chunk-output-s3-prefix requires --chunk-output-dir")
    if chunk_output_dir is not None:
        chunk_output_dir.mkdir(parents=True, exist_ok=True)

    def emit_completed_chunk(chunk_index, current_video):
        if chunk_output_dir is None:
            return
        chunk_frames = pipe.video_processor.postprocess_video(
            current_video, output_type="np"
        )[0]
        chunk_path = chunk_output_dir / f"chunk_{chunk_index:03d}_33f.mp4"
        export_to_video(chunk_frames, str(chunk_path), fps=args.fps)
        status = {
            "chunk_index": int(chunk_index),
            "first_frame": int(chunk_index * 33),
            "last_frame_inclusive": int(chunk_index * 33 + len(chunk_frames) - 1),
            "num_frames": int(len(chunk_frames)),
            "fps": int(args.fps),
            "bytes": int(chunk_path.stat().st_size),
            "sha256": sha256(chunk_path),
        }
        if status["num_frames"] != 33:
            raise RuntimeError(
                f"Decoded chunk {chunk_index} has {status['num_frames']} frames, expected 33"
            )
        status_path = chunk_path.with_suffix(".json")
        status_path.write_text(
            json.dumps(status, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        )
        if args.chunk_output_s3_prefix is not None:
            prefix = args.chunk_output_s3_prefix.rstrip("/")
            for local_path in (chunk_path, status_path):
                subprocess.run(
                    ["s5cmd", "cp", str(local_path), f"{prefix}/{local_path.name}"],
                    check=True,
                )
        print("[completed-chunk] " + json.dumps(status, sort_keys=True), flush=True)

    with torch.inference_mode():
        output = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            generator=torch.Generator(device=device).manual_seed(args.seed),
            memory_size=args.memory_size,
            history_sizes=[2, 1],
            num_latent_frames_per_chunk=args.num_latent_frames_per_chunk,
            keep_first_frame=True,
            is_enable_stage2=False,
            pyramid_num_inference_steps_list=[2, 2, 2],
            is_skip_first_chunk=False,
            is_amplify_first_chunk=False,
            use_zero_init=False,
            zero_steps=1,
            image=image,
            image_noise_sigma_min=args.image_noise_sigma_min,
            image_noise_sigma_max=args.image_noise_sigma_max,
            video=None,
            video_noise_sigma_min=0.111,
            video_noise_sigma_max=0.135,
            camera_control_panshot=camera_control_panshot,
            camera_restart_each_chunk=args.camera_restart_each_chunk,
            camera_translation_scale=args.camera_translation_scale,
            lager_memory_provider=repencoder_memory_provider,
            callback_on_chunk_end=emit_completed_chunk,
        ).frames[0]

    render_records = list(repencoder_memory_provider.render_records)
    expected_render_records = args.num_frames // 33 - 1
    if len(render_records) != expected_render_records:
        raise RuntimeError(
            "Strict RepEncoder inference rendered an unexpected number of memory chunks: "
            f"expected={expected_render_records}, actual={len(render_records)}"
        )
    if any(not record.legacy_memory_fallback_disabled for record in render_records):
        raise RuntimeError("A RepEncoder inference record enabled legacy memory fallback")
    if any(
        record.source_retrieval_fallback_policy != "disabled"
        for record in render_records
    ):
        raise RuntimeError("Unexpected RepEncoder source retrieval fallback policy")
    if len(repencoder_memory_provider.render_captures) != len(render_records):
        raise RuntimeError(
            "Every RepEncoder render record must have one captured visualization trace"
        )

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(output, str(args.output_path), fps=args.fps)
    memory_visualization_dir = (
        args.memory_visualization_dir
        if args.memory_visualization_dir is not None
        else args.output_path.parent / f"{args.output_path.stem}_repencoder_memory"
    )
    visualization_paths = save_repencoder_inference_visualizations(
        pipe=pipe,
        output_video=output,
        provider=repencoder_memory_provider,
        output_dir=memory_visualization_dir,
    )
    adapter_load_summary = {
        key: load_info[key]
        for key in (
            "resolved_payload_path",
            "loaded_tensor_keys",
            "expected_tensor_keys",
            "missing_cam_keys",
            "unexpected_cam_keys",
        )
    }
    summary = {
        "adapter_load": adapter_load_summary,
        "adapter_dtype": next(iter(adapter_dtypes)),
        "adaptation_method": args.adaptation_method,
        "attn_compress": args.attn_compress,
        "attention_backend": attention_backend,
        "camera_condition": args.camera_condition,
        "camera_restart_each_chunk": args.camera_restart_each_chunk,
        "camera_translation_scale": args.camera_translation_scale,
        "camera_x_fov": args.camera_x_fov,
        "camera_xi": args.camera_xi,
        "memory_fov_h_degrees": args.memory_fov_h_deg,
        "memory_fov_v_degrees": args.memory_fov_v_deg,
        "memory_fov_samples_per_axis": args.memory_fov_samples_per_axis,
        "memory_retrieval_backend": "trajectory_fov_a_to_b",
        "fps": args.fps,
        "guidance_scale": args.guidance_scale,
        "height": args.height,
        "history_sizes": [2, 1],
        "image_noise_sigma_max": args.image_noise_sigma_max,
        "image_noise_sigma_min": args.image_noise_sigma_min,
        "generation_mode": args.generation_mode,
        "image_path": None if args.image_path is None else str(args.image_path),
        "image_sha256": None if args.image_path is None else sha256(args.image_path),
        "keep_first_frame": True,
        "memory_size": args.memory_size,
        "metric_pose_key_for_repencoder": "retrieval_pose",
        "num_frames": args.num_frames,
        "num_inference_steps": args.num_inference_steps,
        "num_latent_frames_per_chunk": args.num_latent_frames_per_chunk,
        "negative_prompt": args.negative_prompt,
        "output_path": str(args.output_path),
        "pose_path": str(args.pose_path),
        "pose_sha256": sha256(args.pose_path),
        "retrieval_pose_path": str(args.retrieval_pose_path),
        "retrieval_pose_sha256": sha256(args.retrieval_pose_path),
        "prompt": args.prompt,
        "seed": args.seed,
        "joint_checkpoint_path": (
            None if joint_checkpoint is None else str(joint_checkpoint["root"])
        ),
        "joint_helios_lora_load": joint_lora_load,
        "repencoder_model_sha256": repencoder.report["model_sha256"],
        "repencoder_manifest": repencoder.report["manifest"],
        "repencoder_compute_dtype": args.repencoder_compute_dtype,
        "repencoder_trainable": False,
        "repencoder_render_records": [record.to_jsonable() for record in render_records],
        "repencoder_legacy_memory_fallback": False,
        "repencoder_source_retrieval_fallback": "disabled",
        "repencoder_memory_visualization_dir": str(memory_visualization_dir),
        "repencoder_memory_visualization_paths": [
            str(path) for path in visualization_paths
        ],
        "use_zero_init": False,
        "width": args.width,
    }
    summary_path = args.output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print("[ucpe-diffusers-inference-summary] " + json.dumps(summary, ensure_ascii=True, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

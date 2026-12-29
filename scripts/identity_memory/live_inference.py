"""Live surfel memory and pipeline helpers for WorldBind inference."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from diffusers import UniPCMultistepScheduler
from diffusers.training_utils import cast_training_params
from diffusers.utils import convert_unet_state_dict_to_peft
from peft import LoraConfig, set_peft_model_state_dict
from PIL import Image
from transformers import AutoTokenizer, UMT5EncoderModel

from helios.identity_memory.preprocess_lib import decode_latents, downsample_masks, encode_canvases
from helios.identity_memory.sources import denormalize_intrinsics
from helios.identity_memory.stream_depth import (
    HEIGHT,
    WIDTH,
    StreamDepthConfig,
    StreamingDepth,
    anchor_frames,
    decode_chunk,
    resize_depth,
)
from helios.identity_memory.stream_memory import (
    DA3_HEIGHT,
    DA3_WIDTH,
    TARGET_SLOTS,
    normalization_scale,
    scaled_c2w,
)
from helios.identity_memory.surfel_map import SurfelConfig, SurfelMap
from helios.identity_memory.validation import (
    CAUSAL_IDENTITY_CFG,
    FRAMES_PER_CHUNK,
    LATENTS_PER_CHUNK,
    PROMPT_TOKENS,
    ValidationCase,
    pack_masked_memory,
    pack_memory_add,
)
from helios.modules.helios_kernels import (
    replace_all_norms_with_flash_norms,
    replace_rmsnorm_with_fp32,
    replace_rope_with_flash_rope,
)
from helios.modules.transformer_helios import HeliosTransformer3DModel
from helios.pipelines.pipeline_helios import HeliosPipeline
from helios.ucpe.bridge import load_trained_patch_embeddings, patch_helios_transformer_ucpe
from helios.utils.train_config import Args
from helios.utils.utils_base import NORM_LAYER_PREFIXES, load_model_checkpoint

VALIDATION_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, "
    "static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, "
    "extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, "
    "fused fingers, still picture, messy background, three legs, many people in the background, "
    "walking backwards"
)

ID_V3_CFG = {**CAUSAL_IDENTITY_CFG, "align_depth": True}


@dataclass
class MultiPassTrajectory:
    scene_id: str
    traj_mode: str
    out_chunks: int
    num_revisits: int
    total_chunks: int
    case: ValidationCase
    pass0_gt_video: np.ndarray   # [K * 33, H, W, 3] uint8 (Pass 0 ground-truth video)
    ref_gt_video: np.ndarray     # [total_chunks * 33, H, W, 3] uint8 (corresponding Pass 0 GT frame for every chunk)
    poses_video: np.ndarray      # [total_chunks, 9, 4, 4] float32 metric c2w
    k_norm: np.ndarray           # [total_chunks, 9, 4] float32
    gt_aligned: bool = True      # False when the outbound camera is not this scene's own GT path


def _chunk_rel_from_global(pose_video_9x44: torch.Tensor) -> torch.Tensor:
    """Compute chunk-relative c2w ``inv(pose[0]) @ pose[s]`` for a 9-anchor chunk."""
    inv0 = torch.linalg.inv(pose_video_9x44[0]).unsqueeze(0)
    return (inv0 @ pose_video_9x44).contiguous()


class LiveSurfelMemoryProvider:
    """Closed-loop Identity Surfel Memory provider driven by the model's generated latents + streaming DA3."""

    def __init__(
        self,
        *,
        surfel_cfg: dict,
        traj: MultiPassTrajectory,
        vae,
        da3,
        flow_fn,
        device: torch.device,
        write_slots: tuple[int, ...] = (0, 4, 8),
        memory_slots: int = 4,
        use_memory_mask: bool = False,
        memory_inject_mode: str = "concat",
        inpaint_holes: bool = False,
    ):
        self.surfel_cfg = dict(surfel_cfg)
        self.traj = traj
        self.vae = vae
        self.streamer = StreamingDepth(da3, StreamDepthConfig(context=23, align="scale"))
        self.flow_fn = flow_fn
        self.device = device
        self.write_slots = write_slots
        self.memory_slots = int(memory_slots)
        self.use_memory_mask = bool(use_memory_mask)
        self.memory_inject_mode = str(memory_inject_mode)
        self.inpaint_holes = bool(inpaint_holes)
        self.last_memory_add: torch.Tensor | None = None
        self.memory = SurfelMap(flow_fn, HEIGHT, WIDTH, SurfelConfig(**self.surfel_cfg), device=device)
        self.scale: float | None = None
        self.written_chunks: set[int] = set()
        self.memory4: dict[int, torch.Tensor] = {}
        self.decoded_mem4: dict[int, list[np.ndarray]] = {}
        self.read_masks: dict[int, list[np.ndarray]] = {}
        self.chunk_stats: dict[int, dict] = {}

    def _view_intr(self, c: int, s: int) -> np.ndarray:
        sx, sy = WIDTH / DA3_WIDTH, HEIGHT / DA3_HEIGHT
        fx, fy, cx, cy = (float(v) for v in denormalize_intrinsics(self.traj.k_norm[c, s], HEIGHT, WIDTH))
        return np.asarray([fx * sx, fy * sy, cx * sx, cy * sy], np.float64)

    def _ingest_generated_chunk(self, c: int, chunk_latents: torch.Tensor) -> None:
        if c in self.written_chunks:
            return
        frames_33 = decode_chunk(self.vae, chunk_latents, self.device)
        anchors_9 = anchor_frames(frames_33)
        c2ws_9 = [self.traj.poses_video[c, s] for s in range(LATENTS_PER_CHUNK)]
        intrs_9 = [self._view_intr(c, s) for s in range(LATENTS_PER_CHUNK)]

        raw_depths, _info = self.streamer.step(anchors_9, c2ws_9, intrs_9)
        if self.scale is None:
            self.scale, _ = normalization_scale(raw_depths)

        for s in self.write_slots:
            rgb = np.ascontiguousarray(anchors_9[int(s)])
            d = resize_depth(np.asarray(raw_depths[int(s)], np.float32))
            d = np.ascontiguousarray(d * np.float32(self.scale))
            pose = scaled_c2w(self.traj.poses_video[c, int(s)], self.scale)
            intr = self._view_intr(c, int(s))
            self.memory.write(rgb, d, pose, intr)

        self.written_chunks.add(c)
        self.chunk_stats[c] = {
            "surfels": int(self.memory.size),
            "keyframes": len(self.memory.keyframes),
            "frames": len(self.memory.frames),
        }

    def render_memory(
        self,
        *,
        generated_latents: torch.Tensor,
        recent_latents: torch.Tensor,
        camera_control_panshot: dict,
        chunk_index: int,
        num_latent_frames_per_chunk: int,
        vae_scale_factor_temporal: int,
        generator=None,
    ) -> torch.Tensor:
        del recent_latents, camera_control_panshot, num_latent_frames_per_chunk, vae_scale_factor_temporal, generator
        c = int(chunk_index)
        for prev_c in range(c):
            if prev_c not in self.written_chunks:
                lat_c = generated_latents[0, :, prev_c * LATENTS_PER_CHUNK : (prev_c + 1) * LATENTS_PER_CHUNK]
                self._ingest_generated_chunk(prev_c, lat_c)

        assert self.scale is not None
        need_nine = self.memory_slots == 9 or self.memory_inject_mode in ("add", "add_only")
        need_mask = self.use_memory_mask or self.memory_inject_mode in ("add", "add_only")
        read_slots = list(range(LATENTS_PER_CHUNK)) if need_nine else list(TARGET_SLOTS)
        canvases, masks = [], []
        for s in read_slots:
            pose = scaled_c2w(self.traj.poses_video[c, int(s)], self.scale)
            intr = self._view_intr(c, int(s))
            read = self.memory.read(pose, intr)
            canvases.append(np.asarray(read["rgb"], dtype=np.uint8))
            masks.append(np.asarray(read["mask"], dtype=bool))

        if not need_nine and not need_mask:
            mem4 = encode_canvases(
                self.vae,
                canvases,
                self.device,
                masks=masks if self.inpaint_holes else None,
                inpaint_holes=self.inpaint_holes,
            )
            self.memory4[c] = mem4
            self.read_masks[c] = masks
            self.decoded_mem4[c] = decode_latents(self.vae, mem4, self.device)
            self.last_memory_add = None
            return mem4.unsqueeze(0).to(device=generated_latents.device, dtype=generated_latents.dtype)

        encoded = encode_canvases(self.vae, canvases, self.device, masks=masks, inpaint_holes=True)
        soft_mask = downsample_masks(masks).float()
        if need_nine:
            memory9 = encoded
            mask9 = soft_mask
            slot_index = list(TARGET_SLOTS)
            memory4 = memory9[:, slot_index].contiguous()
            mask4 = mask9[:, slot_index].contiguous()
            slot_masks = [masks[int(slot)] for slot in TARGET_SLOTS]
        else:
            memory9 = None
            mask9 = None
            memory4 = encoded
            mask4 = soft_mask
            slot_masks = masks
        self.memory4[c] = memory4
        self.read_masks[c] = slot_masks
        self.decoded_mem4[c] = decode_latents(self.vae, memory4, self.device)
        if self.memory_inject_mode == "concat" and self.memory_slots == 9:
            memory = memory9
            mask = mask9
        else:
            memory = memory4
            mask = mask4
        if self.use_memory_mask:
            memory = pack_masked_memory(memory, mask)
        if self.memory_inject_mode in ("add", "add_only"):
            added = pack_memory_add(memory9, mask9)
            self.last_memory_add = added.unsqueeze(0).to(
                device=generated_latents.device, dtype=generated_latents.dtype
            )
        else:
            self.last_memory_add = None
        return memory.unsqueeze(0).to(device=generated_latents.device, dtype=generated_latents.dtype)

    def finalize_generated_chunk(self, *, chunk_index: int, current_chunk_latents: torch.Tensor, **_kwargs) -> None:
        c = int(chunk_index)
        if c not in self.written_chunks:
            self._ingest_generated_chunk(c, current_chunk_latents[0])


def _flow_drift_px(flow_fn, img_a: np.ndarray, img_b: np.ndarray, device: torch.device, mask: np.ndarray | None = None) -> float:
    ta = torch.from_numpy(np.ascontiguousarray(img_a)).permute(2, 0, 1).to(device)
    tb = torch.from_numpy(np.ascontiguousarray(img_b)).permute(2, 0, 1).to(device)
    flow, cov = flow_fn(ta, tb)
    mag = torch.linalg.vector_norm(flow.float(), dim=0)
    valid = cov > 0.5
    if mask is not None:
        valid &= torch.from_numpy(np.asarray(mask, dtype=bool)).to(device)
    if int(valid.sum()) < 64:
        valid = torch.ones_like(valid, dtype=torch.bool)
    return float(torch.median(mag[valid]).item())


def _build_pipeline(
    cfg: Args,
    checkpoint_dir: str,
    vae,
    device: torch.device,
    weight_dtype: torch.dtype,
    *,
    identity_dmd: bool = False,
):
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_config.pretrained_model_name_or_path,
        subfolder="tokenizer",
    )
    text_encoder = UMT5EncoderModel.from_pretrained(
        cfg.model_config.pretrained_model_name_or_path,
        subfolder="text_encoder",
        dtype=weight_dtype,
        device_map=device,
    )
    text_encoder.requires_grad_(False)
    text_encoder.eval()

    transformer_additional_kwargs = {
        "has_multi_term_memory_patch": cfg.training_config.has_multi_term_memory_patch,
        "zero_history_timestep": cfg.training_config.zero_history_timestep,
        "restrict_self_attn": cfg.training_config.restrict_self_attn,
        "guidance_cross_attn": cfg.training_config.guidance_cross_attn,
        "is_train_restrict_lora": cfg.training_config.is_train_restrict_lora,
        "restrict_lora": cfg.training_config.restrict_lora,
        "restrict_lora_rank": cfg.training_config.restrict_lora_rank,
        "is_amplify_history": cfg.training_config.is_amplify_history,
        "history_scale_mode": cfg.training_config.history_scale_mode,
        "memory_in_channels": 17 if cfg.model_config.use_memory_mask_channel else 16,
        "memory_inject_mode": cfg.model_config.memory_inject_mode,
    }
    transformer = HeliosTransformer3DModel.from_pretrained(
        cfg.model_config.transformer_model_name_or_path,
        subfolder=cfg.model_config.subfolder or "transformer",
        transformer_additional_kwargs=transformer_additional_kwargs,
    )
    transformer = replace_rmsnorm_with_fp32(transformer)
    transformer = replace_all_norms_with_flash_norms(transformer)
    replace_rope_with_flash_rope()
    transformer.requires_grad_(False)
    partial_path = os.path.join(checkpoint_dir, "transformer_partial.pth")
    if os.path.isfile(partial_path):
        patch_info = load_trained_patch_embeddings(transformer, checkpoint_dir)
        if patch_info["loaded_tensor_keys"]:
            print(f"Loaded trained patch embeddings before LoRA: {patch_info}")

    target_modules = {
        name for name, module in transformer.named_modules() if isinstance(module, torch.nn.Linear) and "norm" not in name
    }
    if identity_dmd or os.environ.get("HELIOS_DMD_INCLUDE_PATCH_LORA") == "1":
        for name, module in transformer.named_modules():
            if isinstance(module, torch.nn.Conv3d) and name.split(".")[-1] in {
                "patch_embedding",
                "patch_short",
                "patch_mid",
                "patch_memory",
            }:
                target_modules.add(name)
    lora_cfg = LoraConfig(
        r=cfg.model_config.lora_rank,
        lora_alpha=cfg.model_config.lora_alpha,
        lora_dropout=cfg.model_config.lora_dropout,
        init_lora_weights="gaussian",
        target_modules=list(target_modules),
        exclude_modules=list(cfg.model_config.lora_exclude_modules),
    )
    transformer.add_adapter(lora_cfg)

    patch_helios_transformer_ucpe(
        transformer,
        method=cfg.model_config.camera_condition,
        height=cfg.data_config.single_height,
        width=cfg.data_config.single_width,
        attn_compress=cfg.model_config.attn_compress,
        adaptation_method=cfg.model_config.adaptation_method,
        vae_scale_factor_spatial=8,
    )
    load_model_checkpoint(
        args=cfg,
        checkpoint_path=checkpoint_dir,
        transformer=transformer,
        pipeline_class=HeliosPipeline,
        norm_layer_prefixes=NORM_LAYER_PREFIXES,
        convert_unet_state_dict_to_peft_fn=convert_unet_state_dict_to_peft,
        set_peft_model_state_dict_fn=set_peft_model_state_dict,
        cast_training_params_fn=cast_training_params,
        strict_lora=identity_dmd,
    )
    transformer.eval()
    transformer.to(device=device, dtype=weight_dtype)

    scheduler_config = Path(__file__).resolve().parents[1] / "accelerate_configs" / "scheduler_config.json"
    noise_scheduler = UniPCMultistepScheduler.from_pretrained(str(scheduler_config))
    pipe = HeliosPipeline.from_pretrained(
        cfg.model_config.pretrained_model_name_or_path,
        vae=vae,
        transformer=transformer,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        scheduler=copy.deepcopy(noise_scheduler),
        torch_dtype=weight_dtype,
    ).to(device)
    return pipe


@torch.no_grad()
def _resolve_prompt_embeds(pipe, case: ValidationCase, device: torch.device, weight_dtype: torch.dtype) -> torch.Tensor:
    prompt_text = case.catalog.get("prompt_text") if case.catalog else None
    if prompt_text is not None and str(prompt_text).strip():
        embeds, _mask = pipe._get_t5_prompt_embeds(
            prompt=str(prompt_text).strip(),
            num_videos_per_prompt=1,
            max_sequence_length=PROMPT_TOKENS,
            device=device,
            dtype=weight_dtype,
        )
    elif case.prompt_embeds is not None:
        embeds = case.prompt_embeds.to(device=device, dtype=weight_dtype)
    else:
        raise ValueError(f"{case.video_id}: neither prompt_text nor prompt_embeds is available")
    audit = embeds.detach().float().cpu().contiguous()
    if not torch.isfinite(audit).all() or float(torch.linalg.vector_norm(audit).item()) <= 1e-6:
        raise ValueError(f"{case.video_id}: prompt embedding is empty or non-finite")
    return embeds


def _run_generation(
    pipe,
    cfg: Args,
    case: ValidationCase,
    first_frame: np.ndarray,
    provider,
    device: torch.device,
    weight_dtype: torch.dtype,
    stitch_repeated_chunk_boundary: bool = False,
) -> np.ndarray:
    vcfg = cfg.validation_config
    camera = {
        "pose": case.pose_local.to(device),
        "retrieval_pose": case.pose_global.to(device),
        "x_fov": torch.full((1,), case.x_fov, device=device, dtype=torch.float32),
        "xi": torch.zeros(1, device=device, dtype=torch.float32),
    }
    generator = torch.Generator(device=device).manual_seed(int(vcfg.validation_seed))
    video = pipe(
        prompt_embeds=_resolve_prompt_embeds(pipe, case, device, weight_dtype),
        negative_prompt=VALIDATION_NEGATIVE_PROMPT,
        guidance_scale=vcfg.validation_guidance_scale,
        num_frames=case.chunks * FRAMES_PER_CHUNK,
        height=HEIGHT,
        width=WIDTH,
        num_inference_steps=vcfg.num_inference_steps,
        history_sizes=cfg.training_config.history_sizes,
        memory_size=cfg.training_config.memory_size,
        latent_window_size=vcfg.validation_latent_window_size[0],
        use_dynamic_shifting=vcfg.use_dynamic_shifting,
        time_shift_type=vcfg.time_shift_type,
        is_keep_x0=True,
        use_kv_cache=vcfg.use_kv_cache,
        use_zero_init=False,
        zero_steps=1,
        is_enable_stage2=cfg.training_config.is_enable_stage2,
        stage2_num_stages=cfg.training_config.stage2_num_stages,
        stage2_num_inference_steps_list=vcfg.stage2_simulated_inference_steps,
        vae_decode_type=cfg.training_config.vae_decode_type,
        use_dmd=cfg.training_config.is_train_dmd,
        is_amplify_first_chunk=cfg.training_config.is_amplify_first_chunk,
        lager_memory_provider=provider,
        image=Image.fromarray(first_frame),
        image_noise_sigma_min=vcfg.validation_image_noise_sigma_min,
        image_noise_sigma_max=vcfg.validation_image_noise_sigma_max,
        camera_control_panshot=camera,
        camera_restart_each_chunk=False,
        camera_translation_scale=vcfg.validation_camera_translation_scale,
        generator=generator,
        output_type="np",
        stitch_repeated_chunk_boundary=stitch_repeated_chunk_boundary,
    ).frames[0]
    return (np.clip(np.asarray(video, dtype=np.float32), 0.0, 1.0) * 255.0).round().astype(np.uint8)

import os


os.environ["HF_ENABLE_PARALLEL_LOADING"] = "yes"
os.environ["HF_PARALLEL_LOADING_WORKERS"] = "8"

import argparse
import copy
import json
import logging
import math
import random
import re
import shutil
import time
import traceback
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed.checkpoint as dcp
import transformers
from accelerate import Accelerator, DistributedType
from accelerate.logging import get_logger
from accelerate.utils import (
    DistributedDataParallelKwargs,
    InitProcessGroupKwargs,
    ProjectConfiguration,
    broadcast,
    set_seed,
)
from helios.modules.helios_kernels import (
    replace_all_norms_with_flash_norms,
    replace_rmsnorm_with_fp32,
    replace_rope_with_flash_rope,
)
from helios.modules.transformer_helios import HeliosTransformer3DModel
from helios.pipelines.pipeline_helios import HeliosPipeline
from helios.scheduler.flow_match_ucpe import FlowMatchScheduler as UCPEFlowMatchScheduler
from helios.utils.create_ema_zero3_lora import create_ema_final, gather_zero3ema
from helios.utils.train_config import Args
from helios.utils.utils_base import (
    NORM_LAYER_PREFIXES,
    compare_configs,
    encode_prompt,
    get_optimizer,
    load_extra_components,
    load_model_checkpoint,
    save_extra_components,
    save_model_checkpoint,
)
from helios.utils.utils_helios_base import (
    _flow_loss,
    prepare_stage1_clean_input_from_latents,
    prepare_stage1_noise_input,
)
from helios.utils.utils_recycle_batch import get_timesteps
from helios.ucpe.bridge import (
    build_ucpe_attention_kwargs_for_chunk,
    load_ucpe_camera_adapter_weights,
    patch_helios_transformer_ucpe,
)
from helios.identity_memory.contract import (
    MEMORY_BACKEND_IDENTITY,
    MEMORY_BACKEND_REPENCODER,
    resolve_predicted_memory4,
)
from helios.ucpe.helios_random_chunk_inputs import (
    build_helios_random_chunk_training_inputs,
    sample_sequential_history_mode,
)
from packaging import version
from peft import LoraConfig, set_peft_model_state_dict
from peft.utils import get_peft_model_state_dict
from torch.utils.data import ConcatDataset
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm.auto import tqdm
from transformers import (
    AutoTokenizer,
    UMT5EncoderModel,
)

import diffusers
from diffusers import (
    AutoencoderKLWan,
    FlowMatchEulerDiscreteScheduler,
    UniPCMultistepScheduler,
)
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (
    _collate_lora_metadata,
    cast_training_params,
    free_memory,
)
from diffusers.utils import (
    check_min_version,
    convert_unet_state_dict_to_peft,
    export_to_video,
    load_image,
    is_wandb_available,
)
from diffusers.utils.import_utils import is_torch_npu_available, is_xformers_available
from diffusers.utils.torch_utils import is_compiled_module


if is_wandb_available():
    import wandb

# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.36.0.dev0")

logger = get_logger(__name__)


_HISTORY_MODE_TO_ID = {"t2v": 0, "v2v": 1, "none": 2}
_HISTORY_ID_TO_MODE = {value: key for key, value in _HISTORY_MODE_TO_ID.items()}


def sample_synchronized_history_mode(accelerator, training_config) -> str:
    """Choose one t2v/v2v/full mode for the whole distributed step."""

    mode_id = torch.zeros((), device=accelerator.device, dtype=torch.int64)
    if accelerator.is_main_process:
        forced_debug_mode = os.environ.get("HELIOS_3D_DEBUG_FORCE_HISTORY_MODE")
        if forced_debug_mode is not None:
            if (
                os.environ.get("HELIOS_3D_DEBUG_SINGLE_GPU_SMOKE", "0") != "1"
                or accelerator.num_processes != 1
            ):
                raise RuntimeError(
                    "HELIOS_3D_DEBUG_FORCE_HISTORY_MODE is restricted to the guarded "
                    "one-GPU smoke"
                )
            if forced_debug_mode not in _HISTORY_MODE_TO_ID:
                raise ValueError(
                    "HELIOS_3D_DEBUG_FORCE_HISTORY_MODE must be t2v, v2v or none"
                )
            mode = forced_debug_mode
        else:
            mode = sample_sequential_history_mode(
                t2v_ratio=training_config.random_drop_t2v_ratio,
                v2v_ratio=training_config.random_drop_v2v_ratio,
            )
        mode_id.fill_(_HISTORY_MODE_TO_ID[mode])
    mode_id = broadcast(mode_id, from_process=0)
    resolved_id = int(mode_id.item())
    if resolved_id not in _HISTORY_ID_TO_MODE:
        raise RuntimeError(f"Received invalid synchronized history mode id: {resolved_id}")
    return _HISTORY_ID_TO_MODE[resolved_id]

if is_torch_npu_available():
    torch.npu.config.allow_internal_format = False


def _set_epoch_on_dataset(dataset, epoch: int):
    if dataset is None:
        return
    if hasattr(dataset, "set_epoch"):
        dataset.set_epoch(epoch)
        return
    if isinstance(dataset, ConcatDataset):
        for sub_dataset in dataset.datasets:
            _set_epoch_on_dataset(sub_dataset, epoch)


VALIDATION_NEGATIVE_PROMPT = "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards"


def _repeat_first_batch(loader):
    """Yield the loader's first batch forever, so step time excludes data loading."""

    first = next(iter(loader))
    while True:
        yield copy.copy(first)


def dl3dv_validation_enabled(args) -> bool:
    config = args.validation_config
    if args.training_config.eval_only:
        return False
    return int(config.dl3dv_validation_num_videos) > 0 or bool(config.dl3dv_validation_videos)


def _latest_numbered_checkpoint(output_dir):
    root = Path(output_dir)
    if not root.is_dir():
        return None
    checkpoints = []
    for entry in root.iterdir():
        step_text = entry.name.removeprefix("checkpoint-")
        if entry.is_dir() and entry.name.startswith("checkpoint-") and step_text.isdigit():
            checkpoints.append((int(step_text), entry))
    if not checkpoints:
        return None
    checkpoints.sort()
    return checkpoints[-1][1]


def _resolve_resume_checkpoint(args):
    resume = args.training_config.resume_from_checkpoint
    if not resume:
        return None
    if resume != "latest":
        path = Path(resume)
        if not path.is_absolute():
            path = Path(args.output_dir) / resume
        return path if path.is_dir() else None
    return _latest_numbered_checkpoint(args.output_dir)


def _has_deepspeed_engine_checkpoint(path):
    if (path / "latest").is_file() or any(path.glob("*.pt")):
        return True
    return any(child.is_dir() and child.name.startswith("global_step") for child in path.iterdir())


def _load_portable_lora_and_partial(args, transformer, checkpoint):
    """Load a custom portable checkpoint into the still-unwrapped transformer."""

    lora_file = checkpoint / "pytorch_lora_weights.safetensors"
    partial_file = checkpoint / "transformer_partial.pth"
    if not lora_file.is_file() or not partial_file.is_file():
        raise FileNotFoundError(
            "Portable resume requires pytorch_lora_weights.safetensors and "
            f"transformer_partial.pth in {checkpoint}"
        )
    lora_state_dict = HeliosPipeline.lora_state_dict(str(checkpoint))
    transformer_state_dict = {
        key.replace("transformer.", "", 1): value
        for key, value in lora_state_dict.items()
        if key.startswith("transformer.")
    }
    transformer_state_dict = convert_unet_state_dict_to_peft(transformer_state_dict)
    if len(transformer_state_dict) < 800:
        raise RuntimeError(
            f"Portable LoRA resume at {checkpoint} has {len(transformer_state_dict)} tensors"
        )
    incompatible = set_peft_model_state_dict(transformer, transformer_state_dict, adapter_name="default")
    unexpected = list(getattr(incompatible, "unexpected_keys", None) or [])
    missing = list(getattr(incompatible, "missing_keys", None) or [])
    # The portable file only contains Stage-2 PEFT tensors (lora_A.weight).
    # Frozen base weights and RepEncoder's own parameters, which are literally
    # named lora_A/lora_B, are loaded elsewhere and are not resume failures.
    missing_lora = [
        key for key in missing if ".lora_A." in key or ".lora_B." in key or "lora_embedding" in key.lower()
    ]
    if unexpected or missing_lora:
        raise RuntimeError(
            "Portable LoRA resume did not match the attached adapter: "
            f"missing_lora={missing_lora[:8]}, unexpected={unexpected[:8]}"
        )
    load_extra_components(args, transformer, str(partial_file))
    if args.training_config.mixed_precision != "fp32":
        cast_training_params([transformer])


def _fast_forward_resume_lr(accelerator, lr_scheduler, global_step, warmup_steps, base_lr):
    """Replay scheduler steps that were not stored in a portable checkpoint."""

    targets = []
    inner = getattr(lr_scheduler, "scheduler", None)
    targets.append(inner if inner is not None else lr_scheduler)
    engine = getattr(getattr(accelerator, "deepspeed_engine_wrapped", None), "engine", None)
    engine_scheduler = getattr(engine, "lr_scheduler", None) if engine is not None else None
    if engine_scheduler is not None and all(engine_scheduler is not item for item in targets):
        targets.append(engine_scheduler)

    def step_all(count):
        for _ in range(int(count)):
            for target in targets:
                target.step()

    step_all(global_step)
    current = float(lr_scheduler.get_last_lr()[0])
    if global_step >= int(warmup_steps) and current < float(base_lr) * 0.999:
        # The constructed warmup can be scaled by world size while the logged
        # schedule reaches the base LR after `lr_warmup_steps` optimizer steps.
        step_all(int(warmup_steps) * max(int(accelerator.num_processes) - 1, 0))
        current = float(lr_scheduler.get_last_lr()[0])
    if global_step >= int(warmup_steps) and not math.isclose(
        current, float(base_lr), rel_tol=1e-3, abs_tol=1e-8
    ):
        raise RuntimeError(
            f"Portable resume at step {global_step} has lr {current}, expected {base_lr}"
        )
    return current


def main(args):
    if (
        args.training_config.is_train_dmd
        or args.training_config.allow_identity_dmd
        or args.training_config.allow_identity_mid_stage2
        or args.training_config.is_enable_stage2
        or args.training_config.is_use_ode_regression
        or args.training_config.is_use_gan
        or args.training_config.is_use_reward_model
        or args.data_config.use_stage3_dataset
    ):
        raise NotImplementedError(
            "DMD distillation and stage-2 training are not included in this release; "
            "only WorldBind-Base (stage-1) training is supported."
        )

    if args.data_config.use_stage1_dataset and args.data_config.use_ucpe_random_chunk_dataset:
        from helios.dataset.dataloader_ucpe_random_chunk import (
            build_dl3dv_ucpe_dataset,
            build_osp_dl3dv_ucpe_dataset,
            build_osp_dl3dv_mind_ucpe_dataset,
            build_osp_dl3dv_mind_mind1st_ucpe_dataset,
            build_osp_istock_ucpe_dataset,
            build_ospv1_ospv2_ucpe_dataset,
            build_ospv1_ospv2_dl3dv_ucpe_dataset,
        )
        from helios.dataset.lagernvs_two_source_mix import (
            DL3DV_ONLY_SAMPLING_MODE,
            FIXED_1_3_SAMPLING_MODE,
            FIXED_1_3_1_SAMPLING_MODE,
            FIXED_2_6_1_1_SAMPLING_MODE,
            FOUR_DOMAIN_NAMES,
            FOUR_DOMAIN_STEPS_PER_CYCLE,
            NATURAL_SAMPLING_MODE,
            THREE_DOMAIN_NAMES,
            THREE_DOMAIN_STEPS_PER_CYCLE,
            LagerNVSDistributedBatchSampler,
            LagerNVSMultiDomainDataset,
            plan_lagernvs_resume,
        )
    elif args.data_config.use_stage1_dataset:
        from helios.dataset.dataloader_history_latents_dist import (
            BucketedFeatureDataset,
            BucketedSampler,
            collate_fn,
        )
    else:
        from helios.dataset.dataloader_mp4_dist import (
            BucketedFeatureDataset,
            BucketedSampler,
            collate_fn,
        )

    if torch.backends.mps.is_available() and args.training_config.mixed_precision == "bf16":
        # due to pytorch#99272, MPS does not yet support bfloat16.
        raise ValueError(
            "Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead."
        )

    logging_dir = Path(args.output_dir, args.logging_dir)

    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)
    kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    init_kwargs = InitProcessGroupKwargs(backend="nccl", timeout=timedelta(seconds=1800))

    accelerator = Accelerator(
        gradient_accumulation_steps=args.training_config.gradient_accumulation_steps,
        mixed_precision=args.training_config.mixed_precision,
        log_with=args.report_to.report_to,
        project_config=accelerator_project_config,
        kwargs_handlers=[kwargs, init_kwargs],
    )
    if args.model_config.repencoder_enabled:
        debug_single_gpu_smoke = os.environ.get(
            "HELIOS_3D_DEBUG_SINGLE_GPU_SMOKE", "0"
        ) == "1"
        valid_debug_smoke = (
            debug_single_gpu_smoke
            and accelerator.num_processes == 1
            and int(args.training_config.max_train_steps) == 1
            and not bool(args.validation_config.first_step_valid)
            and not bool(args.validation_config.run_final_validation)
            and not bool(args.training_config.checkpoint_at_step_zero)
            and args.training_config.resume_from_checkpoint is None
        )
        expected_world_size = (
            32
            if str(args.data_config.lagernvs_sampling_mode)
            in {
                NATURAL_SAMPLING_MODE,
                FIXED_1_3_1_SAMPLING_MODE,
                FIXED_2_6_1_1_SAMPLING_MODE,
            }
            else 16
        )
        if str(args.data_config.lagernvs_sampling_mode) == DL3DV_ONLY_SAMPLING_MODE:
            expected_world_size = accelerator.num_processes
        if accelerator.num_processes != expected_world_size and not valid_debug_smoke:
            raise RuntimeError(
                "The audited frozen-RepEncoder/UCPE/Helios-LoRA run requires exactly "
                f"{expected_world_size} processes for sampling_mode="
                f"{args.data_config.lagernvs_sampling_mode!r}, "
                f"got world_size={accelerator.num_processes}. A one-process exception is "
                "accepted only for a one-step, no-validation, no-checkpoint debug smoke."
            )
        if valid_debug_smoke:
            accelerator.print(
                "[debug-smoke] enabling the guarded one-GPU/one-step training preflight"
            )
        deepspeed_plugin = accelerator.state.deepspeed_plugin
        if accelerator.num_processes > 1 and deepspeed_plugin is None:
            raise RuntimeError(
                "Distributed V1 training requires the validated DeepSpeed ZeRO-2 path"
            )
        if deepspeed_plugin is not None:
            zero_stage = int(
                deepspeed_plugin.deepspeed_config.get("zero_optimization", {}).get("stage", 0)
            )
            if zero_stage != 2:
                raise RuntimeError(
                    f"V1 training is validated only with DeepSpeed ZeRO stage 2, got stage={zero_stage}"
                )
    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
        config_path = os.path.join(args.output_dir, "config.json")
        current_conf = OmegaConf.to_container(args, resolve=True)
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                existing_conf = json.load(f)

            ignore_keys = {
                "training_config.local_rank",
                "training_config.resume_from_checkpoint",
            }
            mismatches = compare_configs(existing_conf, current_conf, ignore_keys=ignore_keys)
            if mismatches:
                print("Config mismatches found:")
                for mismatch in mismatches:
                    print(f"  - {mismatch}")
                raise ValueError("Configuration mismatch detected!")
        else:
            with open(config_path, "w") as f:
                json.dump(current_conf, f, indent=4)

    if args.training_config.use_ema:
        args.training_config.ema_zero3_port = os.environ.get("MASTER_PORT", "12345")

    # Disable AMP for MPS.
    if torch.backends.mps.is_available():
        accelerator.native_amp = False

    if args.report_to.report_to == "wandb":
        if not is_wandb_available():
            raise ImportError("Make sure to install wandb if you want to use it for logging during training.")

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        ucpe_device_specific_seed = bool(args.data_config.use_ucpe_random_chunk_dataset)
        set_seed(args.seed, device_specific=ucpe_device_specific_seed)
        if ucpe_device_specific_seed:
            accelerator.print(
                "[ucpe-seed-audit] "
                + json.dumps(
                    {
                        "base_seed": int(args.seed),
                        "device_specific": True,
                        "effective_seed_rule": "base_seed_plus_global_process_index",
                        "world_size": accelerator.num_processes,
                    },
                    sort_keys=True,
                )
            )

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

    # Load the tokenizers
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_config.pretrained_model_name_or_path,
        subfolder="tokenizer",
        revision=args.model_config.revision,
    )

    # For mixed precision training we cast all non-trainable weights (vae, text_encoder and transformer) to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # Load scheduler and models
    noise_scheduler = UniPCMultistepScheduler.from_pretrained("scripts/accelerate_configs/scheduler_config.json")
    if args.training_config.weighting_scheme == "ucpe_success":
        noise_scheduler_copy = UCPEFlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True)
        noise_scheduler_copy.set_timesteps(1000, training=True)
    else:
        noise_scheduler_copy = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000)

    vae = AutoencoderKLWan.from_pretrained(
        args.model_config.pretrained_model_name_or_path,
        subfolder="vae",
        revision=args.model_config.revision,
        variant=args.model_config.variant,
        torch_dtype=torch.float32,
        device_map=accelerator.device,
    )
    if args.model_config.enable_slicing:
        vae.enable_slicing()
    if args.model_config.enable_tiling:
        vae.enable_tiling()

    text_encoder = UMT5EncoderModel.from_pretrained(
        args.model_config.pretrained_model_name_or_path,
        subfolder="text_encoder",
        revision=args.model_config.revision,
        variant=args.model_config.variant,
        dtype=weight_dtype,
        device_map=accelerator.device,
    )
    # For negative prompt
    with torch.no_grad():
        negative_prompt_embeds, _ = encode_prompt(
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            prompt=args.data_config.negative_prompt,
            device=accelerator.device,
        )

    transformer_additional_kwargs = {
        "has_multi_term_memory_patch": args.training_config.has_multi_term_memory_patch,
        "zero_history_timestep": args.training_config.zero_history_timestep,
        "restrict_self_attn": args.training_config.restrict_self_attn,
        "guidance_cross_attn": args.training_config.guidance_cross_attn,
        "is_train_restrict_lora": args.training_config.is_train_restrict_lora,
        "restrict_lora": args.training_config.restrict_lora,
        "restrict_lora_rank": args.training_config.restrict_lora_rank,
        "is_amplify_history": args.training_config.is_amplify_history,
        "history_scale_mode": args.training_config.history_scale_mode,
        "memory_in_channels": 17 if args.model_config.use_memory_mask_channel else 16,
        "memory_inject_mode": args.model_config.memory_inject_mode,
    }
    transformer = HeliosTransformer3DModel.from_pretrained(
        args.model_config.transformer_model_name_or_path,
        subfolder=args.model_config.subfolder or "transformer",
        transformer_additional_kwargs=transformer_additional_kwargs,
    )
    transformer = replace_rmsnorm_with_fp32(transformer)
    transformer = replace_all_norms_with_flash_norms(transformer)
    replace_rope_with_flash_rope()

    # We only train the additional adapter LoRA layers
    transformer.requires_grad_(False)
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    vae.eval()
    text_encoder.eval()

    use_transformer_lora = not args.model_config.train_ucpe_only and (
        args.model_config.lora_layers is not None or bool(args.model_config.lora_target_modules)
    )
    transformer_lora_config = None
    target_modules = []
    if use_transformer_lora:
        if args.model_config.lora_layers is not None:
            if args.model_config.lora_layers != "all-linear":
                target_modules = [layer.strip() for layer in args.model_config.lora_layers.split(",")]
                # add the input layer to the mix.
                if args.training_config.is_train_lora_patch_embedding and "patch_embedding" not in target_modules:
                    target_modules.append("patch_embedding")

                # add multi-term memory patches to the mix
                if args.training_config.is_train_lora_multi_term_memory_patchg:
                    for patch_name in ["patch_short", "patch_mid", "patch_memory"]:
                        if patch_name not in target_modules:
                            target_modules.append(patch_name)
            elif args.model_config.lora_layers == "all-linear":
                target_modules = set()
                for name, module in transformer.named_modules():
                    if isinstance(module, torch.nn.Linear):
                        target_modules.add(name)
                target_modules = list(target_modules)
                # add the input layer to the mix.
                if args.training_config.is_train_lora_patch_embedding and "patch_embedding" not in target_modules:
                    target_modules.append("patch_embedding")

                # add multi-term memory patches to the mix
                if args.training_config.is_train_lora_multi_term_memory_patchg:
                    for patch_name in ["patch_short", "patch_mid", "patch_memory"]:
                        if patch_name not in target_modules:
                            target_modules.append(patch_name)
            target_modules = [t for t in target_modules if "norm" not in t]
        else:
            target_modules = args.model_config.lora_target_modules

        # now we will add new LoRA weights to the transformer layers
        transformer_lora_config = LoraConfig(
            r=args.model_config.lora_rank,
            lora_alpha=args.model_config.lora_alpha,
            lora_dropout=args.model_config.lora_dropout,
            init_lora_weights="gaussian",
            target_modules=list(target_modules),
            exclude_modules=list(args.model_config.lora_exclude_modules),
        )
        transformer.add_adapter(transformer_lora_config)

    ucpe_enabled = args.model_config.camera_condition != "none"
    if ucpe_enabled:
        patch_helios_transformer_ucpe(
            transformer,
            method=args.model_config.camera_condition,
            height=args.data_config.single_height,
            width=args.data_config.single_width,
            attn_compress=args.model_config.attn_compress,
            adaptation_method=args.model_config.adaptation_method,
            vae_scale_factor_spatial=8,
        )
        if args.model_config.ucpe_adapter_init_ckpt_path is not None:
            load_info = load_ucpe_camera_adapter_weights(
                transformer,
                args.model_config.ucpe_adapter_init_ckpt_path,
            )
            accelerator.print(
                f"Initialized Helios UCPE adapter from {args.model_config.ucpe_adapter_init_ckpt_path}: {load_info}"
            )

    if args.model_config.train_norm_layers:
        for name, param in transformer.named_parameters():
            if any(k in name for k in NORM_LAYER_PREFIXES):
                param.requires_grad = True

    # set trainable parameter
    trainable_modules = []
    if args.training_config.is_train_full_multi_term_memory_patchg:
        trainable_modules.extend(["patch_short", "patch_mid", "patch_memory", "patch_memory_add"])
    if args.training_config.is_train_full_patch_embedding:
        trainable_modules.append("patch_embedding")
    if args.training_config.is_train_restrict_lora:
        trainable_modules.extend(["q_loras", "k_loras", "v_loras"])
    if args.training_config.is_amplify_history:
        trainable_modules.append("history_key_scale")
    for name, param in transformer.named_parameters():
        for trainable_module_name in trainable_modules:
            if trainable_module_name in name:
                param.requires_grad = True
                break

    if ucpe_enabled:
        if args.model_config.train_ucpe_only:
            transformer.requires_grad_(False)
        for name, param in transformer.named_parameters():
            if ".cam_self_attn." in name:
                param.requires_grad = True

    if args.model_config.train_ucpe_only:
        camera_trainable = [
            (name, param) for name, param in transformer.named_parameters() if param.requires_grad
        ]
        unexpected_trainable = [name for name, _ in camera_trainable if ".cam_self_attn." not in name]
        if not camera_trainable or unexpected_trainable:
            raise RuntimeError(
                "UCPE-only trainable-parameter invariant failed: "
                f"camera_parameters={len(camera_trainable)}, unexpected={unexpected_trainable[:8]}"
            )
        trainable_names = [name for name, _ in camera_trainable]
        trainable_parameter_count = sum(param.numel() for _, param in camera_trainable)
        accelerator.print(
            "[ucpe-trainable-audit] "
            + json.dumps(
                {
                    "first_name": trainable_names[0],
                    "last_name": trainable_names[-1],
                    "only_ucpe": True,
                    "parameter_count": trainable_parameter_count,
                    "tensor_count": len(camera_trainable),
                    "unexpected_count": 0,
                },
                sort_keys=True,
            )
        )

    if args.training_config.use_ema:
        model_cls = HeliosTransformer3DModel
        transformer_cpu = copy.deepcopy(transformer)
        with open(args.training_config.ema_deepspeed_config_file, "r") as f:
            ds_config = json.load(f)

    if args.model_config.load_checkpoints_custom:
        load_model_checkpoint(
            args=args,
            checkpoint_path=args.model_config.load_model_path,
            transformer=transformer,
            pipeline_class=HeliosPipeline,
            norm_layer_prefixes=NORM_LAYER_PREFIXES,
            convert_unet_state_dict_to_peft_fn=convert_unet_state_dict_to_peft,
            set_peft_model_state_dict_fn=set_peft_model_state_dict,
            cast_training_params_fn=cast_training_params,
        )

    repencoder_memory_runtime = None
    if args.model_config.repencoder_enabled:
        from helios.repencoder import RepEncoder

        repencoder_memory_runtime = RepEncoder.from_pretrained(
            args.model_config.repencoder_checkpoint_path,
            expected_sha256=args.model_config.repencoder_checkpoint_sha256,
            device=accelerator.device,
            compute_dtype="bf16",
        )
        if hasattr(transformer, "repencoder_memory"):
            raise RuntimeError("Helios transformer already has a repencoder_memory module")
        transformer.add_module("repencoder_memory", repencoder_memory_runtime)
        parameter_count = sum(
            parameter.numel() for parameter in repencoder_memory_runtime.parameters()
        )
        tensor_count = len(repencoder_memory_runtime.state_dict())
        if parameter_count != 1_141_128_528 or tensor_count != 2_331:
            raise RuntimeError(
                "RepEncoder architecture/checkpoint boundary mismatch: "
                f"tensors={tensor_count} parameters={parameter_count}"
            )
        manifest = repencoder_memory_runtime.report.get("manifest", {})
        if (
            manifest.get("format") != "helios_repencoder_manifest_v2_unmerged_lora"
            or manifest.get("compute_contract") != "legacy_bfloat16_autocast"
            or manifest.get("input_boundary") != "standardized_wan_latent_source9"
            or manifest.get("output_boundary") != "standardized_wan_latent_memory4"
            or manifest.get("source0") != "recent[-1]"
            or list(manifest.get("target_slots", ())) != [2, 4, 6, 8]
            or manifest.get("lora", {}).get("merged_into_dense_weights") is not False
            or manifest.get("lora", {}).get("factor_dtype") != "float32"
        ):
            raise RuntimeError(
                "RepEncoder checkpoint does not satisfy the proven clean/unmerged-LoRA contract"
            )
        repencoder_memory_runtime.requires_grad_(False)
        repencoder_memory_runtime.eval()
        leaked_trainable = [
            name for name, parameter in repencoder_memory_runtime.named_parameters()
            if parameter.requires_grad
        ]
        if leaked_trainable:
            raise RuntimeError(
                "Frozen RepEncoder exposes trainable parameters: "
                f"{leaked_trainable[:8]}"
            )
        accelerator.print(
            "[repencoder-frozen-runtime-audit] "
            + json.dumps(
                {
                    "model_sha256": repencoder_memory_runtime.report["model_sha256"],
                    "parameter_count": parameter_count,
                    "tensor_count": tensor_count,
                    "trainable_parameter_count": 0,
                    "trainable_tensor_count": 0,
                    "compute_dtype": repencoder_memory_runtime.report["compute_dtype"],
                    "manifest_format": manifest["format"],
                    "lora_merged": manifest["lora"]["merged_into_dense_weights"],
                },
                sort_keys=True,
            )
        )

    if torch.backends.mps.is_available() and weight_dtype == torch.bfloat16:
        # due to pytorch#99272, MPS does not yet support bfloat16.
        raise ValueError(
            "Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead."
        )

    # Move vae, transformer and text_encoder to device and cast to weight_dtype
    target_device = "cpu" if args.data_config.use_stage1_dataset else accelerator.device
    vae.to(target_device)
    text_encoder.to(target_device)
    free_memory()

    # we never offload the transformer to CPU, so we can just use the accelerator device
    for name, param in transformer.named_parameters():
        if name.startswith("repencoder_memory."):
            # RepEncoder owns an exact mixed BF16/FP32 dtype layout. Never cast
            # these parameters through the parent Helios model.
            continue
        should_keep_fp32 = any(pattern in name for pattern in transformer.__class__._keep_in_fp32_modules)
        if should_keep_fp32:
            param.data = param.data.to(torch.float32)
        else:
            param.data = param.data.to(weight_dtype)
    transformer.to(accelerator.device)
    free_memory()

    if args.training_config.enable_npu_flash_attention:
        if is_torch_npu_available():
            accelerator.print("npu flash attention enabled.")
            transformer.enable_npu_flash_attention()
        else:
            raise ValueError("npu flash attention requires torch_npu extensions and is supported only on npu devices.")

    if args.training_config.enable_xformers_memory_efficient_attention:
        if is_xformers_available():
            import xformers

            xformers_version = version.parse(xformers.__version__)
            if xformers_version == version.parse("0.0.16"):
                logger.warning(
                    "xFormers 0.0.16 cannot be used for training in some GPUs. If you observe problems during training, please update xFormers to at least 0.0.17. See https://huggingface.co/docs/diffusers/main/en/optimization/xformers for more details."
                )
            transformer.enable_xformers_memory_efficient_attention()
        else:
            raise ValueError("xformers is not available. Make sure it is installed correctly")

    if args.training_config.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()

    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        model = model._orig_mod if is_compiled_module(model) else model
        return model

    def get_helios_peft_model_state_dict(model):
        return {
            key: value
            for key, value in get_peft_model_state_dict(model).items()
            if "repencoder_memory." not in key
        }

    def frozen_repencoder_identity(runtime):
        report = runtime.report
        manifest = report.get("manifest")
        if not isinstance(manifest, dict):
            raise RuntimeError("Frozen RepEncoder manifest audit is missing")
        identity = {
            "format": manifest.get("format"),
            "model_sha256": report.get("model_sha256"),
            "compute_dtype": report.get("compute_dtype"),
            "parameter_count": manifest.get("parameter_count"),
            "tensor_count": manifest.get("tensor_count"),
            "input_boundary": manifest.get("input_boundary"),
            "output_boundary": manifest.get("output_boundary"),
            "source0": manifest.get("source0"),
            "target_slots": manifest.get("target_slots"),
            "lora": manifest.get("lora"),
        }
        missing = [key for key, value in identity.items() if value is None]
        if missing:
            raise RuntimeError(
                f"Frozen RepEncoder identity is incomplete: {missing}"
            )
        return identity

    def save_joint_extra_components(args, model=None, model_state_dict=None, output_dir=None):
        save_extra_components(
            args,
            model=model,
            model_state_dict=model_state_dict,
            output_dir=output_dir,
        )
        if not args.model_config.repencoder_enabled:
            return
        if model is None:
            raise RuntimeError("Clean checkpoint saving requires the unwrapped model")
        runtime = getattr(model, "repencoder_memory", None)
        if runtime is None:
            raise RuntimeError("Joint checkpoint model lacks repencoder_memory")
        manifest = {
            "format": "helios_frozen_repencoder_reference_v1",
            "history_contract": "memory4_lagernvs_mid2_recent1",
            "target_slots": [2, 4, 6, 8],
            "trainable": False,
            "repencoder": frozen_repencoder_identity(runtime),
        }
        Path(output_dir, "repencoder_frozen.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    # create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
    def save_model_hook(models, weights, output_dir):
        if accelerator.is_main_process:
            transformer_lora_layers_to_save = None
            modules_to_save = {}
            model_to_save = None

            for model in models:
                if isinstance(unwrap_model(model), type(unwrap_model(transformer))):
                    model = unwrap_model(model)
                    model_to_save = model
                    if use_transformer_lora:
                        transformer_lora_layers_to_save = get_helios_peft_model_state_dict(model)
                        if args.model_config.train_norm_layers:
                            transformer_norm_layers_to_save = {
                                f"transformer.{name}": param
                                for name, param in model.named_parameters()
                                if any(k in name for k in NORM_LAYER_PREFIXES)
                            }
                            transformer_lora_layers_to_save = {
                                **transformer_lora_layers_to_save,
                                **transformer_norm_layers_to_save,
                            }
                        modules_to_save["transformer"] = model
                else:
                    raise ValueError(f"unexpected save model: {model.__class__}")

                # make sure to pop weight so that corresponding model is not saved again
                if weights:
                    weights.pop()

            if use_transformer_lora:
                HeliosPipeline.save_lora_weights(
                    output_dir,
                    transformer_lora_layers=transformer_lora_layers_to_save,
                    **_collate_lora_metadata(modules_to_save),
                )

            save_joint_extra_components(args, model=model_to_save, output_dir=output_dir)

    def restore_stateful_dataloader(input_dir):
        """Restore a mid-epoch loader, or start fresh after an exhausted epoch."""

        dcp_dir = os.path.join(input_dir, "distributed_checkpoint")
        if args.data_config.use_ucpe_random_chunk_dataset:
            checkpoint_name = Path(input_dir).name
            if not checkpoint_name.startswith("checkpoint-"):
                raise ValueError(
                    "Cannot resolve LagerNVS dataloader resume position from "
                    f"checkpoint path {input_dir!r}"
                )
            checkpoint_step_text = checkpoint_name.removeprefix("checkpoint-")
            if not checkpoint_step_text.isdigit():
                raise ValueError(
                    "LagerNVS resume requires checkpoint-N, got "
                    f"{checkpoint_name!r}"
                )
            resume_plan = plan_lagernvs_resume(
                global_step=int(checkpoint_step_text),
                update_steps_per_epoch=num_update_steps_per_epoch,
            )
            if not resume_plan.restore_dataloader_state:
                sampler.set_epoch(resume_plan.first_epoch, start_step=0)
                _set_epoch_on_dataset(train_dataset, resume_plan.first_epoch)
                accelerator.print(
                    "[lagernvs-dataloader-resume] "
                    + json.dumps(
                        {
                            "checkpoint_step": int(checkpoint_step_text),
                            "epoch": resume_plan.first_epoch,
                            "reason": "epoch_boundary_fresh_iterator",
                            "restored_stateful_loader": False,
                        },
                        sort_keys=True,
                    )
                )
                return
        dcp.load({"dataloader": train_dataloader}, checkpoint_id=dcp_dir)

    def validate_frozen_repencoder_resume(model, input_dir):
        if not args.model_config.repencoder_enabled:
            return
        runtime = getattr(model, "repencoder_memory", None)
        if runtime is None:
            raise RuntimeError("Resume target lacks repencoder_memory")
        manifest_path = Path(input_dir, "repencoder_frozen.json")
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Frozen RepEncoder resume manifest is missing: {manifest_path}"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("format") != "helios_frozen_repencoder_reference_v1"
            or manifest.get("trainable") is not False
            or manifest.get("repencoder") != frozen_repencoder_identity(runtime)
        ):
            raise RuntimeError(
                "Frozen RepEncoder resume manifest does not match the configured clean checkpoint"
            )
        runtime.requires_grad_(False)
        runtime.eval()

    def load_model_hook(models, input_dir):
        # Accelerate has already called DeepSpeedEngine.load_checkpoint before
        # invoking this hook.  In that path the real model, optimizer, scheduler,
        # and attached RepEncoder runtime are restored by the engine on every rank.
        # Reconstructing a second temporary Helios model here is both redundant
        # and unsafe for a multi-node resume (large transient host memory and portable
        # files that only global rank zero writes).  Only the separately managed
        # stateful dataloader remains to be restored.
        validate_frozen_repencoder_resume(unwrap_model(transformer), input_dir)
        if accelerator.distributed_type == DistributedType.DEEPSPEED:
            restore_stateful_dataloader(input_dir)
            return

        transformer_ = None
        while len(models) > 0:
            model = models.pop()

            if isinstance(unwrap_model(model), type(unwrap_model(transformer))):
                model = unwrap_model(model)
                transformer_ = model
            else:
                raise ValueError(f"unexpected save model: {model.__class__}")
        if transformer_ is None:
            raise RuntimeError("Accelerate load hook did not receive the Helios transformer")

        lora_state_dict = None
        if use_transformer_lora:
            lora_state_dict = HeliosPipeline.lora_state_dict(input_dir)

            transformer_state_dict = {
                f"{k.replace('transformer.', '')}": v
                for k, v in lora_state_dict.items()
                if k.startswith("transformer.")
            }
            transformer_state_dict = convert_unet_state_dict_to_peft(transformer_state_dict)
            incompatible_keys = set_peft_model_state_dict(transformer_, transformer_state_dict, adapter_name="default")
            if incompatible_keys is not None:
                # check only for unexpected keys
                unexpected_keys = getattr(incompatible_keys, "unexpected_keys", None)
                if unexpected_keys:
                    logger.warning(
                        f"Loading adapter weights from state_dict led to unexpected keys not found in the model: "
                        f" {unexpected_keys}. "
                    )

        if use_transformer_lora and args.model_config.train_norm_layers:
            transformer_norm_state_dict = {
                k: v
                for k, v in lora_state_dict.items()
                if k.startswith("transformer.") and any(norm_k in k for norm_k in NORM_LAYER_PREFIXES)
            }
            transformer_._transformer_norm_layers = HeliosPipeline._load_norm_into_transformer(
                transformer_norm_state_dict,
                transformer=transformer_,
                discard_original_layers=False,
            )

        load_extra_components(args, transformer_, os.path.join(input_dir, "transformer_partial.pth"))
        validate_frozen_repencoder_resume(transformer_, input_dir)

        # Make sure the trainable params are in float32. This is again needed since the base models
        # are in `weight_dtype`. More details:
        # https://github.com/huggingface/diffusers/pull/6514#discussion_r1449796804
        if args.training_config.mixed_precision != "fp32":
            models = [transformer_]
            # only upcast trainable parameters (LoRA) into fp32
            cast_training_params(models)

        restore_stateful_dataloader(input_dir)

    accelerator.register_save_state_pre_hook(save_model_hook)
    accelerator.register_load_state_pre_hook(load_model_hook)

    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if args.training_config.allow_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.training_config.scale_lr:
        args.training_config.learning_rate = (
            args.training_config.learning_rate
            * args.training_config.gradient_accumulation_steps
            * args.training_config.train_batch_size
            * accelerator.num_processes
        )

    # ZeRO-2 moves reduced gradients out of ``param.grad`` during backward.
    # Parameter hooks therefore capture lightweight scalar audit records before
    # DeepSpeed partitions/clears those gradients. The hooks do not modify the
    # gradient returned to the native Helios optimizer path.
    ucpe_gradient_audit_handles = []
    if args.model_config.train_ucpe_only:
        ucpe_gradient_audit_state = {
            "expected_names": {
                name for name, param in transformer.named_parameters() if param.requires_grad
            },
            "records": [],
        }

        def make_ucpe_gradient_audit_hook(parameter_name):
            def audit_hook(gradient):
                ucpe_gradient_audit_state["records"].append(
                    (
                        parameter_name,
                        torch.isfinite(gradient).all(),
                        torch.any(gradient != 0),
                        gradient.detach().float().square().sum(),
                    )
                )
                return gradient

            return audit_hook

        for name, param in transformer.named_parameters():
            if param.requires_grad:
                ucpe_gradient_audit_handles.append(param.register_hook(make_ucpe_gradient_audit_hook(name)))
        transformer._ucpe_gradient_audit_state = ucpe_gradient_audit_state

    repencoder_frozen_gradient_audit_validated = False

    # Make sure the trainable params are in float32.
    if args.training_config.mixed_precision != "fp32":
        models = [transformer]
        # only upcast trainable parameters (LoRA) into fp32
        cast_training_params(models, dtype=torch.float32)

    # Optimization parameters
    named_trainable_parameters = [
        (name, parameter) for name, parameter in transformer.named_parameters() if parameter.requires_grad
    ]
    if args.model_config.repencoder_enabled:
        repencoder_named_parameters = [
            (name, parameter)
            for name, parameter in named_trainable_parameters
            if name.startswith("repencoder_memory.")
        ]
        ucpe_named_parameters = [
            (name, parameter)
            for name, parameter in named_trainable_parameters
            if not name.startswith("repencoder_memory.") and ".cam_self_attn." in name
        ]
        memory_patch_modules = ("patch_short", "patch_mid", "patch_memory", "patch_memory_add")
        train_full_memory_patch = bool(args.training_config.is_train_full_multi_term_memory_patchg)

        def _is_memory_patch_name(parameter_name):
            return any(parameter_name.startswith(f"{module_name}.") for module_name in memory_patch_modules)

        helios_other_named_parameters = [
            (name, parameter)
            for name, parameter in named_trainable_parameters
            if not name.startswith("repencoder_memory.") and ".cam_self_attn." not in name
        ]
        if train_full_memory_patch:
            memory_patch_named_parameters = [
                (name, parameter)
                for name, parameter in helios_other_named_parameters
                if _is_memory_patch_name(name)
            ]
            helios_lora_named_parameters = [
                (name, parameter)
                for name, parameter in helios_other_named_parameters
                if not _is_memory_patch_name(name)
            ]
        else:
            memory_patch_named_parameters = []
            helios_lora_named_parameters = helios_other_named_parameters
        if repencoder_named_parameters:
            raise RuntimeError(
                "Frozen RepEncoder parameters leaked into the optimizer: "
                f"{[name for name, _ in repencoder_named_parameters[:8]]}"
            )
        if not ucpe_named_parameters or not helios_lora_named_parameters:
            raise RuntimeError(
                "V1 optimizer requires non-empty Helios DiT LoRA and UCPE groups"
            )
        unexpected_helios_trainable = [
            name
            for name, _ in helios_lora_named_parameters
            if "lora_" not in name
        ]
        if unexpected_helios_trainable:
            raise RuntimeError(
                "The Helios optimizer group must contain only the rank-128 PEFT LoRA; "
                f"unexpected={unexpected_helios_trainable[:8]}"
            )

        expected_lora_boundary = (812, 623_157_248)
        expected_group_boundaries = {
            "helios_lora": expected_lora_boundary,
            "ucpe": (400, 525_388_800),
        }
        named_groups = {
            "helios_lora": helios_lora_named_parameters,
            "ucpe": ucpe_named_parameters,
        }
        if train_full_memory_patch:
            inner_dim = int(transformer.inner_dim)
            memory_in_channels = 17 if args.model_config.use_memory_mask_channel else 16
            expected_weight_shapes = {
                "patch_short": (inner_dim, 16, 1, 2, 2),
                "patch_mid": (inner_dim, 16, 2, 4, 4),
                "patch_memory": (inner_dim, memory_in_channels, 1, 2, 2),
                "patch_memory_add": (inner_dim, 17, 1, 2, 2),
            }
            expected_patch_names = []
            for module_name in ("patch_short", "patch_mid", "patch_memory"):
                module = getattr(transformer, module_name, None)
                if module is None:
                    raise RuntimeError(f"Full memory-patch training requires {module_name}")
                weight = module.weight
                bias = module.bias
                if tuple(weight.shape) != expected_weight_shapes[module_name] or tuple(bias.shape) != (inner_dim,):
                    raise RuntimeError(
                        f"{module_name} shape mismatch: weight={tuple(weight.shape)} "
                        f"bias={tuple(bias.shape)} expected_weight={expected_weight_shapes[module_name]}"
                    )
                expected_patch_names.extend([f"{module_name}.weight", f"{module_name}.bias"])
            add_module = getattr(transformer, "patch_memory_add", None)
            if args.model_config.memory_inject_mode in ("add", "add_only"):
                if add_module is None:
                    raise RuntimeError("add injection requires a trainable patch_memory_add")
            if add_module is not None:
                if (
                    tuple(add_module.weight.shape) != expected_weight_shapes["patch_memory_add"]
                    or tuple(add_module.bias.shape) != (inner_dim,)
                ):
                    raise RuntimeError(
                        "patch_memory_add shape mismatch: "
                        f"weight={tuple(add_module.weight.shape)} bias={tuple(add_module.bias.shape)}"
                    )
                expected_patch_names.extend(["patch_memory_add.weight", "patch_memory_add.bias"])
            actual_patch_names = [name for name, _ in memory_patch_named_parameters]
            if actual_patch_names != expected_patch_names:
                raise RuntimeError(
                    "Memory-patch optimizer group mismatch: "
                    f"expected={expected_patch_names}, got={actual_patch_names}"
                )
            named_groups["memory_patch"] = memory_patch_named_parameters
            expected_patch_params = 0
            for module_name in dict.fromkeys(name.rsplit(".", 1)[0] for name in expected_patch_names):
                expected_patch_params += math.prod(expected_weight_shapes[module_name]) + inner_dim
            expected_group_boundaries["memory_patch"] = (len(expected_patch_names), expected_patch_params)
        group_audit = {}
        for group_name, named_group in named_groups.items():
            actual = (len(named_group), sum(parameter.numel() for _, parameter in named_group))
            expected = expected_group_boundaries[group_name]
            if actual != expected:
                raise RuntimeError(
                    f"{group_name} trainable boundary mismatch: expected tensors/params={expected}, "
                    f"got {actual}"
                )
            group_audit[group_name] = {
                "tensor_count": actual[0],
                "parameter_count": actual[1],
            }
        params_to_optimize = [
            {
                "params": [parameter for _, parameter in helios_lora_named_parameters],
                "lr": args.training_config.learning_rate,
                "name": "helios_lora",
            },
            {
                "params": [parameter for _, parameter in ucpe_named_parameters],
                "lr": args.training_config.learning_rate,
                "name": "ucpe",
            },
        ]
        if train_full_memory_patch:
            params_to_optimize.append(
                {
                    "params": [parameter for _, parameter in memory_patch_named_parameters],
                    "lr": args.training_config.learning_rate,
                    "name": "memory_patch",
                }
            )
        accelerator.print(
            "[trainable-group-audit] "
            + json.dumps(group_audit, sort_keys=True)
        )
    else:
        transformer_lora_parameters = [parameter for _, parameter in named_trainable_parameters]
        params_to_optimize = [
            {"params": transformer_lora_parameters, "lr": args.training_config.learning_rate}
        ]

    use_deepspeed_optimizer = (
        accelerator.state.deepspeed_plugin is not None
        and "optimizer" in accelerator.state.deepspeed_plugin.deepspeed_config
    )
    use_deepspeed_scheduler = (
        accelerator.state.deepspeed_plugin is not None
        and "scheduler" in accelerator.state.deepspeed_plugin.deepspeed_config
    )

    optimizer = get_optimizer(args, accelerator, params_to_optimize, use_deepspeed=use_deepspeed_optimizer)
    if args.training_config.weighting_scheme == "ucpe_success":
        if use_deepspeed_optimizer:
            raise RuntimeError("The UCPE-success alignment run requires the native AdamW optimizer path")
        for optimizer_group in optimizer.param_groups:
            if not math.isclose(float(optimizer_group["lr"]), 3e-5, rel_tol=0.0, abs_tol=1e-12):
                raise RuntimeError(
                    "UCPE-success optimizer LR mismatch for "
                    f"{optimizer_group.get('name', 'unnamed')}: {optimizer_group['lr']}"
                )
            if optimizer_group["weight_decay"] != 0.01:
                raise RuntimeError(
                    f"UCPE-success optimizer weight decay mismatch: {optimizer_group['weight_decay']}"
                )
            if tuple(optimizer_group["betas"]) != (0.9, 0.999):
                raise RuntimeError(f"UCPE-success optimizer betas mismatch: {optimizer_group['betas']}")
            if optimizer_group["eps"] != 1e-8:
                raise RuntimeError(f"UCPE-success optimizer epsilon mismatch: {optimizer_group['eps']}")
        optimizer_group = optimizer.param_groups[0]
        accelerator.print(
            "[ucpe-optimizer-audit] "
            + json.dumps(
                {
                    "betas": list(optimizer_group["betas"]),
                    "eps": optimizer_group["eps"],
                    "grad_clip_enabled": args.training_config.max_grad_norm is not None,
                    "learning_rate": optimizer_group["lr"],
                    "optimizer": optimizer.__class__.__name__,
                    "weight_decay": optimizer_group["weight_decay"],
                },
                sort_keys=True,
            )
        )
    # Dataset and DataLoaders creation:
    dataset_sampling_ratios = {}
    if args.data_config.dataset_sampling_ratios:
        for temp_key, temp_value in zip(args.data_config.instance_data_root, args.data_config.dataset_sampling_ratios):
            clean_path = temp_key.rstrip("/")
            dataset_sampling_ratios[clean_path] = temp_value

    if args.data_config.use_stage1_dataset and args.data_config.use_ucpe_random_chunk_dataset:
        common_ucpe_dataset_kwargs = {
            "single_width": args.data_config.single_width,
            "default_xi": args.data_config.default_xi,
            "intrinsics_strategy": args.data_config.da3_intrinsics_strategy,
            "memory_size": args.training_config.memory_size,
            "history_sizes": tuple(args.training_config.history_sizes),
            "is_keep_x0": True,
            "first_chunk_i2v_ratio": args.data_config.first_chunk_i2v_ratio,
            "seed": args.data_config.random_chunk_seed,
        }
        if args.data_config.data_source == "dl3dv_feature":
            train_dataset = build_dl3dv_ucpe_dataset(
                dl3dv_feature_root=args.data_config.dl3dv_feature_root,
                dl3dv_camera_json_root=args.data_config.dl3dv_camera_json_root,
                dl3dv_valid_chunk_indices_json=args.data_config.dl3dv_valid_chunk_indices_json,
                dl3dv_max_chunk_delta_t=args.data_config.dl3dv_max_chunk_delta_t,
                dl3dv_record_max_retries=args.data_config.dl3dv_record_max_retries,
                # Also set for the RepEncoder baseline: restricts training to cached videos only.
                identity_memory_root=args.data_config.identity_memory_root,
                identity_memory_secondary_root=args.data_config.identity_memory_secondary_root,
                split_json=args.data_config.dl3dv_split_json,
                split_role=args.data_config.dl3dv_split_role,
                video_ids_manifest=args.data_config.dl3dv_video_ids_manifest,
                **common_ucpe_dataset_kwargs,
            )
        elif args.data_config.data_source == "osp_istock_feature":
            train_dataset = build_osp_istock_ucpe_dataset(
                feature_root=args.data_config.osp_istock_feature_root,
                valid_chunk_indices_json=args.data_config.osp_istock_valid_chunk_indices_json,
                train_rand_pool_path=args.data_config.osp_istock_train_rand_pool_path,
                train_i2v_pool_path=args.data_config.osp_istock_train_i2v_pool_path,
                max_chunk_delta_t=args.data_config.osp_istock_max_chunk_delta_t,
                **common_ucpe_dataset_kwargs,
            )
        elif args.data_config.data_source == "osp_dl3dv_mixed_feature":
            train_dataset = build_osp_dl3dv_ucpe_dataset(
                osp_istock_feature_root=args.data_config.osp_istock_feature_root,
                osp_istock_valid_chunk_indices_json=args.data_config.osp_istock_valid_chunk_indices_json,
                osp_istock_train_rand_pool_path=args.data_config.osp_istock_train_rand_pool_path,
                osp_istock_train_i2v_pool_path=args.data_config.osp_istock_train_i2v_pool_path,
                osp_istock_max_chunk_delta_t=args.data_config.osp_istock_max_chunk_delta_t,
                dl3dv_feature_root=args.data_config.dl3dv_feature_root,
                dl3dv_camera_json_root=args.data_config.dl3dv_camera_json_root,
                dl3dv_valid_chunk_indices_json=args.data_config.dl3dv_valid_chunk_indices_json,
                dl3dv_max_chunk_delta_t=args.data_config.dl3dv_max_chunk_delta_t,
                dl3dv_record_max_retries=args.data_config.dl3dv_record_max_retries,
                **common_ucpe_dataset_kwargs,
            )
        elif args.data_config.data_source == "osp_dl3dv_mind_mixed_feature":
            train_dataset = build_osp_dl3dv_mind_ucpe_dataset(
                osp_istock_feature_root=args.data_config.osp_istock_feature_root,
                osp_istock_valid_chunk_indices_json=args.data_config.osp_istock_valid_chunk_indices_json,
                osp_istock_train_rand_pool_path=args.data_config.osp_istock_train_rand_pool_path,
                osp_istock_train_i2v_pool_path=args.data_config.osp_istock_train_i2v_pool_path,
                osp_istock_max_chunk_delta_t=args.data_config.osp_istock_max_chunk_delta_t,
                dl3dv_feature_root=args.data_config.dl3dv_feature_root,
                dl3dv_camera_json_root=args.data_config.dl3dv_camera_json_root,
                dl3dv_valid_chunk_indices_json=args.data_config.dl3dv_valid_chunk_indices_json,
                dl3dv_max_chunk_delta_t=args.data_config.dl3dv_max_chunk_delta_t,
                mind_feature_root=args.data_config.mind_feature_root,
                mind_valid_chunk_indices_json=args.data_config.mind_valid_chunk_indices_json,
                mind_train_rand_pool_path=args.data_config.mind_train_rand_pool_path,
                mind_max_chunk_delta_t=args.data_config.mind_max_chunk_delta_t,
                dl3dv_record_max_retries=args.data_config.dl3dv_record_max_retries,
                **common_ucpe_dataset_kwargs,
            )
        elif args.data_config.data_source == "osp_dl3dv_mind_mind1st_mixed_feature":
            train_dataset = build_osp_dl3dv_mind_mind1st_ucpe_dataset(
                osp_istock_feature_root=args.data_config.osp_istock_feature_root,
                osp_istock_valid_chunk_indices_json=args.data_config.osp_istock_valid_chunk_indices_json,
                osp_istock_train_rand_pool_path=args.data_config.osp_istock_train_rand_pool_path,
                osp_istock_train_i2v_pool_path=args.data_config.osp_istock_train_i2v_pool_path,
                osp_istock_max_chunk_delta_t=args.data_config.osp_istock_max_chunk_delta_t,
                dl3dv_feature_root=args.data_config.dl3dv_feature_root,
                dl3dv_camera_json_root=args.data_config.dl3dv_camera_json_root,
                dl3dv_valid_chunk_indices_json=args.data_config.dl3dv_valid_chunk_indices_json,
                dl3dv_max_chunk_delta_t=args.data_config.dl3dv_max_chunk_delta_t,
                mind_feature_root=args.data_config.mind_feature_root,
                mind_valid_chunk_indices_json=args.data_config.mind_valid_chunk_indices_json,
                mind_train_rand_pool_path=args.data_config.mind_train_rand_pool_path,
                mind_max_chunk_delta_t=args.data_config.mind_max_chunk_delta_t,
                mind_1st_feature_root=args.data_config.mind_1st_feature_root,
                mind_1st_valid_chunk_indices_json=args.data_config.mind_1st_valid_chunk_indices_json,
                mind_1st_train_rand_pool_path=args.data_config.mind_1st_train_rand_pool_path,
                mind_1st_max_chunk_delta_t=args.data_config.mind_1st_max_chunk_delta_t,
                dl3dv_record_max_retries=args.data_config.dl3dv_record_max_retries,
                **common_ucpe_dataset_kwargs,
            )
        elif args.data_config.data_source == "ospv1_ospv2_dl3dv_mixed_feature":
            train_dataset = build_ospv1_ospv2_dl3dv_ucpe_dataset(
                osp_istock_feature_root=args.data_config.osp_istock_feature_root,
                osp_istock_valid_chunk_indices_json=args.data_config.osp_istock_valid_chunk_indices_json,
                osp_istock_train_rand_pool_path=args.data_config.osp_istock_train_rand_pool_path,
                osp_istock_train_i2v_pool_path=args.data_config.osp_istock_train_i2v_pool_path,
                osp_istock_max_chunk_delta_t=args.data_config.osp_istock_max_chunk_delta_t,
                osp_istock_v2_feature_root=args.data_config.osp_istock_v2_feature_root,
                osp_istock_v2_valid_chunk_indices_json=args.data_config.osp_istock_v2_valid_chunk_indices_json,
                osp_istock_v2_valid_rand_pool_path=args.data_config.osp_istock_v2_valid_rand_pool_path,
                osp_istock_v2_max_chunk_delta_t=args.data_config.osp_istock_v2_max_chunk_delta_t,
                osp_istock_v2_intrinsics_contract=args.data_config.osp_istock_v2_intrinsics_contract,
                dl3dv_feature_root=args.data_config.dl3dv_feature_root,
                dl3dv_camera_json_root=args.data_config.dl3dv_camera_json_root,
                dl3dv_valid_chunk_indices_json=args.data_config.dl3dv_valid_chunk_indices_json,
                dl3dv_max_chunk_delta_t=args.data_config.dl3dv_max_chunk_delta_t,
                dl3dv_record_max_retries=args.data_config.dl3dv_record_max_retries,
                **common_ucpe_dataset_kwargs,
            )
        elif args.data_config.data_source == "ospv1_ospv2_mixed_feature":
            train_dataset = build_ospv1_ospv2_ucpe_dataset(
                osp_istock_feature_root=args.data_config.osp_istock_feature_root,
                osp_istock_valid_chunk_indices_json=args.data_config.osp_istock_valid_chunk_indices_json,
                osp_istock_train_rand_pool_path=args.data_config.osp_istock_train_rand_pool_path,
                osp_istock_train_i2v_pool_path=args.data_config.osp_istock_train_i2v_pool_path,
                osp_istock_max_chunk_delta_t=args.data_config.osp_istock_max_chunk_delta_t,
                osp_istock_v2_feature_root=args.data_config.osp_istock_v2_feature_root,
                osp_istock_v2_valid_chunk_indices_json=args.data_config.osp_istock_v2_valid_chunk_indices_json,
                osp_istock_v2_valid_rand_pool_path=args.data_config.osp_istock_v2_valid_rand_pool_path,
                osp_istock_v2_max_chunk_delta_t=args.data_config.osp_istock_v2_max_chunk_delta_t,
                osp_istock_v2_intrinsics_contract=args.data_config.osp_istock_v2_intrinsics_contract,
                **common_ucpe_dataset_kwargs,
            )
        else:
            raise ValueError(f"Unsupported UCPE data_source: {args.data_config.data_source}")
        dataset_kwargs = None
    elif args.data_config.use_stage1_dataset:
        dataset_kwargs = {
            "feature_folders": args.data_config.instance_data_root,
            "single_res": args.data_config.single_res,
            "single_height": args.data_config.single_height,
            "single_width": args.data_config.single_width,
            "return_prompt_raw": False,
            "require_i2v_latents": (
                args.data_config.require_i2v_latents
                or args.training_config.random_drop_first_chunk_i2v_ratio > 0
            ),
            "return_all_vae_latent": False,
            "history_sizes": args.training_config.history_sizes,
            "memory_size": args.training_config.memory_size,
            "is_keep_x0": True,
            "force_rebuild": args.data_config.force_rebuild,
            "seed": args.seed,
        }
    else:
        raise NotImplementedError
        dataset_kwargs = {
            "json_files": args.data_config.instance_data_root,
            "video_folders": args.data_config.instance_video_root,
            "force_rebuild": args.data_config.force_rebuild,
            "stride": args.data_config.stride,
            "resolution": args.data_config.resolution,
            "single_res": args.data_config.single_res,
            "single_length": args.data_config.single_length,
            "single_num_frame": args.data_config.single_num_frame,
            "single_height": args.data_config.single_height,
            "single_width": args.data_config.single_width,
            "multi_res": args.data_config.multi_res,
            "id_token": args.data_config.id_token,
        }

    if args.data_config.use_ucpe_random_chunk_dataset:
        if not isinstance(train_dataset, LagerNVSMultiDomainDataset):
            raise TypeError(
                "The 3D-representation dataloader must be LagerNVSMultiDomainDataset; "
                f"got {type(train_dataset).__name__}. Legacy integer sampling is disabled."
            )
        if args.data_config.memory_backend == MEMORY_BACKEND_IDENTITY:
            if not args.data_config.identity_memory_root:
                raise ValueError(
                    "memory_backend=identity_precomputed requires data_config.identity_memory_root"
                )
            from helios.identity_memory.attach import attach_identity_memory

            stamped = attach_identity_memory(
                train_dataset,
                args.data_config.identity_memory_root,
                slots=int(args.data_config.identity_memory_slots),
                load_mask=bool(args.data_config.identity_use_memory_mask),
                secondary_root=args.data_config.identity_memory_secondary_root,
                secondary_ratio=float(args.data_config.identity_memory_secondary_ratio),
                primary_age_weights=args.data_config.identity_memory_primary_age_weights,
                secondary_age_weights=args.data_config.identity_memory_secondary_age_weights,
            )
            accelerator.print(
                "identity memory attached to "
                f"{stamped} datasets at primary={args.data_config.identity_memory_root} "
                f"secondary={args.data_config.identity_memory_secondary_root} "
                f"secondary_ratio={args.data_config.identity_memory_secondary_ratio}"
            )
        global_batch_size = args.training_config.train_batch_size * accelerator.num_processes
        lagernvs_sampling_mode = str(args.data_config.lagernvs_sampling_mode)
        if lagernvs_sampling_mode == FIXED_1_3_SAMPLING_MODE:
            if args.data_config.lagernvs_steps_per_epoch is None:
                required_cycles = max(
                    math.ceil(train_dataset.dataset_sizes["dl3dv"] / global_batch_size),
                    math.ceil(train_dataset.dataset_sizes["osp"] / (3 * global_batch_size)),
                )
                lagernvs_steps_per_epoch = 4 * required_cycles
            else:
                lagernvs_steps_per_epoch = int(args.data_config.lagernvs_steps_per_epoch)
        elif lagernvs_sampling_mode == NATURAL_SAMPLING_MODE:
            lagernvs_steps_per_epoch = (
                None
                if args.data_config.lagernvs_steps_per_epoch is None
                else int(args.data_config.lagernvs_steps_per_epoch)
            )
        elif lagernvs_sampling_mode == DL3DV_ONLY_SAMPLING_MODE:
            lagernvs_steps_per_epoch = (
                None
                if args.data_config.lagernvs_steps_per_epoch is None
                else int(args.data_config.lagernvs_steps_per_epoch)
            )
        elif lagernvs_sampling_mode == FIXED_1_3_1_SAMPLING_MODE:
            if tuple(train_dataset.dataset_sizes) != THREE_DOMAIN_NAMES:
                raise ValueError(
                    f"fixed_1_3_1 requires ordered domains {THREE_DOMAIN_NAMES}, "
                    f"got {tuple(train_dataset.dataset_sizes)}"
                )
            if args.data_config.lagernvs_steps_per_epoch is None:
                required_cycles = max(
                    math.ceil(
                        train_dataset.dataset_sizes[domain]
                        / (THREE_DOMAIN_STEPS_PER_CYCLE[domain] * global_batch_size)
                    )
                    for domain in THREE_DOMAIN_NAMES
                )
                lagernvs_steps_per_epoch = (
                    sum(THREE_DOMAIN_STEPS_PER_CYCLE.values()) * required_cycles
                )
            else:
                lagernvs_steps_per_epoch = int(args.data_config.lagernvs_steps_per_epoch)
        elif lagernvs_sampling_mode == FIXED_2_6_1_1_SAMPLING_MODE:
            if tuple(train_dataset.dataset_sizes) != FOUR_DOMAIN_NAMES:
                raise ValueError(
                    f"fixed_2_6_1_1 requires ordered domains {FOUR_DOMAIN_NAMES}, "
                    f"got {tuple(train_dataset.dataset_sizes)}"
                )
            if args.data_config.lagernvs_steps_per_epoch is None:
                required_cycles = max(
                    math.ceil(
                        train_dataset.dataset_sizes[domain]
                        / (FOUR_DOMAIN_STEPS_PER_CYCLE[domain] * global_batch_size)
                    )
                    for domain in FOUR_DOMAIN_NAMES
                )
                lagernvs_steps_per_epoch = (
                    sum(FOUR_DOMAIN_STEPS_PER_CYCLE.values()) * required_cycles
                )
            else:
                lagernvs_steps_per_epoch = int(args.data_config.lagernvs_steps_per_epoch)
        else:
            raise ValueError(
                "Unsupported LagerNVS sampling mode: "
                f"{args.data_config.lagernvs_sampling_mode!r}"
            )
        sampler = LagerNVSDistributedBatchSampler(
            train_dataset.dataset_sizes,
            steps_per_epoch=lagernvs_steps_per_epoch,
            batch_size_per_rank=args.training_config.train_batch_size,
            num_replicas=accelerator.num_processes,
            rank=accelerator.process_index,
            seed=args.seed,
            sampling_mode=lagernvs_sampling_mode,
        )
        lagernvs_steps_per_epoch = sampler.schedule.steps_per_epoch
        if lagernvs_steps_per_epoch % args.training_config.gradient_accumulation_steps:
            raise ValueError(
                "LagerNVS steps_per_epoch must be divisible by gradient accumulation "
                "so domain decks, history modes, optimizer steps, and resume stay aligned"
            )
        # Iterator construction draws a worker/base seed even with zero workers.
        # Keep that draw off the training RNG so checkpoint restore cannot shift
        # the synchronized history-mode or diffusion-noise streams.
        lagernvs_loader_generator = torch.Generator(device="cpu")
        lagernvs_loader_generator.manual_seed(
            int(args.seed) + int(accelerator.process_index) + 0x4C4F4144
        )
        train_dataloader = StatefulDataLoader(
            train_dataset,
            batch_sampler=sampler,
            pin_memory=args.data_config.pin_memory,
            prefetch_factor=args.data_config.prefetch_factor if args.data_config.prefetch_factor > 0 else None,
            persistent_workers=args.data_config.persistent_workers,
            num_workers=args.data_config.dataloader_num_workers,
            generator=lagernvs_loader_generator,
        )
    else:
        train_dataset = BucketedFeatureDataset(**dataset_kwargs)

        sampler = BucketedSampler(
            train_dataset,
            batch_size=args.training_config.train_batch_size,
            drop_last=True,  # TODO need to be true now
            shuffle=args.data_config.use_shuffle,
            seed=args.seed,
            dataset_sampling_ratios=dataset_sampling_ratios,
            num_sp_groups=accelerator.num_processes // 1,
            sp_world_size=1,
            global_rank=accelerator.process_index,
        )

        train_dataloader = StatefulDataLoader(
            train_dataset,
            batch_sampler=sampler,
            pin_memory=args.data_config.pin_memory,
            prefetch_factor=args.data_config.prefetch_factor if args.data_config.prefetch_factor > 0 else None,
            persistent_workers=args.data_config.persistent_workers,
            collate_fn=collate_fn,
            num_workers=args.data_config.dataloader_num_workers,
        )

    if args.model_config.load_dcp:
        if args.model_config.load_dcp_path is not None:
            dcp_dir = os.path.join(args.model_config.load_dcp_path, "distributed_checkpoint")
        else:
            dcp_dir = os.path.join(args.model_config.load_model_path, "distributed_checkpoint")
        states = {
            "dataloader": train_dataloader,
        }
        dcp.load(states, checkpoint_id=dcp_dir)
        print(f"load dcp from {dcp_dir} successfully!")

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.training_config.gradient_accumulation_steps)
    if args.training_config.max_train_steps is None:
        args.training_config.max_train_steps = args.training_config.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    if use_deepspeed_scheduler:
        from accelerate.utils import DummyScheduler

        lr_scheduler = DummyScheduler(
            name=args.training_config.lr_scheduler,
            optimizer=optimizer,
            total_num_steps=args.training_config.max_train_steps * accelerator.num_processes,
            num_warmup_steps=args.training_config.lr_warmup_steps * accelerator.num_processes,
        )
    else:
        lr_scheduler = get_scheduler(
            args.training_config.lr_scheduler,
            optimizer=optimizer,
            num_warmup_steps=args.training_config.lr_warmup_steps * accelerator.num_processes,
            num_training_steps=args.training_config.max_train_steps * accelerator.num_processes,
            num_cycles=args.training_config.lr_num_cycles,
            power=args.training_config.lr_power,
        )

    # Custom checkpoints store portable LoRA/UCPE weights, not DeepSpeed shards.
    # Load them before prepare so the fresh Adam moments copy the resumed weights.
    portable_resume_path = None
    resume_checkpoint = _resolve_resume_checkpoint(args)
    if (
        resume_checkpoint is not None
        and args.training_config.save_checkpoints_custom
        and not _has_deepspeed_engine_checkpoint(resume_checkpoint)
    ):
        if not use_transformer_lora:
            raise RuntimeError("Portable resume requires the Helios LoRA adapter")
        _load_portable_lora_and_partial(args, transformer, resume_checkpoint)
        validate_frozen_repencoder_resume(transformer, str(resume_checkpoint))
        portable_resume_path = str(resume_checkpoint)
        accelerator.print(
            "[portable-resume] loaded LoRA and UCPE partial from "
            f"{portable_resume_path} before optimizer initialization"
        )

    # Prepare everything with our `accelerator`.
    accelerator.wait_for_everyone()
    if accelerator.state.deepspeed_plugin is not None:
        accelerator.state.deepspeed_plugin.deepspeed_config["train_micro_batch_size_per_gpu"] = (
            args.training_config.train_batch_size
        )
    transformer, optimizer, lr_scheduler = accelerator.prepare(transformer, optimizer, lr_scheduler)

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.training_config.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.training_config.max_train_steps = args.training_config.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.training_config.num_train_epochs = math.ceil(
        args.training_config.max_train_steps / num_update_steps_per_epoch
    )

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        tracker_name = args.report_to.tracker_name or "wanvideo-train"
        wandb_name = args.report_to.wandb_name or "custom-wandb-run-name"
        accelerator.init_trackers(
            tracker_name,
            config=OmegaConf.to_container(args, resolve=True),
            init_kwargs={"wandb": {"name": wandb_name}},
        )

    # Train!
    total_batch_size = (
        args.training_config.train_batch_size
        * accelerator.num_processes
        * args.training_config.gradient_accumulation_steps
    )
    num_trainable_parameters = sum(param.numel() for model in params_to_optimize for param in model["params"])

    accelerator.print("***** Running training *****")
    accelerator.print(f"  Num generator trainable parameters = {num_trainable_parameters}")
    accelerator.print(f"  Num examples = {len(train_dataset)}")
    if args.data_config.use_ucpe_random_chunk_dataset:
        accelerator.print(
            "[lagernvs-dataset-layout] "
            + json.dumps(
                {
                    "contract": sampler.sampling_mode,
                    "domain_sizes": train_dataset.dataset_sizes,
                    "sampler": sampler.audit_record(completed_steps=0),
                    "total": len(train_dataset),
                },
                sort_keys=True,
            )
        )
    accelerator.print(f"  Num batches each epoch = {len(train_dataloader)}")
    accelerator.print(f"  Num Epochs = {args.training_config.num_train_epochs}")
    accelerator.print(f"  Instantaneous batch size per device = {args.training_config.train_batch_size}")
    accelerator.print(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    accelerator.print(f"  Gradient Accumulation steps = {args.training_config.gradient_accumulation_steps}")
    accelerator.print(f"  Total optimization steps = {args.training_config.max_train_steps}")
    global_step = 0
    first_epoch = 0

    ema_transformer = None

    # Potentially load in the weights and states from a previous save
    if args.training_config.resume_from_checkpoint:
        if args.training_config.resume_from_checkpoint != "latest":
            resume_path = args.training_config.resume_from_checkpoint
            if os.path.isabs(resume_path):
                path = resume_path
            else:
                path = os.path.join(args.output_dir, resume_path)
        else:
            # Get the mos recent checkpoint
            dirs = os.listdir(args.output_dir)
            dirs = [
                d
                for d in dirs
                if d.startswith("checkpoint-")
                and d.removeprefix("checkpoint-").isdigit()
                and os.path.isdir(os.path.join(args.output_dir, d))
            ]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = os.path.join(args.output_dir, dirs[-1]) if len(dirs) > 0 else None

        if path is None or not os.path.exists(path):
            accelerator.print(
                f"Checkpoint '{args.training_config.resume_from_checkpoint}' does not exist. Starting a new training run."
            )
            args.training_config.resume_from_checkpoint = None
            initial_global_step = 0
        else:
            global_step = int(os.path.basename(path).split("-")[1])
            initial_global_step = global_step
            first_epoch = global_step // num_update_steps_per_epoch
            if portable_resume_path:
                if os.path.abspath(path) != os.path.abspath(portable_resume_path):
                    raise RuntimeError(
                        f"Portable resume path changed from {portable_resume_path} to {path}"
                    )
                accelerator.print(
                    "[portable-resume] restoring dataloader from "
                    f"{path}; optimizer moments start at zero"
                )
                if os.environ.get("HELIOS_PORTABLE_RESUME_SKIP_DATALOADER") == "1":
                    accelerator.print(
                        "[portable-resume] dataloader state skipped; "
                        "an 8-GPU sampler cannot be restored on a different world size"
                    )
                else:
                    restore_stateful_dataloader(path)
                resumed_lr = _fast_forward_resume_lr(
                    accelerator,
                    lr_scheduler,
                    global_step,
                    int(args.training_config.lr_warmup_steps),
                    float(args.training_config.learning_rate),
                )
                accelerator.print(f"[portable-resume] step={global_step} lr={resumed_lr}")
            else:
                accelerator.print(f"Resuming from checkpoint {path}")
                accelerator.load_state(path, load_kwargs={"weights_only": False})

            if args.training_config.use_ema:
                transformer_cpu.load_state_dict(unwrap_model(transformer).state_dict())
                ema_transformer = create_ema_final(
                    accelerator=accelerator,
                    args=args,
                    transformer_cpu=transformer_cpu,
                    model_cls=model_cls,
                    ds_config=ds_config,
                    transformer_lora_config=transformer_lora_config,
                    resume_checkpoint_path=os.path.join(path, "model_ema"),
                    transformer_additional_kwargs=transformer_additional_kwargs,
                )
                accelerator.wait_for_everyone()

                transformer_cpu = None
                del transformer_cpu
    else:
        initial_global_step = 0

    if args.model_config.load_checkpoints_custom:
        accelerator.print(
            "[warmstart-resume-audit] "
            + json.dumps(
                {
                    "portable_warmstart": args.model_config.load_model_path,
                    "resumed_same_run_checkpoint": (
                        str(path) if initial_global_step > 0 else None
                    ),
                    "initial_global_step": initial_global_step,
                    "precedence": (
                        "same_run_checkpoint_over_portable_warmstart"
                        if initial_global_step > 0
                        else "portable_warmstart_new_optimizer"
                    ),
                },
                sort_keys=True,
            )
        )

    progress_bar = tqdm(
        range(0, args.training_config.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    # initial ema
    if ema_transformer is None and args.training_config.use_ema:
        transformer.to("cpu", non_blocking=False)

        transformer_cpu.load_state_dict(unwrap_model(transformer).state_dict())
        ema_transformer = create_ema_final(
            accelerator=accelerator,
            args=args,
            transformer_cpu=transformer_cpu,
            model_cls=model_cls,
            ds_config=ds_config,
            transformer_lora_config=transformer_lora_config,
            update_after_step=args.training_config.ema_start_step,
        )
        accelerator.wait_for_everyone()

        transformer_cpu = None
        del transformer_cpu

        transformer.to(accelerator.device, non_blocking=False)

    # initial recycle noise
    recycle_vars = None
    if args.training_config.use_error_recycling:
        from types import SimpleNamespace

        num_grids = args.training_config.num_grids

        recycle_vars = SimpleNamespace()
        recycle_vars.recycle_inferece_timesteps, recycle_vars.recycle_sigmas = get_timesteps(
            num_inference_steps=num_grids, denoising_strength=1, shift=1.0
        )

        resolutions = set()
        for t, h, w in sampler.buckets.keys():
            base_h = h // 8
            base_w = w // 8
            resolutions.add((base_h, base_w))
            if args.training_config.is_enable_stage2:
                resolutions.add((base_h // 2, base_w // 2))
                resolutions.add((base_h // 4, base_w // 4))

        recycle_vars.latent_error_buffer = {
            resolution: {i: [] for i in range(num_grids)} for resolution in resolutions
        }
        recycle_vars.y_error_buffer = {resolution: {i: [] for i in range(num_grids)} for resolution in resolutions}

    def safe_item(value):
        return value.item() if hasattr(value, "item") else value

    accelerator.wait_for_everyone()

    prof = None
    if args.training_config.profile_out_dir is not None:
        prof = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            schedule=torch.profiler.schedule(skip_first=2, wait=1, warmup=1, active=2, repeat=1),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(args.training_config.profile_out_dir),
            profile_memory=True,
            with_stack=True,
            record_shapes=True,
        )

    if (
        args.validation_config.validation_prompts is not None
        and args.validation_config.first_step_valid
        and initial_global_step == 0
        and global_step == 0
    ):
        accelerator.print("[validation] Running native validation at global_step=0 before the first optimizer step")
        vae, text_encoder = run_native_training_validation(
            args=args,
            accelerator=accelerator,
            transformer=transformer,
            unwrap_model=unwrap_model,
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            vae=vae,
            noise_scheduler=noise_scheduler,
            weight_dtype=weight_dtype,
            global_step=0,
        )
        if args.data_config.use_stage1_dataset:
            if vae is not None:
                vae.to("cpu", non_blocking=True)
            if text_encoder is not None:
                text_encoder.to("cpu", non_blocking=True)
            free_memory()

        # Persist an explicit, fully resumable checkpoint at the exact model
        # state that produced validation step 0.  This intentionally uses the
        # same DCP + Accelerate/DeepSpeed save path as periodic checkpoints;
        # every rank writes its local shards before publishing its completion
        # marker for the node-local S3 archiver.
        if args.training_config.checkpoint_at_step_zero:
            save_path = os.path.join(args.output_dir, "checkpoint-0")
            dcp.save(
                {"dataloader": train_dataloader},
                checkpoint_id=os.path.join(save_path, "distributed_checkpoint"),
            )
            free_memory()

            if accelerator.is_main_process or accelerator.distributed_type == DistributedType.DEEPSPEED:
                if args.training_config.save_checkpoints_custom:
                    if accelerator.is_main_process:
                        save_model_checkpoint(
                            transformer=transformer,
                            args=args,
                            save_path=save_path,
                            weight_dtype=weight_dtype,
                            unwrap_model_fn=unwrap_model,
                            get_peft_model_state_dict_fn=get_helios_peft_model_state_dict,
                            collate_lora_metadata_fn=_collate_lora_metadata,
                            save_extra_components_fn=save_joint_extra_components,
                            pipeline_class=HeliosPipeline,
                            norm_layer_prefixes=NORM_LAYER_PREFIXES,
                        )
                else:
                    accelerator.save_state(save_path)
                accelerator.print(f"Saved initial state to {save_path}")

            if args.training_config.use_ema and ema_transformer is not None:
                ema_transformer.save_pretrained(
                    args,
                    os.path.join(save_path, "model_ema"),
                    args.model_config.transformer_model_name_or_path,
                    lora_config=transformer_lora_config,
                    transformer_additional_kwargs=transformer_additional_kwargs,
                )

            accelerator.wait_for_everyone()
            Path(save_path, f".rank-{accelerator.process_index}.complete").touch()
            accelerator.wait_for_everyone()

    if (
        dl3dv_validation_enabled(args)
        and args.validation_config.first_step_valid
        and initial_global_step == 0
        and global_step == 0
    ):
        accelerator.print("[validation] DL3DV memory validation at global_step=0")
        run_dl3dv_memory_validation(
            args=args,
            accelerator=accelerator,
            transformer=transformer,
            unwrap_model=unwrap_model,
            tokenizer=tokenizer,
            noise_scheduler=noise_scheduler,
            weight_dtype=weight_dtype,
            global_step=0,
        )

    # HELIOS_STEP_LOG: JSONL of every step's scalar logs (and per-rank losses under eval_only).
    # data_wait_*_s is the time a rank waited for its batch; step_s is the whole iteration on rank 0.
    # HELIOS_REPEAT_FIRST_BATCH=1 reuses one batch, so step_s is compute only.
    step_log_path = os.environ.get("HELIOS_STEP_LOG")
    repeat_first_batch = os.environ.get("HELIOS_REPEAT_FIRST_BATCH") == "1"
    eval_rank_losses = None
    iteration_end = time.perf_counter()
    for epoch in range(first_epoch, args.training_config.num_train_epochs):
        transformer.train()
        if args.model_config.repencoder_enabled:
            unwrap_model(transformer).repencoder_memory.eval()
        sampler.set_epoch(epoch)
        _set_epoch_on_dataset(train_dataset, epoch)

        batches = _repeat_first_batch(train_dataloader) if repeat_first_batch else train_dataloader
        for step, batch in enumerate(batches):
            data_wait_s = time.perf_counter() - iteration_end
            identity_memory_source_id = None
            identity_memory_age_bucket = None
            if (
                args.data_config.use_ucpe_random_chunk_dataset
                and args.data_config.memory_backend == MEMORY_BACKEND_IDENTITY
            ):
                # The full batch is deliberately released before the optimizer
                # step finishes.  Retain only these tiny audit tensors for the
                # per-step source/age distribution log below.
                identity_memory_source_id = batch["identity_memory_source_id"].to(
                    accelerator.device
                )
                identity_memory_age_bucket = batch["identity_memory_age_bucket"].to(
                    accelerator.device
                )
            models_to_accumulate = [transformer]

            with torch.no_grad():
                latent_window_size = args.training_config.latent_window_size[0]

                # Get data samples
                history_latents = None
                target_latents = None
                x0_latents = None
                model_input = None
                prompt_raws = None
                prompt_embeds = None
                indices_hidden_states = None
                indices_latents_history_short = None
                indices_latents_history_mid = None
                indices_latents_history_long = None
                latents_history_short = None
                latents_history_mid = None
                latents_history_long = None
                helios_history_tail_latents = None
                lagernvs_history_mode = None
                lagernvs_source_latents = None
                lagernvs_source_c2w_metric = None
                lagernvs_target_c2w_metric = None
                lagernvs_near_zero_baseline_m = None
                identity_memory4 = None
                identity_mask4 = None
                identity_memory9 = None
                identity_mask9 = None
                latents_memory_add = None
                camera_attention_kwargs = None
                lagernvs_history_mode = None

                if args.data_config.use_stage1_dataset:
                    # Prepare prompt embeds
                    prompt_key = "context" if args.data_config.use_ucpe_random_chunk_dataset else "prompt_embeds"
                    target_key = "input_latents" if args.data_config.use_ucpe_random_chunk_dataset else "target_latents"
                    prompt_embeds = batch[prompt_key].to(accelerator.device)

                    # Prepare stage1 clean data
                    target_latents = batch[target_key].to(accelerator.device)
                    x0_latents = batch["x0_latents"].to(accelerator.device)
                    i2v_image_latents = batch.get("i2v_image_latents")
                    i2v_fake_image_latents = batch.get("i2v_fake_image_latents")
                    i2v_target_latents = batch.get("i2v_target_latents")
                    if args.data_config.use_ucpe_random_chunk_dataset:
                        # The dataloader returns clean source9 + metric cameras and the
                        # untouched [mid2,recent1] Helios tail.  RepEncoder still owns
                        # memory4 unless memory_backend is identity_precomputed.
                        helios_history_tail_latents = batch["helios_history_tail_latents"].to(
                            device=accelerator.device,
                            dtype=weight_dtype,
                            non_blocking=True,
                        )
                        expected_tail_shape = (
                            target_latents.shape[0],
                            target_latents.shape[1],
                            3,
                            target_latents.shape[3],
                            target_latents.shape[4],
                        )
                        if tuple(helios_history_tail_latents.shape) != expected_tail_shape:
                            raise ValueError(
                                "Helios LagerNVS history tail must be [B,C,3,H,W] (mid2+recent1); "
                                f"expected {expected_tail_shape}, got {tuple(helios_history_tail_latents.shape)}"
                            )
                        # Physical batch and gradient accumulation are both 1,
                        # so every optimizer step draws exactly one synchronized
                        # t2v/v2v/full mode shared by all distributed ranks.
                        lagernvs_history_mode = sample_synchronized_history_mode(
                            accelerator,
                            args.training_config,
                        )
                        if lagernvs_history_mode == "none":
                            lagernvs_source_latents = batch["lagernvs_source_latents"].to(
                                device=accelerator.device,
                                dtype=weight_dtype,
                                non_blocking=True,
                            )
                            lagernvs_source_c2w_metric = batch["lagernvs_source_c2w_metric"].to(
                                device=accelerator.device,
                                dtype=torch.float32,
                                non_blocking=True,
                            )
                            lagernvs_target_c2w_metric = batch["lagernvs_target_c2w_metric"].to(
                                device=accelerator.device,
                                dtype=torch.float32,
                                non_blocking=True,
                            )
                            near_zero_values = batch["lagernvs_near_zero_baseline_m"].float()
                            if not torch.all(near_zero_values == near_zero_values[0]):
                                raise RuntimeError(
                                    "A training batch mixed OSP and DL3DV camera epsilon contracts; "
                                    "the 1:3 sampler must keep every batch domain-homogeneous"
                                )
                            lagernvs_near_zero_baseline_m = float(near_zero_values[0].item())
                            if args.data_config.memory_backend == MEMORY_BACKEND_IDENTITY:
                                if "identity_memory4" not in batch:
                                    raise RuntimeError(
                                        "identity_precomputed batch is missing identity_memory4"
                                    )
                                identity_memory4 = batch["identity_memory4"].to(
                                    device=accelerator.device,
                                    dtype=weight_dtype,
                                    non_blocking=True,
                                )
                                if (
                                    args.data_config.identity_use_memory_mask
                                    or int(args.data_config.identity_memory_slots) == 9
                                ):
                                    missing_identity = [
                                        key
                                        for key in ("identity_mask4", "identity_memory9", "identity_mask9")
                                        if key not in batch
                                    ]
                                    if missing_identity:
                                        raise RuntimeError(
                                            "identity_precomputed batch is missing "
                                            f"{missing_identity}; the inpaint cache is required"
                                        )
                                    identity_mask4 = batch["identity_mask4"].to(
                                        device=accelerator.device,
                                        dtype=weight_dtype,
                                        non_blocking=True,
                                    )
                                    identity_memory9 = batch["identity_memory9"].to(
                                        device=accelerator.device,
                                        dtype=weight_dtype,
                                        non_blocking=True,
                                    )
                                    identity_mask9 = batch["identity_mask9"].to(
                                        device=accelerator.device,
                                        dtype=weight_dtype,
                                        non_blocking=True,
                                    )
                    else:
                        history_latents = batch["history_latents"].to(accelerator.device)
                        (
                            model_input,  # torch.Size([2, 16, 9, 60, 104])
                            indices_hidden_states,  # torch.Size([2, 9])
                            indices_latents_history_short,  # torch.Size([2, 2])
                            indices_latents_history_mid,  # torch.Size([2, 2])
                            indices_latents_history_long,  # memory indices, torch.Size([B, memory_size])
                            latents_history_short,  # torch.Size([2, 16, 2, 60, 104])
                            latents_history_mid,  # torch.Size([2, 16, 2, 60, 104])
                            latents_history_long,  # memory latents, torch.Size([B, C, memory_size, H, W])
                        ) = prepare_stage1_clean_input_from_latents(
                            history_latents=history_latents,
                            target_latents=target_latents,
                            x0_latents=x0_latents,
                            latent_window_size=latent_window_size,
                            memory_size=args.training_config.memory_size,
                            history_sizes=args.training_config.history_sizes,
                            is_random_drop=args.training_config.is_random_drop,
                            i2v_image_latents=i2v_image_latents,
                            i2v_fake_image_latents=i2v_fake_image_latents,
                            i2v_target_latents=i2v_target_latents,
                            random_drop_i2v_ratio=args.training_config.random_drop_i2v_ratio,
                            random_drop_first_chunk_i2v_ratio=args.training_config.random_drop_first_chunk_i2v_ratio,
                            random_drop_v2v_ratio=args.training_config.random_drop_v2v_ratio,
                            random_drop_t2v_ratio=args.training_config.random_drop_t2v_ratio,
                            image_noise_sigma_min=args.training_config.image_noise_sigma_min,
                            image_noise_sigma_max=args.training_config.image_noise_sigma_max,
                            video_noise_sigma_min=args.training_config.video_noise_sigma_min,
                            video_noise_sigma_max=args.training_config.video_noise_sigma_max,
                            is_keep_x0=True,
                            dtype=weight_dtype,
                            device=accelerator.device,
                        )
                    if args.data_config.use_ucpe_random_chunk_dataset:
                        expected_latent_shape = (
                            latent_window_size,
                            args.data_config.single_height // 8,
                            args.data_config.single_width // 8,
                        )
                        if tuple(target_latents.shape[-3:]) != expected_latent_shape:
                            raise ValueError(
                                "UCPE random-chunk latent shape mismatch: "
                                f"expected {expected_latent_shape}, got {tuple(target_latents.shape[-3:])}"
                            )
                        camera_control_panshot = {
                            "pose": batch["pose"].to(
                                device=accelerator.device,
                                dtype=torch.float32,
                                non_blocking=True,
                            ),
                            "x_fov": batch["x_fov"].to(
                                device=accelerator.device,
                                dtype=torch.float32,
                                non_blocking=True,
                            ),
                            "xi": batch["xi"].to(
                                device=accelerator.device,
                                dtype=torch.float32,
                                non_blocking=True,
                            ),
                        }
                        camera_attention_kwargs = build_ucpe_attention_kwargs_for_chunk(
                            transformer=unwrap_model(transformer),
                            camera_control_panshot=camera_control_panshot,
                            height=args.data_config.single_height,
                            width=args.data_config.single_width,
                            num_latent_frames_per_chunk=latent_window_size,
                            chunk_index=0,
                            vae_scale_factor_temporal=4,
                            restart_each_chunk=False,
                            translation_scale=args.model_config.camera_translation_scale,
                            pose_is_chunk_aligned=True,
                        )
                        if camera_attention_kwargs is None:
                            raise RuntimeError(
                                "UCPE camera attention kwargs were not built for a camera training batch"
                            )
                        camera_inputs = camera_attention_kwargs["camera_control_ucpe_input"]
                        viewmats = camera_inputs["viewmats"]
                        cam_emb = camera_inputs.get("cam_emb")
                        camera_attn = unwrap_model(transformer).blocks[0].cam_self_attn
                        expected_camera_tokens = (
                            latent_window_size * camera_attn.patches_y * camera_attn.patches_x
                        )
                        if viewmats.dtype != torch.float32:
                            raise TypeError(f"UCPE viewmats must be float32, got {viewmats.dtype}")
                        if viewmats.shape[:2] != (target_latents.shape[0], expected_camera_tokens):
                            raise ValueError(
                                "UCPE viewmats batch/token mismatch: "
                                f"expected {(target_latents.shape[0], expected_camera_tokens)}, "
                                f"got {tuple(viewmats.shape[:2])}"
                            )
                        if cam_emb is None or cam_emb.dtype != torch.float32:
                            raise TypeError(
                                "relray_absmap UCPE cam_emb must be present in float32, "
                                f"got {None if cam_emb is None else cam_emb.dtype}"
                            )
                        if cam_emb.shape[:2] != (target_latents.shape[0], expected_camera_tokens):
                            raise ValueError(
                                "UCPE cam_emb batch/token mismatch: "
                                f"expected {(target_latents.shape[0], expected_camera_tokens)}, "
                                f"got {tuple(cam_emb.shape[:2])}"
                            )
                        if camera_control_panshot["pose"].dtype != torch.float32:
                            raise TypeError(
                                "UCPE camera pose must be float32, "
                                f"got {camera_control_panshot['pose'].dtype}"
                            )
                        if global_step < 5:
                            feature_paths = [str(value) for value in batch["feature_path"]]
                            expected_feature_prefix = os.environ.get("UCPE_EXPECT_FEATURE_PATH_PREFIX", "")
                            if expected_feature_prefix:
                                unexpected_feature_paths = [
                                    path for path in feature_paths if not path.startswith(expected_feature_prefix)
                                ]
                                if unexpected_feature_paths:
                                    raise RuntimeError(
                                        "UCPE feature I/O contract mismatch: "
                                        f"expected_prefix={expected_feature_prefix} "
                                        f"unexpected={unexpected_feature_paths[:4]}"
                                    )
                            data_io_backend = "s3_native" if expected_feature_prefix == "s3://" else "unconstrained"
                            accelerator.print(
                                "[ucpe-data-audit] "
                                + json.dumps(
                                    {
                                        "cam_emb_dtype": str(cam_emb.dtype).removeprefix("torch."),
                                        "cam_emb_shape": list(cam_emb.shape),
                                        "context_dtype": str(prompt_embeds.dtype).removeprefix("torch."),
                                        "context_shape": list(prompt_embeds.shape),
                                        "data_io_backend": data_io_backend,
                                        "dataset_sources": [str(value) for value in batch["dataset_source"]],
                                        "feature_path": feature_paths[0],
                                        "feature_paths": feature_paths,
                                        "intrinsics_contracts": [
                                            str(value) for value in batch["camera_intrinsics_contract"]
                                        ],
                                        "intrinsics_scales": batch["camera_intrinsics_scale"].tolist(),
                                        "k_norm_first": batch["camera_K_norm_first"].tolist(),
                                        "k_norm_raw_first": batch["camera_K_norm_raw_first"].tolist(),
                                        "reverse_x_fov": batch["reverse_clip_x_fov"].tolist(),
                                        "first_chunk_i2v": [
                                            bool(value) for value in batch["is_first_chunk_i2v"].tolist()
                                        ],
                                        "history_mode": lagernvs_history_mode,
                                        "input_dtype": str(target_latents.dtype).removeprefix("torch."),
                                        "input_shape": list(target_latents.shape),
                                        "history_tail_shape": list(helios_history_tail_latents.shape),
                                        "lagernvs_source_shape": (
                                            list(lagernvs_source_latents.shape)
                                            if lagernvs_source_latents is not None
                                            else None
                                        ),
                                        "pose_dtype": str(camera_control_panshot["pose"].dtype).removeprefix(
                                            "torch."
                                        ),
                                        "pose_shape": list(camera_control_panshot["pose"].shape),
                                        "step": global_step + 1,
                                        "target_chunk_indices": batch["target_chunk_index"].tolist(),
                                        "x_fov": batch["x_fov"].tolist(),
                                        "viewmats_dtype": str(viewmats.dtype).removeprefix("torch."),
                                        "viewmats_shape": list(viewmats.shape),
                                    },
                                    sort_keys=True,
                                )
                            )
                    history_latents = None
                    i2v_image_latents = None
                    i2v_fake_image_latents = None
                    i2v_target_latents = None
                    del history_latents
                    del i2v_image_latents
                    del i2v_fake_image_latents
                    del i2v_target_latents
                else:
                    raise NotImplementedError

                batch = None
                del batch

                if args.training_config.offload or args.data_config.use_stage1_dataset:
                    if vae is not None:
                        vae.to("cpu", non_blocking=True)
                    if text_encoder is not None:
                        text_encoder.to("cpu", non_blocking=True)
                    free_memory()

                # Set NULL Text
                if prompt_embeds is not None:
                    dropout_mask = (
                        torch.rand(prompt_embeds.shape[0], device=prompt_embeds.device)
                        < args.data_config.caption_dropout_p
                    )
                    prompt_embeds[dropout_mask] = 0

                # To device
                if not args.data_config.use_ucpe_random_chunk_dataset:
                    model_input = model_input.to(device=accelerator.device, dtype=weight_dtype, non_blocking=True)
                    indices_hidden_states = indices_hidden_states.to(accelerator.device, non_blocking=True)
                    indices_latents_history_short = indices_latents_history_short.to(
                        accelerator.device, non_blocking=True
                    )
                    indices_latents_history_mid = indices_latents_history_mid.to(accelerator.device, non_blocking=True)
                    indices_latents_history_long = indices_latents_history_long.to(
                        accelerator.device, non_blocking=True
                    )
                    latents_history_short = latents_history_short.to(
                        device=accelerator.device, dtype=weight_dtype, non_blocking=True
                    )
                    latents_history_mid = latents_history_mid.to(
                        device=accelerator.device, dtype=weight_dtype, non_blocking=True
                    )
                    latents_history_long = latents_history_long.to(
                        device=accelerator.device, dtype=weight_dtype, non_blocking=True
                    )
                if prompt_embeds is not None:
                    prompt_embeds = prompt_embeds.to(accelerator.device, non_blocking=True)

                # Prepare final data for training
                use_clean_input = False
                if args.data_config.use_ucpe_random_chunk_dataset:
                    # Deferred into accelerator.accumulate so the LagerNVS full
                    # branch remains connected to the unchanged Helios loss.
                    noisy_model_input_list = None
                    sigmas_list = None
                    timesteps_list = None
                    targets_list = None
                else:
                    (
                        noisy_model_input_list,
                        sigmas_list,
                        timesteps_list,
                        targets_list,
                        latents_history_short,
                        latents_history_mid,
                        latents_history_long,
                        use_clean_input,
                    ) = prepare_stage1_noise_input(
                        args=args,
                        model_input=model_input,
                        noise_scheduler=noise_scheduler_copy,
                        recycle_vars=recycle_vars,
                        latents_history_short=latents_history_short,
                        latents_history_mid=latents_history_mid,
                        latents_history_long=latents_history_long,
                        latent_window_size=latent_window_size,
                        is_keep_x0=True,
                        saturation_audit_step=None,
                    )

            with accelerator.accumulate(models_to_accumulate):
                # Predict the noise residual
                if True:
                    if args.data_config.use_ucpe_random_chunk_dataset:
                        model_input = target_latents.to(
                            device=accelerator.device,
                            dtype=weight_dtype,
                            non_blocking=True,
                        )
                        prepared_x0_latents = x0_latents.to(
                            device=accelerator.device,
                            dtype=weight_dtype,
                            non_blocking=True,
                        )
                        if lagernvs_history_mode == "none":
                            expected_source_shape = (
                                model_input.shape[0],
                                model_input.shape[1],
                                9,
                                model_input.shape[3],
                                model_input.shape[4],
                            )
                            if tuple(lagernvs_source_latents.shape) != expected_source_shape:
                                raise ValueError(
                                    "LagerNVS source latents must be [B,C,9,H,W]; "
                                    f"expected {expected_source_shape}, got {tuple(lagernvs_source_latents.shape)}"
                                )
                            clean_source_snapshot = (
                                lagernvs_source_latents.detach().clone() if global_step < 5 else None
                            )
                            memory_backend = str(args.data_config.memory_backend)
                            repencoder_memory4 = None
                            if memory_backend == MEMORY_BACKEND_REPENCODER:
                                frozen_repencoder = unwrap_model(transformer).repencoder_memory
                                frozen_repencoder.eval()
                                with torch.no_grad():
                                    repencoder_memory4 = frozen_repencoder(
                                        source_latents=lagernvs_source_latents.permute(0, 2, 1, 3, 4).contiguous(),
                                        source_c2w_metric=lagernvs_source_c2w_metric,
                                        target_c2w_metric=lagernvs_target_c2w_metric,
                                        near_zero_baseline_m=lagernvs_near_zero_baseline_m,
                                    )
                            elif memory_backend != MEMORY_BACKEND_IDENTITY:
                                raise ValueError(f"unknown memory_backend {memory_backend!r}")
                            memory_frames = int(args.training_config.memory_size)
                            if memory_frames not in (4, 9):
                                raise ValueError(
                                    f"training_config.memory_size must be 4 or 9, got {memory_frames}"
                                )
                            if memory_frames == 9:
                                if identity_memory9 is None:
                                    raise RuntimeError(
                                        "memory_size=9 requires identity_memory9 from the inpaint cache"
                                    )
                                predicted_memory4 = identity_memory9
                            else:
                                predicted_memory4 = resolve_predicted_memory4(
                                    memory_backend=memory_backend,
                                    identity_memory4=identity_memory4,
                                    repencoder_memory4=repencoder_memory4,
                                )
                            expected_memory_shape = (
                                model_input.shape[0],
                                model_input.shape[1],
                                memory_frames,
                                model_input.shape[3],
                                model_input.shape[4],
                            )
                            if tuple(predicted_memory4.shape) != expected_memory_shape:
                                raise ValueError(
                                    "Long-term memory must be [B,C,memory_size,H,W]; "
                                    f"expected {expected_memory_shape}, got {tuple(predicted_memory4.shape)}"
                                )
                            predicted_memory4 = predicted_memory4.detach().to(dtype=weight_dtype)
                        elif lagernvs_history_mode in {"t2v", "v2v"}:
                            # These two retained start/video branches deliberately
                            # skip LagerNVS.  Their forced drop transform below
                            # leaves t2v empty and v2v as x0 + recent[-1].
                            memory_frames = int(args.training_config.memory_size)
                            predicted_memory4 = model_input.new_zeros(
                                model_input.shape[0],
                                model_input.shape[1],
                                memory_frames,
                                model_input.shape[3],
                                model_input.shape[4],
                            )
                            clean_source_snapshot = None
                        else:
                            raise RuntimeError(f"Unknown synchronized history mode {lagernvs_history_mode!r}")

                        complete_history_latents = torch.cat(
                            [predicted_memory4, helios_history_tail_latents],
                            dim=2,
                        )
                        ucpe_clean_inputs = build_helios_random_chunk_training_inputs(
                            input_latents=model_input,
                            history_latents=complete_history_latents,
                            x0_latents=prepared_x0_latents,
                            num_latent_frames_per_chunk=latent_window_size,
                            memory_size=args.training_config.memory_size,
                            history_sizes=tuple(args.training_config.history_sizes),
                            is_keep_x0=True,
                            is_random_drop=False,
                            random_drop_i2v_ratio=0.0,
                            random_drop_v2v_ratio=0.0,
                            random_drop_t2v_ratio=0.0,
                            dtype=weight_dtype,
                            device=accelerator.device,
                            forced_drop_mode=lagernvs_history_mode,
                        )
                        if ucpe_clean_inputs["applied_drop_mode"] != lagernvs_history_mode:
                            raise RuntimeError(
                                "Synchronized Helios history branch was not applied exactly: "
                                f"requested={lagernvs_history_mode} "
                                f"applied={ucpe_clean_inputs['applied_drop_mode']}"
                            )
                        model_input = ucpe_clean_inputs["input_latents"]
                        indices_hidden_states = ucpe_clean_inputs["indices_hidden_states"]
                        indices_latents_history_short = ucpe_clean_inputs["indices_latents_history_short"]
                        indices_latents_history_mid = ucpe_clean_inputs["indices_latents_history_mid"]
                        indices_latents_history_long = ucpe_clean_inputs["indices_latents_history_long"]
                        latents_history_short = ucpe_clean_inputs["latents_history_short"]
                        latents_history_mid = ucpe_clean_inputs["latents_history_mid"]
                        latents_history_long = ucpe_clean_inputs["latents_history_long"]
                        memory_frames = int(args.training_config.memory_size)
                        use_mask_channel = bool(args.model_config.use_memory_mask_channel)
                        inject_mode = str(args.model_config.memory_inject_mode)
                        if use_mask_channel:
                            if lagernvs_history_mode in {"t2v", "v2v"}:
                                mask = latents_history_long.new_zeros(
                                    latents_history_long.shape[0],
                                    1,
                                    latents_history_long.shape[2],
                                    latents_history_long.shape[3],
                                    latents_history_long.shape[4],
                                )
                            else:
                                mask = identity_mask9 if memory_frames == 9 else identity_mask4
                                if mask is None:
                                    raise RuntimeError(
                                        "use_memory_mask_channel requires identity_mask4 or identity_mask9"
                                    )
                                mask = mask.to(
                                    device=latents_history_long.device,
                                    dtype=latents_history_long.dtype,
                                )
                            if tuple(mask.shape[2:]) != tuple(latents_history_long.shape[2:]):
                                raise ValueError(
                                    "memory mask does not match latents_history_long: "
                                    f"mask={tuple(mask.shape)} memory={tuple(latents_history_long.shape)}"
                                )
                            latents_history_long = torch.cat([latents_history_long, mask], dim=1)
                        if inject_mode in {"add", "add_only"}:
                            add_shape = (
                                latents_history_long.shape[0],
                                17,
                                9,
                                latents_history_long.shape[-2],
                                latents_history_long.shape[-1],
                            )
                            if lagernvs_history_mode in {"t2v", "v2v"}:
                                latents_memory_add = latents_history_long.new_zeros(add_shape)
                            else:
                                if identity_memory9 is None or identity_mask9 is None:
                                    raise RuntimeError(
                                        "memory_inject_mode add requires identity_memory9 and identity_mask9"
                                    )
                                mem9 = identity_memory9.to(
                                    device=latents_history_long.device,
                                    dtype=latents_history_long.dtype,
                                )
                                mask9 = identity_mask9.to(
                                    device=latents_history_long.device,
                                    dtype=latents_history_long.dtype,
                                )
                                latents_memory_add = torch.cat([mem9 * mask9, mask9], dim=1)
                                if tuple(latents_memory_add.shape) != add_shape:
                                    raise ValueError(
                                        f"latents_memory_add must be {add_shape}, "
                                        f"got {tuple(latents_memory_add.shape)}"
                                    )
                        elif inject_mode != "concat":
                            raise ValueError(
                                "memory_inject_mode must be concat, add, or add_only, "
                                f"got {inject_mode!r}"
                            )

                        (
                            noisy_model_input_list,
                            sigmas_list,
                            timesteps_list,
                            targets_list,
                            latents_history_short,
                            latents_history_mid,
                            latents_history_long,
                            use_clean_input,
                        ) = prepare_stage1_noise_input(
                            args=args,
                            model_input=model_input,
                            noise_scheduler=noise_scheduler_copy,
                            recycle_vars=recycle_vars,
                            latents_history_short=latents_history_short,
                            latents_history_mid=latents_history_mid,
                            latents_history_long=latents_history_long,
                            latent_window_size=latent_window_size,
                            is_keep_x0=True,
                            saturation_audit_step=global_step + 1 if global_step < 5 else None,
                        )
                        if clean_source_snapshot is not None and not torch.equal(
                            clean_source_snapshot,
                            lagernvs_source_latents,
                        ):
                            raise RuntimeError(
                                "History corruption/saturation mutated clean LagerNVS source inputs"
                            )

                    assert len(noisy_model_input_list) == len(sigmas_list) == len(timesteps_list) == len(targets_list)
                    logs = _flow_loss(
                        args=args,
                        accelerator=accelerator,
                        lr_scheduler=lr_scheduler,
                        transformer=transformer,
                        prompt_embeds=prompt_embeds,
                        prompt_attention_masks=None,
                        noisy_model_input_list=noisy_model_input_list,
                        sigmas_list=sigmas_list,
                        timesteps_list=timesteps_list,
                        targets_list=targets_list,
                        indices_hidden_states=indices_hidden_states,
                        indices_latents_history_short=indices_latents_history_short,
                        indices_latents_history_mid=indices_latents_history_mid,
                        indices_latents_history_long=indices_latents_history_long,
                        latents_history_short=latents_history_short,
                        latents_history_mid=latents_history_mid,
                        latents_history_long=latents_history_long,
                        latents_memory_add=latents_memory_add,
                        recycle_vars=recycle_vars,
                        global_step=global_step,
                        noise_scheduler_copy=noise_scheduler_copy,
                        use_clean_input=use_clean_input,
                        attention_kwargs=camera_attention_kwargs,
                    )
                    if args.data_config.use_ucpe_random_chunk_dataset:
                        logs["history_mode_id"] = _HISTORY_MODE_TO_ID[lagernvs_history_mode]
                        logs["lagernvs_full_branch"] = int(lagernvs_history_mode == "none")
                        if (
                            lagernvs_history_mode == "none"
                            and args.data_config.memory_backend == MEMORY_BACKEND_REPENCODER
                            and not repencoder_frozen_gradient_audit_validated
                            and getattr(unwrap_model(transformer), "repencoder_memory", None) is not None
                        ):
                            unexpected_gradients = [
                                name for name, parameter in unwrap_model(transformer).repencoder_memory.named_parameters()
                                if parameter.grad is not None
                            ]
                            if unexpected_gradients:
                                raise RuntimeError(
                                    "Frozen RepEncoder received gradients on the full branch: "
                                    f"{unexpected_gradients[:8]}"
                                )
                            repencoder_frozen_gradient_audit_validated = True
                            accelerator.print(
                                "[repencoder-frozen-gradient-audit] "
                                + json.dumps(
                                    {"gradient_tensor_count": 0, "step": global_step + 1, "trainable_parameter_count": 0},
                                    sort_keys=True,
                                )
                            )
                    if logs.get("deepspeed_step_deferred"):
                        accelerator.deepspeed_engine_wrapped.engine.step()
                    if args.training_config.eval_only:
                        rank_losses = accelerator.gather(
                            torch.tensor([float(logs["loss"])], device=accelerator.device)
                        ).float().cpu()
                        logs["eval_loss_mean"] = float(rank_losses.mean().item())
                        eval_rank_losses = [float(value) for value in rank_losses.tolist()]
                        optimizer.zero_grad(set_to_none=True)
                    else:
                        optimizer.step()
                        lr_scheduler.step()
                        optimizer.zero_grad(set_to_none=True)

                batch = None
                model_input = None
                prompt_embeds = None
                indices_hidden_states = None
                indices_latents_history_short = None
                indices_latents_history_mid = None
                indices_latents_history_long = None
                latents_history_short = None
                latents_history_mid = None
                latents_history_long = None
                del batch
                del model_input
                del prompt_embeds
                del indices_hidden_states
                del indices_latents_history_short
                del indices_latents_history_mid
                del indices_latents_history_long
                del latents_history_short
                del latents_history_mid
                del latents_history_long
                del camera_attention_kwargs
                free_memory()

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                if args.training_config.use_ema and ema_transformer is not None:
                    ema_transformer.step(transformer.parameters())

                progress_bar.update(1)
                global_step += 1

                if global_step % args.training_config.checkpointing_steps == 0:
                    save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")

                    # Checkpoint cleanup must finish before any rank starts
                    # writing the new DCP directory. With node-local storage,
                    # only the ranks on each node share that path. One rank per
                    # node performs deletion and all ranks synchronize around
                    # it.  Only numeric resumable checkpoints participate;
                    # portable checkpoint-N-final exports are never deleted by
                    # this rolling limit.
                    if args.training_config.checkpoints_total_limit is not None:
                        accelerator.wait_for_everyone()
                        if accelerator.is_local_main_process:
                            checkpoint_pattern = re.compile(r"^checkpoint-(\d+)$")
                            checkpoints = []
                            for entry in os.listdir(args.output_dir):
                                match = checkpoint_pattern.fullmatch(entry)
                                if match is not None:
                                    checkpoints.append((int(match.group(1)), entry))
                            checkpoints.sort()
                            num_to_remove = max(
                                0,
                                len(checkpoints)
                                - int(args.training_config.checkpoints_total_limit)
                                + 1,
                            )
                            removing_checkpoints = [
                                entry for _, entry in checkpoints[:num_to_remove]
                            ]
                            if removing_checkpoints:
                                logger.info(
                                    "%d checkpoints already exist, removing %d checkpoints",
                                    len(checkpoints),
                                    len(removing_checkpoints),
                                )
                                accelerator.print(
                                    f"removing checkpoints: {', '.join(removing_checkpoints)}"
                                )
                                for removing_checkpoint in removing_checkpoints:
                                    shutil.rmtree(
                                        os.path.join(args.output_dir, removing_checkpoint)
                                    )
                        accelerator.wait_for_everyone()

                    states = {
                        "dataloader": train_dataloader,
                    }
                    dcp_dir = os.path.join(save_path, "distributed_checkpoint")
                    dcp.save(states, checkpoint_id=dcp_dir)
                    states = None
                    del states
                    free_memory()

                    if accelerator.is_main_process or accelerator.distributed_type == DistributedType.DEEPSPEED:
                        if args.training_config.save_checkpoints_custom:
                            if accelerator.is_main_process:
                                save_model_checkpoint(
                                    transformer=transformer,
                                    args=args,
                                    save_path=save_path,
                                    weight_dtype=weight_dtype,
                                    unwrap_model_fn=unwrap_model,
                                    get_peft_model_state_dict_fn=get_helios_peft_model_state_dict,
                                    collate_lora_metadata_fn=_collate_lora_metadata,
                                    save_extra_components_fn=save_joint_extra_components,
                                    pipeline_class=HeliosPipeline,
                                    norm_layer_prefixes=NORM_LAYER_PREFIXES,
                                )
                        else:
                            accelerator.save_state(save_path)
                        accelerator.print(f"Saved state to {save_path}")

                    if args.training_config.use_ema and ema_transformer is not None:
                        ema_transformer.save_pretrained(
                            args,
                            os.path.join(save_path, "model_ema"),
                            args.model_config.transformer_model_name_or_path,
                            lora_config=transformer_lora_config,
                            transformer_additional_kwargs=transformer_additional_kwargs,
                        )

                    # Mark a checkpoint complete per rank only after every rank has
                    # finished writing, so each node launcher can safely archive
                    # its local DeepSpeed/DCP shards before publishing a node marker.
                    accelerator.wait_for_everyone()
                    Path(save_path, f".rank-{accelerator.process_index}.complete").touch()
                    accelerator.wait_for_everyone()

                if (
                    args.validation_config.validation_prompts is not None
                    and args.validation_config.validation_steps > 0
                    and global_step > 0
                    and global_step % args.validation_config.validation_steps == 0
                ):
                    if (
                        args.training_config.use_ema_validation
                        and args.training_config.use_ema
                        and ema_transformer is not None
                        and global_step >= args.training_config.ema_start_step
                    ):
                        accelerator.print("Starting EMA store and copy_to...")
                        ema_transformer.store(transformer.parameters())
                        ema_state_dict = gather_zero3ema(accelerator, ema_transformer)
                        transformer.load_state_dict({"module." + k: v for k, v in ema_state_dict.items()})
                        accelerator.print("EMA store and copy_to completed")
                        ema_state_dict = None
                        del ema_state_dict

                    free_memory()
                    vae, text_encoder = run_native_training_validation(
                        args=args,
                        accelerator=accelerator,
                        transformer=transformer,
                        unwrap_model=unwrap_model,
                        tokenizer=tokenizer,
                        text_encoder=text_encoder,
                        vae=vae,
                        noise_scheduler=noise_scheduler,
                        weight_dtype=weight_dtype,
                        global_step=global_step,
                    )

                    if (
                        args.training_config.use_ema_validation
                        and args.training_config.use_ema
                        and ema_transformer is not None
                        and global_step >= args.training_config.ema_start_step
                    ):
                        accelerator.wait_for_everyone()
                        ema_transformer.restore(transformer.parameters())

                if (
                    dl3dv_validation_enabled(args)
                    and args.validation_config.validation_steps > 0
                    and global_step > 0
                    and global_step % args.validation_config.validation_steps == 0
                ):
                    free_memory()
                    run_dl3dv_memory_validation(
                        args=args,
                        accelerator=accelerator,
                        transformer=transformer,
                        unwrap_model=unwrap_model,
                        tokenizer=tokenizer,
                        noise_scheduler=noise_scheduler,
                        weight_dtype=weight_dtype,
                        global_step=global_step,
                    )

            if args.data_config.use_stage1_dataset:
                if vae is not None:
                    vae.to("cpu", non_blocking=True)
                if text_encoder is not None:
                    text_encoder.to("cpu", non_blocking=True)
                free_memory()

            if args.training_config.offload:
                if vae is not None:
                    vae.to(accelerator.device, non_blocking=True)
                if text_encoder is not None:
                    text_encoder.to(accelerator.device, non_blocking=True)

            if prof is not None:
                prof.step()

            waits = accelerator.gather(torch.tensor([data_wait_s], device=accelerator.device, dtype=torch.float32))
            logs["data_wait_max_s"] = float(waits.max().item())
            logs["data_wait_mean_s"] = float(waits.mean().item())
            if (
                args.data_config.use_ucpe_random_chunk_dataset
                and args.data_config.memory_backend == MEMORY_BACKEND_IDENTITY
            ):
                if identity_memory_source_id is None or identity_memory_age_bucket is None:
                    raise RuntimeError("identity memory audit tensors were not captured")
                source_ids = accelerator.gather(identity_memory_source_id)
                age_buckets = accelerator.gather(identity_memory_age_bucket)
                logs["identity_secondary_fraction"] = float(
                    source_ids.float().mean().item()
                )
                logs["identity_age_natural_fraction"] = float(
                    (age_buckets == -1).float().mean().item()
                )
                for bucket, label in enumerate(("1", "2", "3_5", "6_plus")):
                    logs[f"identity_age_{label}_fraction"] = float(
                        (age_buckets == bucket).float().mean().item()
                    )
            logs["step_s"] = float(time.perf_counter() - iteration_end)
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)
            if step_log_path and accelerator.is_main_process:
                record = {"step": global_step, **{k: v for k, v in logs.items() if isinstance(v, (int, float, str))}}
                if args.training_config.eval_only:
                    record["rank_losses"] = eval_rank_losses
                with open(step_log_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")

            if global_step >= args.training_config.max_train_steps:
                break

            logs = None
            del logs
            free_memory()
            iteration_end = time.perf_counter()

    if prof is not None:
        prof.stop()
        print(f"Profiler stopped. Check results in: {args.training_config.profile_out_dir}")

    if args.training_config.eval_only:
        accelerator.wait_for_everyone()
        accelerator.end_training()
        return

    # Save the lora layers
    accelerator.wait_for_everyone()
    save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}-final")
    # Every node needs the directory so its local ranks can publish completion
    # markers even though only global rank zero writes the portable weights.
    Path(save_path).mkdir(parents=True, exist_ok=True)
    if args.training_config.use_ema and ema_transformer is not None:
        ema_transformer.save_pretrained(
            args,
            os.path.join(save_path, "model_ema"),
            args.model_config.transformer_model_name_or_path,
            lora_config=transformer_lora_config,
            transformer_additional_kwargs=transformer_additional_kwargs,
        )
    if accelerator.is_main_process:
        modules_to_save = {}
        model_to_save = unwrap_model(transformer)
        original_dtype = next(model_to_save.parameters()).dtype
        if (
            args.model_config.bnb_quantization_config_path is None
            and not args.model_config.repencoder_enabled
        ):
            if args.training_config.upcast_before_saving:
                model_to_save.to(torch.float32)
            else:
                model_to_save.to(weight_dtype)
        if use_transformer_lora:
            transformer_lora_layers = get_helios_peft_model_state_dict(model_to_save)
            if args.model_config.train_norm_layers:
                transformer_norm_layers = {
                    f"transformer.{name}": param
                    for name, param in model_to_save.named_parameters()
                    if any(k in name for k in NORM_LAYER_PREFIXES)
                }
                transformer_lora_layers = {
                    **transformer_lora_layers,
                    **transformer_norm_layers,
                }
            modules_to_save["transformer"] = model_to_save

            HeliosPipeline.save_lora_weights(
                save_directory=save_path,
                transformer_lora_layers=transformer_lora_layers,
                **_collate_lora_metadata(modules_to_save),
            )
        save_joint_extra_components(args, model=model_to_save, output_dir=save_path)
        if not args.model_config.repencoder_enabled:
            model_to_save.to(original_dtype)

        if args.training_config.use_ema and ema_transformer is not None:
            ema_state_dict = gather_zero3ema(accelerator, ema_transformer)
            transformer.load_state_dict(ema_state_dict)

        # Run a final round of validation.
        # Setting `vae`, `unet`, and `controlnet` to None to load automatically from `args.output_dir`.
        if (
            args.validation_config.validation_prompts is not None
            and args.validation_config.run_final_validation
        ):
            with torch.no_grad():
                if vae is None:
                    vae = AutoencoderKLWan.from_pretrained(
                        args.model_config.pretrained_model_name_or_path,
                        subfolder="vae",
                        revision=args.model_config.revision,
                        variant=args.model_config.variant,
                        torch_dtype=torch.float32,
                        device_map=accelerator.device,
                    )
                    if args.model_config.enable_slicing:
                        vae.enable_slicing()
                    if args.model_config.enable_tiling:
                        vae.enable_tiling()

                if text_encoder is None:
                    text_encoder = UMT5EncoderModel.from_pretrained(
                        args.model_config.pretrained_model_name_or_path,
                        subfolder="text_encoder",
                        revision=args.model_config.revision,
                        variant=args.model_config.variant,
                        dtype=weight_dtype,
                        device_map=accelerator.device,
                    )

                if args.data_config.use_stage1_dataset:
                    vae.to(accelerator.device, non_blocking=True)
                    text_encoder.to(accelerator.device, non_blocking=True)

                pipe = HeliosPipeline.from_pretrained(
                    args.model_config.pretrained_model_name_or_path,
                    vae=vae,
                    transformer=unwrap_model(transformer),
                    tokenizer=tokenizer,
                    text_encoder=text_encoder,
                    scheduler=noise_scheduler,
                    revision=args.model_config.revision,
                    variant=args.model_config.variant,
                    torch_dtype=weight_dtype,
                )
                validation_repencoder_memory_provider = build_validation_repencoder_provider(
                    args,
                    transformer,
                    unwrap_model,
                )

                all_videos = []
                all_prompts = []
                all_visualization_files = []
                phase_name = "final_step_validation"
                validation_images = args.validation_config.validation_images
                validation_camera_control = build_validation_camera_control(args, accelerator.device)
                if validation_images is not None:
                    assert len(validation_images) == len(args.validation_config.validation_prompts), (
                        "validation_images must match validation_prompts length"
                    )
                for validation_idx, validation_prompt in enumerate(args.validation_config.validation_prompts):
                    pipeline_args = {
                        "prompt": args.data_config.id_token + validation_prompt,
                        "negative_prompt": VALIDATION_NEGATIVE_PROMPT,
                        "guidance_scale": args.validation_config.validation_guidance_scale,
                        "num_frames": args.validation_config.validation_max_num_frames,
                        "height": args.validation_config.validation_height,
                        "width": args.validation_config.validation_width,
                        "num_inference_steps": args.validation_config.num_inference_steps,
                        # For Stage 1
                        "history_sizes": args.training_config.history_sizes,
                        "memory_size": args.training_config.memory_size,
                        "latent_window_size": args.validation_config.validation_latent_window_size[0],
                        "use_dynamic_shifting": args.validation_config.use_dynamic_shifting,
                        "time_shift_type": args.validation_config.time_shift_type,
                        "is_keep_x0": True,
                        "use_kv_cache": args.validation_config.use_kv_cache,
                        "use_zero_init": False,
                        "zero_steps": 1,
                        # For Stage 2
                        "is_enable_stage2": args.training_config.is_enable_stage2,
                        "stage2_num_stages": args.training_config.stage2_num_stages,
                        "stage2_num_inference_steps_list": args.validation_config.stage2_simulated_inference_steps,
                        "vae_decode_type": args.training_config.vae_decode_type,
                        # For Stage 3
                        "use_dmd": args.training_config.is_train_dmd,
                        "is_amplify_first_chunk": args.training_config.is_amplify_first_chunk,
                        "lager_memory_provider": validation_repencoder_memory_provider,
                    }
                    if validation_images is not None:
                        validation_image = validation_images[validation_idx]
                        if validation_image:
                            pipeline_args["image"] = load_image(validation_image).resize(
                                (args.validation_config.validation_width, args.validation_config.validation_height)
                            )
                            pipeline_args["image_noise_sigma_min"] = (
                                args.validation_config.validation_image_noise_sigma_min
                            )
                            pipeline_args["image_noise_sigma_max"] = (
                                args.validation_config.validation_image_noise_sigma_max
                            )
                    if validation_camera_control is not None:
                        pipeline_args.update(
                            {
                                "camera_control_panshot": validation_camera_control,
                                "camera_restart_each_chunk": (
                                    args.validation_config.validation_camera_restart_each_chunk
                                ),
                                "camera_translation_scale": (
                                    args.validation_config.validation_camera_translation_scale
                                ),
                            }
                        )
                    videos, prompt, visualization_files = log_validation(
                        pipe=pipe,
                        args=args,
                        accelerator=accelerator,
                        pipeline_args=pipeline_args,
                        visualization_output_dir=os.path.join(
                            args.output_dir,
                            "results",
                            phase_name,
                            f"global_step{global_step}",
                            f"prompt_{validation_idx:02d}_lagernvs_memory",
                        ),
                    )

                    all_videos.extend(videos)
                    all_prompts.extend([prompt] * len(videos))
                    all_visualization_files.extend(visualization_files)

                saved_video_files = save_validation_videos(
                    all_videos,
                    all_prompts,
                    args.output_dir,
                    phase_name,
                    global_step,
                    fps=args.validation_config.validation_fps,
                )

                for tracker in accelerator.trackers:
                    if tracker.name == "wandb":
                        video_logs = []

                        for i, (video, prompt) in enumerate(zip(all_videos, all_prompts)):
                            filename = saved_video_files[i]
                            video_logs.append(wandb.Video(filename, caption=f"{i}: {prompt}", format="mp4"))

                        tracker.log({phase_name: video_logs}, step=global_step)
                        overview_files = [
                            path for path in all_visualization_files if path.name == "overview.png"
                        ]
                        if overview_files:
                            tracker.log(
                                {
                                    f"{phase_name}_lagernvs_memory": [
                                        wandb.Image(str(path), caption=str(path.parent.name))
                                        for path in overview_files
                                    ]
                                },
                                step=global_step,
                            )

    # Make the portable final checkpoint visible to the same node-local archive
    # contract as periodic resumable checkpoints.  Without these markers the
    # exit-time archiver silently skips checkpoint-N-final on every node.
    accelerator.wait_for_everyone()
    Path(save_path, f".rank-{accelerator.process_index}.complete").touch()
    accelerator.wait_for_everyone()
    accelerator.end_training()


def save_validation_videos(videos, prompts, output_dir, phase_name, global_step, fps=30):
    if not videos:
        return []

    video_dir = os.path.join(output_dir, "results", phase_name, f"global_step{global_step}")
    os.makedirs(video_dir, exist_ok=True)

    saved_files = []
    for i, (video, prompt) in enumerate(zip(videos, prompts)):
        safe_prompt = prompt[:25].replace(" ", "_").replace("/", "_")
        filename = os.path.join(video_dir, f"video_{i}_{safe_prompt}.mp4")
        export_to_video(video, filename, fps=fps)
        saved_files.append(filename)
    return saved_files


def run_native_training_validation(
    *,
    args,
    accelerator,
    transformer,
    unwrap_model,
    tokenizer,
    text_encoder,
    vae,
    noise_scheduler,
    weight_dtype,
    global_step,
):
    """Run the existing Helios native validation body at an exact global step."""
    was_training = transformer.training
    accelerator.wait_for_everyone()
    transformer.eval()
    try:
        if accelerator.is_main_process:
            with torch.no_grad():
                if vae is None:
                    vae = AutoencoderKLWan.from_pretrained(
                        args.model_config.pretrained_model_name_or_path,
                        subfolder="vae",
                        revision=args.model_config.revision,
                        variant=args.model_config.variant,
                        torch_dtype=torch.float32,
                        device_map=accelerator.device,
                    )
                    if args.model_config.enable_slicing:
                        vae.enable_slicing()
                    if args.model_config.enable_tiling:
                        vae.enable_tiling()

                if text_encoder is None:
                    text_encoder = UMT5EncoderModel.from_pretrained(
                        args.model_config.pretrained_model_name_or_path,
                        subfolder="text_encoder",
                        revision=args.model_config.revision,
                        variant=args.model_config.variant,
                        dtype=weight_dtype,
                        device_map=accelerator.device,
                    )

                if args.data_config.use_stage1_dataset or args.training_config.offload:
                    vae.to(accelerator.device, non_blocking=True)
                    text_encoder.to(accelerator.device, non_blocking=True)

                pipe = HeliosPipeline.from_pretrained(
                    args.model_config.pretrained_model_name_or_path,
                    vae=vae,
                    transformer=unwrap_model(transformer),
                    tokenizer=tokenizer,
                    text_encoder=text_encoder,
                    scheduler=noise_scheduler,
                    revision=args.model_config.revision,
                    variant=args.model_config.variant,
                    torch_dtype=weight_dtype,
                )
                validation_repencoder_memory_provider = build_validation_repencoder_provider(
                    args,
                    transformer,
                    unwrap_model,
                )

                all_videos = []
                all_prompts = []
                all_visualization_files = []
                phase_name = "validation"
                validation_images = args.validation_config.validation_images
                validation_camera_control = build_validation_camera_control(args, accelerator.device)
                if validation_images is not None:
                    assert len(validation_images) == len(args.validation_config.validation_prompts), (
                        "validation_images must match validation_prompts length"
                    )
                for validation_idx, validation_prompt in enumerate(args.validation_config.validation_prompts):
                    pipeline_args = {
                        "prompt": args.data_config.id_token + validation_prompt,
                        "negative_prompt": VALIDATION_NEGATIVE_PROMPT,
                        "guidance_scale": args.validation_config.validation_guidance_scale,
                        "num_frames": args.validation_config.validation_max_num_frames,
                        "height": args.validation_config.validation_height,
                        "width": args.validation_config.validation_width,
                        "num_inference_steps": args.validation_config.num_inference_steps,
                        # For Stage 1
                        "history_sizes": args.training_config.history_sizes,
                        "memory_size": args.training_config.memory_size,
                        "latent_window_size": args.validation_config.validation_latent_window_size[0],
                        "use_dynamic_shifting": args.validation_config.use_dynamic_shifting,
                        "time_shift_type": args.validation_config.time_shift_type,
                        "is_keep_x0": True,
                        "use_kv_cache": args.validation_config.use_kv_cache,
                        "use_zero_init": False,
                        "zero_steps": 1,
                        # For Stage 2
                        "is_enable_stage2": args.training_config.is_enable_stage2,
                        "stage2_num_stages": args.training_config.stage2_num_stages,
                        "stage2_num_inference_steps_list": args.validation_config.stage2_simulated_inference_steps,
                        "vae_decode_type": args.training_config.vae_decode_type,
                        # For Stage 3
                        "use_dmd": args.training_config.is_train_dmd,
                        "is_amplify_first_chunk": args.training_config.is_amplify_first_chunk,
                        "lager_memory_provider": validation_repencoder_memory_provider,
                    }
                    if validation_images is not None:
                        validation_image = validation_images[validation_idx]
                        if validation_image:
                            pipeline_args["image"] = load_image(validation_image).resize(
                                (args.validation_config.validation_width, args.validation_config.validation_height)
                            )
                            pipeline_args["image_noise_sigma_min"] = (
                                args.validation_config.validation_image_noise_sigma_min
                            )
                            pipeline_args["image_noise_sigma_max"] = (
                                args.validation_config.validation_image_noise_sigma_max
                            )
                    if validation_camera_control is not None:
                        pipeline_args.update(
                            {
                                "camera_control_panshot": validation_camera_control,
                                "camera_restart_each_chunk": (
                                    args.validation_config.validation_camera_restart_each_chunk
                                ),
                                "camera_translation_scale": (
                                    args.validation_config.validation_camera_translation_scale
                                ),
                            }
                        )

                    videos, prompt, visualization_files = log_validation(
                        pipe=pipe,
                        args=args,
                        accelerator=accelerator,
                        pipeline_args=pipeline_args,
                        visualization_output_dir=os.path.join(
                            args.output_dir,
                            "results",
                            phase_name,
                            f"global_step{global_step}",
                            f"prompt_{validation_idx:02d}_lagernvs_memory",
                        ),
                    )

                    all_videos.extend(videos)
                    all_prompts.extend([prompt] * len(videos))
                    all_visualization_files.extend(visualization_files)

                saved_video_files = save_validation_videos(
                    all_videos,
                    all_prompts,
                    args.output_dir,
                    phase_name,
                    global_step,
                    fps=args.validation_config.validation_fps,
                )

                for tracker in accelerator.trackers:
                    if tracker.name == "wandb":
                        video_logs = []
                        for i, (video, prompt) in enumerate(zip(all_videos, all_prompts)):
                            filename = saved_video_files[i]
                            video_logs.append(wandb.Video(filename, caption=f"{i}: {prompt}", format="mp4"))
                        tracker.log({phase_name: video_logs}, step=global_step)
                        overview_files = [
                            path for path in all_visualization_files if path.name == "overview.png"
                        ]
                        if overview_files:
                            tracker.log(
                                {
                                    f"{phase_name}_lagernvs_memory": [
                                        wandb.Image(str(path), caption=str(path.parent.name))
                                        for path in overview_files
                                    ]
                                },
                                step=global_step,
                            )

                del pipe
                free_memory()
    finally:
        transformer.train(was_training)
        if args.model_config.repencoder_enabled:
            unwrap_model(transformer).repencoder_memory.eval()
        accelerator.wait_for_everyone()

    return vae, text_encoder


_DL3DV_VALIDATION_VIDEOS = None


class _ValidationMemoryAdapter:
    """Give a 16-channel provider the mask channel and zero residual the active model expects."""

    def __init__(self, inner, *, use_mask: bool, inject_mode: str):
        self.inner = inner
        self.use_mask = bool(use_mask)
        self.inject_mode = str(inject_mode)
        self.last_memory_add = None

    def render_memory(self, **kwargs):
        memory = self.inner.render_memory(**kwargs)
        if self.use_mask and memory.shape[1] == 16:
            observed = torch.ones(
                memory.shape[0],
                1,
                *memory.shape[2:],
                device=memory.device,
                dtype=memory.dtype,
            )
            memory = torch.cat([memory, observed], dim=1)
        if self.inject_mode in ("add", "add_only"):
            self.last_memory_add = memory.new_zeros(
                memory.shape[0], 17, 9, memory.shape[-2], memory.shape[-1]
            )
        return memory

    def finalize_generated_chunk(self, **kwargs):
        finalize = getattr(self.inner, "finalize_generated_chunk", None)
        if callable(finalize):
            finalize(**kwargs)

    def __getattr__(self, name):
        return getattr(self.inner, name)


def run_dl3dv_memory_validation(
    *,
    args,
    accelerator,
    transformer,
    unwrap_model,
    tokenizer,
    noise_scheduler,
    weight_dtype,
    global_step,
):
    """Generate held-out DL3DV videos once per memory mode; (video, mode) jobs are spread over ranks.

    Each rank writes ``<video>__<mode>.{mp4,png,json}`` under results/dl3dv_validation/global_step<N>;
    rank 0 then logs the per-mode mean PSNR of the chunks after the first one.
    """

    from helios.identity_memory.validation import (
        MEMORY_MODES,
        CachedIdentityMemoryProvider,
        GroundTruthHistoryProvider,
        load_validation_case,
        select_validation_videos,
    )

    global _DL3DV_VALIDATION_VIDEOS
    config = args.validation_config
    data = args.data_config
    chunks = int(config.dl3dv_validation_num_chunks)
    modes = [str(mode) for mode in config.dl3dv_validation_memory_modes]
    unknown = sorted(set(modes) - set(MEMORY_MODES))
    if unknown:
        raise ValueError(f"unknown dl3dv_validation_memory_modes {unknown}; choose from {MEMORY_MODES}")
    if _DL3DV_VALIDATION_VIDEOS is None:
        _DL3DV_VALIDATION_VIDEOS = list(config.dl3dv_validation_videos or select_validation_videos(
            data.dl3dv_split_json, data.dl3dv_feature_root, data.identity_memory_root,
            int(config.dl3dv_validation_num_videos), chunks,
        ))
        accelerator.print(f"[validation] DL3DV videos {_DL3DV_VALIDATION_VIDEOS} modes {modes}")
    jobs = [(video_id, mode) for video_id in _DL3DV_VALIDATION_VIDEOS for mode in modes]
    mine = jobs[accelerator.process_index :: accelerator.num_processes]
    out_dir = Path(args.output_dir, "results", "dl3dv_validation", f"global_step{global_step}")
    out_dir.mkdir(parents=True, exist_ok=True)

    was_training = transformer.training
    accelerator.wait_for_everyone()
    transformer.eval()
    started = time.perf_counter()
    try:
        if mine:
            with torch.no_grad():
                vae = AutoencoderKLWan.from_pretrained(
                    args.model_config.pretrained_model_name_or_path,
                    subfolder="vae",
                    revision=args.model_config.revision,
                    variant=args.model_config.variant,
                    torch_dtype=torch.float32,
                    device_map=accelerator.device,
                )
                if args.model_config.enable_slicing:
                    vae.enable_slicing()
                if args.model_config.enable_tiling:
                    vae.enable_tiling()
                text_encoder = UMT5EncoderModel.from_pretrained(
                    args.model_config.pretrained_model_name_or_path,
                    subfolder="text_encoder",
                    revision=args.model_config.revision,
                    variant=args.model_config.variant,
                    dtype=weight_dtype,
                    device_map=accelerator.device,
                )
                pipe = HeliosPipeline.from_pretrained(
                    args.model_config.pretrained_model_name_or_path,
                    vae=vae,
                    transformer=unwrap_model(transformer),
                    tokenizer=tokenizer,
                    text_encoder=text_encoder,
                    scheduler=copy.deepcopy(noise_scheduler),
                    revision=args.model_config.revision,
                    variant=args.model_config.variant,
                    torch_dtype=weight_dtype,
                ).to(accelerator.device)
                for video_id, mode in mine:
                    stem = f"{video_id[:16]}__{mode}"
                    try:
                        case = load_validation_case(data.dl3dv_feature_root, data.identity_memory_root, video_id, chunks)
                        if mode == "identity":
                            provider = CachedIdentityMemoryProvider(
                                data.identity_memory_root,
                                case,
                                slots=int(data.identity_memory_slots),
                                use_mask=bool(args.model_config.use_memory_mask_channel),
                                inject_mode=str(args.model_config.memory_inject_mode),
                            )
                        else:
                            provider = build_validation_repencoder_provider(args, transformer, unwrap_model)
                            if provider is None:
                                raise RuntimeError(f"memory mode {mode} needs model_config.repencoder_enabled")
                            if mode == "repencoder_gt":
                                provider = GroundTruthHistoryProvider(provider, case)
                            if (
                                args.model_config.use_memory_mask_channel
                                or args.model_config.memory_inject_mode in ("add", "add_only")
                            ):
                                provider = _ValidationMemoryAdapter(
                                    provider,
                                    use_mask=bool(args.model_config.use_memory_mask_channel),
                                    inject_mode=str(args.model_config.memory_inject_mode),
                                )
                        _dl3dv_validation_job(
                            pipe=pipe, vae=vae, args=args, accelerator=accelerator, case=case, mode=mode,
                            provider=provider, weight_dtype=weight_dtype, global_step=global_step,
                            out_dir=out_dir, stem=stem,
                        )
                    except Exception:  # noqa: BLE001 - a failed case must not stop training
                        message = traceback.format_exc()
                        print(f"[validation][error] {stem}\n{message}", flush=True)
                        (out_dir / f"{stem}.error.txt").write_text(message, encoding="utf-8")
                del pipe, text_encoder, vae
                free_memory()
    finally:
        transformer.train(was_training)
        if args.model_config.repencoder_enabled:
            unwrap_model(transformer).repencoder_memory.eval()
        accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        rows = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(out_dir.glob("*.json"))
                if path.name != "summary.json"]
        summary = {"global_step": int(global_step), "seconds": time.perf_counter() - started, "modes": {}}
        logs = {}
        for mode in modes:
            values = [row["psnr_after_first"] for row in rows if row["mode"] == mode]
            summary["modes"][mode] = {"videos": len(values), "psnr_after_first": float(np.mean(values)) if values else None}
            if values:
                logs[f"val_gen/{mode}_psnr"] = float(np.mean(values))
        summary["failed"] = sorted(path.name for path in out_dir.glob("*.error.txt"))
        logs["val_gen/seconds"] = float(summary["seconds"])
        logs["val_gen/failed"] = len(summary["failed"])
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        accelerator.print(f"[validation] DL3DV step {global_step}: {json.dumps(summary)}")
        if logs:
            accelerator.log(logs, step=global_step)
        for tracker in accelerator.trackers:
            if tracker.name == "wandb":
                tracker.log(
                    {"dl3dv_validation": [wandb.Video(str(path), caption=path.stem, format="mp4")
                                          for path in sorted(out_dir.glob("*.mp4"))]},
                    step=global_step,
                )


def _dl3dv_validation_job(*, pipe, vae, args, accelerator, case, mode, provider, weight_dtype, global_step, out_dir, stem):
    from PIL import Image

    from helios.identity_memory.preprocess_lib import decode_latents
    from helios.identity_memory.stream_depth import decode_chunk
    from helios.identity_memory.validation import (
        FRAMES_PER_CHUNK,
        LATENTS_PER_CHUNK,
        chunk_psnr,
        provider_memory4,
        psnr,
        write_metrics,
    )

    config = args.validation_config
    device = accelerator.device
    gt = np.concatenate([
        decode_chunk(vae, case.gt_latents[0, :, c * LATENTS_PER_CHUNK : (c + 1) * LATENTS_PER_CHUNK], device)
        for c in range(case.chunks)
    ])
    camera = {
        "pose": case.pose_local.to(device),
        "retrieval_pose": case.pose_global.to(device),
        "x_fov": torch.full((1,), case.x_fov, device=device, dtype=torch.float32),
        "xi": torch.zeros(1, device=device, dtype=torch.float32),
    }
    generator = torch.Generator(device=device).manual_seed(int(config.validation_seed))
    video = pipe(
        prompt_embeds=case.prompt_embeds.to(device=device, dtype=weight_dtype),
        negative_prompt=VALIDATION_NEGATIVE_PROMPT,
        guidance_scale=config.validation_guidance_scale,
        num_frames=case.chunks * FRAMES_PER_CHUNK,
        height=384,
        width=640,
        num_inference_steps=config.num_inference_steps,
        history_sizes=args.training_config.history_sizes,
        memory_size=args.training_config.memory_size,
        latent_window_size=config.validation_latent_window_size[0],
        use_dynamic_shifting=config.use_dynamic_shifting,
        time_shift_type=config.time_shift_type,
        is_keep_x0=True,
        use_kv_cache=config.use_kv_cache,
        use_zero_init=False,
        zero_steps=1,
        is_enable_stage2=args.training_config.is_enable_stage2,
        stage2_num_stages=args.training_config.stage2_num_stages,
        stage2_num_inference_steps_list=config.stage2_simulated_inference_steps,
        vae_decode_type=args.training_config.vae_decode_type,
        use_dmd=args.training_config.is_train_dmd,
        is_amplify_first_chunk=args.training_config.is_amplify_first_chunk,
        lager_memory_provider=provider,
        image=Image.fromarray(gt[0]),
        image_noise_sigma_min=config.validation_image_noise_sigma_min,
        image_noise_sigma_max=config.validation_image_noise_sigma_max,
        camera_control_panshot=camera,
        camera_restart_each_chunk=False,
        camera_translation_scale=config.validation_camera_translation_scale,
        generator=generator,
        output_type="np",
    ).frames[0]
    generated = (np.clip(np.asarray(video, dtype=np.float32), 0.0, 1.0) * 255.0).round().astype(np.uint8)
    frames = min(len(generated), len(gt))
    per_chunk = chunk_psnr(generated, gt, case.chunks)

    side = np.concatenate([gt[:frames], generated[:frames]], axis=2)
    export_to_video([frame.astype(np.float32) / 255.0 for frame in side], str(out_dir / f"{stem}.mp4"),
                    fps=config.validation_fps)

    # Panel per memory chunk: ground truth, memory4, generation at target slots 2/4/6/8.
    rows, memory_psnr = [], {}
    for chunk, memory4 in sorted(provider_memory4(provider).items()):
        decoded = decode_latents(vae, memory4, device)
        indices = [chunk * FRAMES_PER_CHUNK + 4 * slot for slot in (2, 4, 6, 8)]
        targets = [gt[i] for i in indices]
        made = [generated[min(i, frames - 1)] for i in indices]
        memory_psnr[chunk] = [psnr(m, t) for m, t in zip(decoded, targets)]
        for row in (targets, decoded, made):
            rows.append(np.concatenate([img[::2, ::2] for img in row], axis=1))
    if rows:
        Image.fromarray(np.concatenate(rows, axis=0)).save(out_dir / f"{stem}.png")

    write_metrics(out_dir / f"{stem}.json", {
        "video_id": case.video_id,
        "mode": mode,
        "global_step": int(global_step),
        "psnr_per_chunk": per_chunk,
        "psnr_after_first": float(np.mean(per_chunk[1:])),
        "memory4_psnr_vs_gt": {str(k): v for k, v in memory_psnr.items()},
        "frames": int(frames),
    })


def build_validation_camera_control(args, device):
    ucpe_pose_path = args.validation_config.validation_camera_pose
    retrieval_pose_path = args.validation_config.validation_retrieval_camera_pose
    if ucpe_pose_path is None and retrieval_pose_path is None:
        return None
    if ucpe_pose_path is None or retrieval_pose_path is None:
        raise ValueError(
            "Validation requires both the UCPE-local pose and the independent "
            "global-metric retrieval pose"
        )
    expected_frames = int(args.validation_config.validation_max_num_frames)

    def load_pose(path_value, *, contract):
        pose_path = Path(path_value)
        if not pose_path.is_file():
            raise FileNotFoundError(f"Validation {contract} pose not found: {pose_path}")
        pose_np = np.load(pose_path)
        if pose_np.ndim == 3:
            pose_np = pose_np[None]
        if pose_np.ndim != 4 or pose_np.shape[-2:] not in ((3, 4), (4, 4)):
            raise ValueError(
                f"Validation {contract} pose must be [T,3,4], [T,4,4], "
                f"[B,T,3,4], or [B,T,4,4], got shape={pose_np.shape} from {pose_path}"
            )
        if pose_np.shape[1] < expected_frames:
            raise ValueError(
                f"Validation {contract} pose must contain at least {expected_frames} frames, "
                f"got {pose_np.shape[1]} from {pose_path}"
            )
        # The selected deployment trajectory contains 495 frames.  Training
        # validation deliberately evaluates its first configured 99-frame
        # prefix (three complete Helios chunks), preserving the paired local
        # and global coordinate streams exactly.
        pose = torch.from_numpy(pose_np[:, :expected_frames]).to(
            device=device, dtype=torch.float32
        )
        if pose.shape[-2:] == (3, 4):
            bottom = torch.zeros(
                *pose.shape[:-2], 1, 4, device=device, dtype=torch.float32
            )
            bottom[..., 0, 3] = 1.0
            pose = torch.cat([pose, bottom], dim=-2)
        if not torch.isfinite(pose).all():
            raise FloatingPointError(f"Validation {contract} pose contains NaN or Inf")
        expected_bottom = pose.new_tensor((0.0, 0.0, 0.0, 1.0)).expand(
            *pose.shape[:-2], 4
        )
        if not torch.allclose(pose[..., 3, :], expected_bottom, atol=1e-5, rtol=0.0):
            raise ValueError(f"Validation {contract} pose has invalid homogeneous rows")
        rotation = pose[..., :3, :3]
        identity = torch.eye(3, device=device, dtype=torch.float32).expand_as(rotation)
        if not torch.allclose(
            rotation.transpose(-1, -2) @ rotation,
            identity,
            atol=2e-3,
            rtol=2e-3,
        ):
            raise ValueError(f"Validation {contract} pose rotations are not orthonormal")
        determinant = torch.linalg.det(rotation)
        if not torch.allclose(
            determinant,
            torch.ones_like(determinant),
            atol=2e-3,
            rtol=2e-3,
        ):
            raise ValueError(f"Validation {contract} pose rotations do not have determinant +1")
        return pose

    pose = load_pose(ucpe_pose_path, contract="UCPE-local")
    retrieval_pose = load_pose(retrieval_pose_path, contract="global-metric retrieval")
    if pose.shape[:2] != retrieval_pose.shape[:2]:
        raise ValueError(
            "Validation UCPE/retrieval pose B,T mismatch: "
            f"local={tuple(pose.shape)}, retrieval={tuple(retrieval_pose.shape)}"
        )
    return {
        "pose": pose,
        "retrieval_pose": retrieval_pose,
        "x_fov": torch.full(
            (pose.shape[0],),
            float(args.validation_config.validation_camera_x_fov),
            device=device,
            dtype=torch.float32,
        ),
        "xi": torch.full(
            (pose.shape[0],),
            float(args.validation_config.validation_camera_xi),
            device=device,
            dtype=torch.float32,
        ),
    }


def build_validation_repencoder_provider(args, transformer, unwrap_model):
    """Bind native validation to the exact attached frozen RepEncoder runtime.

    Multi-chunk validation must exercise the deployed memory path.  Reusing the
    attached runtime guarantees that validation and training use the same
    clean code, mixed-dtype ownership and independent FP32 LoRA factors.
    """

    if not args.model_config.repencoder_enabled:
        return None
    from helios.repencoder import (
        RepEncoderInferenceMemoryProvider,
        RepEncoderInferenceProviderConfig,
    )

    runtime = getattr(unwrap_model(transformer), "repencoder_memory", None)
    if runtime is None:
        raise RuntimeError("validation transformer lacks the attached RepEncoder runtime")
    provider_config = RepEncoderInferenceProviderConfig(
        seed=int(args.validation_config.validation_seed or 0),
        trajectory_fov_horizontal_fov_degrees=float(
            args.validation_config.validation_trajectory_fov_horizontal_fov_degrees
        ),
        trajectory_fov_vertical_fov_degrees=float(
            args.validation_config.validation_trajectory_fov_vertical_fov_degrees
        ),
        trajectory_fov_samples_per_axis=int(
            args.validation_config.validation_trajectory_fov_samples_per_axis
        ),
    )
    return RepEncoderInferenceMemoryProvider(
        runtime,
        provider_config,
        capture_tensors=bool(
            args.validation_config.validation_repencoder_visualization
        ),
    )



@torch.no_grad()
def log_validation(
    pipe,
    args,
    accelerator,
    pipeline_args,
    visualization_output_dir=None,
):
    logger.info(
        f"Running validation... \n Generating {args.validation_config.num_validation_videos} videos with prompt: {pipeline_args['prompt']}."
    )

    pipe = pipe.to(accelerator.device)

    # run inference
    validation_seed = args.validation_config.validation_seed
    generator = (
        torch.Generator(device=accelerator.device).manual_seed(validation_seed)
        if validation_seed is not None
        else None
    )

    videos = []
    visualization_files = []
    for video_index in range(args.validation_config.num_validation_videos):
        video = pipe(**pipeline_args, generator=generator, output_type="np").frames[0]
        videos.append(video)
        provider = pipeline_args.get("lager_memory_provider")
        if (
            provider is not None
            and bool(args.validation_config.validation_repencoder_visualization)
        ):
            if visualization_output_dir is None:
                raise ValueError(
                    "RepEncoder validation visualization requires visualization_output_dir"
                )
            from helios.repencoder import save_repencoder_inference_visualizations

            saved = save_repencoder_inference_visualizations(
                pipe=pipe,
                output_video=video,
                provider=provider,
                output_dir=Path(visualization_output_dir) / f"video_{video_index:02d}",
            )
            visualization_files.extend(saved)

    del pipe
    free_memory()

    return videos, pipeline_args["prompt"], visualization_files


if __name__ == "__main__":
    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    schema = OmegaConf.structured(Args)
    conf = OmegaConf.merge(schema, config)

    if (
        conf.training_config.is_train_dmd
        or conf.training_config.allow_identity_dmd
        or conf.training_config.allow_identity_mid_stage2
        or conf.training_config.is_enable_stage2
        or conf.training_config.is_use_ode_regression
        or conf.training_config.is_use_gan
        or conf.training_config.is_use_reward_model
        or conf.data_config.use_stage3_dataset
    ):
        raise NotImplementedError(
            "DMD distillation and stage-2 training are not included in this release; "
            "only WorldBind-Base (stage-1) training is supported."
        )

    if conf.data_config.use_ucpe_random_chunk_dataset:
        if not conf.data_config.use_stage1_dataset:
            raise ValueError("use_ucpe_random_chunk_dataset requires use_stage1_dataset=true")
        if not conf.model_config.repencoder_enabled or not conf.data_config.use_lagernvs_memory_contract:
            raise ValueError(
                "This project has no legacy Helios-history fallback: UCPE random-chunk training "
                "requires both repencoder_enabled=true and use_lagernvs_memory_contract=true"
            )
        sampling_mode = str(conf.data_config.lagernvs_sampling_mode)
        if sampling_mode == "fixed_1_3":
            expected_data_source = "ospv1_ospv2_dl3dv_mixed_feature"
        elif sampling_mode == "natural":
            expected_data_source = "osp_dl3dv_mixed_feature"
        elif sampling_mode == "fixed_1_3_1":
            expected_data_source = "osp_dl3dv_mind_mixed_feature"
        elif sampling_mode == "fixed_2_6_1_1":
            expected_data_source = "osp_dl3dv_mind_mind1st_mixed_feature"
        elif sampling_mode == "dl3dv_only":
            expected_data_source = "dl3dv_feature"
        else:
            raise ValueError(
                "LagerNVS sampling mode must be 'fixed_1_3', 'natural', "
                "'fixed_1_3_1', 'fixed_2_6_1_1', or 'dl3dv_only', "
                f"got {sampling_mode!r}"
            )
        if conf.data_config.data_source != expected_data_source:
            raise ValueError(
                f"LagerNVS sampling mode {sampling_mode!r} requires "
                f"data_source={expected_data_source!r}, got {conf.data_config.data_source!r}"
            )
        if sampling_mode == "dl3dv_only":
            required_ucpe_data_paths = {}
        else:
            required_ucpe_data_paths = {
                "osp_istock_feature_root": conf.data_config.osp_istock_feature_root,
                "osp_istock_valid_chunk_indices_json": conf.data_config.osp_istock_valid_chunk_indices_json,
                "osp_istock_train_rand_pool_path": conf.data_config.osp_istock_train_rand_pool_path,
            }
        required_ucpe_data_paths.update(
            {
                "dl3dv_feature_root": conf.data_config.dl3dv_feature_root,
                "dl3dv_camera_json_root": conf.data_config.dl3dv_camera_json_root,
                "dl3dv_valid_chunk_indices_json": conf.data_config.dl3dv_valid_chunk_indices_json,
            }
        )
        if sampling_mode in {"fixed_1_3_1", "fixed_2_6_1_1"}:
            required_ucpe_data_paths.update(
                {
                    "mind_feature_root": conf.data_config.mind_feature_root,
                    "mind_valid_chunk_indices_json": conf.data_config.mind_valid_chunk_indices_json,
                    "mind_train_rand_pool_path": conf.data_config.mind_train_rand_pool_path,
                }
            )
        if sampling_mode == "fixed_1_3_1":
            weights = (
                conf.data_config.lagernvs_dl3dv_sampling_weight,
                conf.data_config.lagernvs_osp_sampling_weight,
                conf.data_config.lagernvs_mind_sampling_weight,
            )
            if weights != (1, 3, 1):
                raise ValueError(
                    "fixed_1_3_1 requires exact DL3DV:OSP:Mind weights "
                    f"1:3:1, got {weights}"
                )
        if sampling_mode == "fixed_2_6_1_1":
            required_ucpe_data_paths.update(
                {
                    "mind_1st_feature_root": conf.data_config.mind_1st_feature_root,
                    "mind_1st_valid_chunk_indices_json": conf.data_config.mind_1st_valid_chunk_indices_json,
                    "mind_1st_train_rand_pool_path": conf.data_config.mind_1st_train_rand_pool_path,
                }
            )
            weights = (
                conf.data_config.lagernvs_dl3dv_sampling_weight,
                conf.data_config.lagernvs_osp_sampling_weight,
                conf.data_config.lagernvs_mind_sampling_weight,
                conf.data_config.lagernvs_mind_1st_sampling_weight,
            )
            if weights != (2, 6, 1, 1):
                raise ValueError(
                    "fixed_2_6_1_1 requires exact "
                    "DL3DV:OSP:Mind:Mind-1st weights 2:6:1:1, "
                    f"got {weights}"
                )
        if sampling_mode == "fixed_1_3":
            required_ucpe_data_paths.update(
                {
                    "osp_istock_v2_feature_root": conf.data_config.osp_istock_v2_feature_root,
                    "osp_istock_v2_valid_chunk_indices_json": conf.data_config.osp_istock_v2_valid_chunk_indices_json,
                    "osp_istock_v2_valid_rand_pool_path": conf.data_config.osp_istock_v2_valid_rand_pool_path,
                }
            )
            if conf.data_config.osp_istock_v2_intrinsics_contract != "osp_v2_to_osp_v1_legacy":
                raise ValueError(
                    "OSP-v2 UCPE intrinsics must preserve the successful OSP-v1 legacy contract, got "
                    f"{conf.data_config.osp_istock_v2_intrinsics_contract}"
                )
        missing_ucpe_data_paths = [name for name, value in required_ucpe_data_paths.items() if not value]
        if missing_ucpe_data_paths:
            raise ValueError(f"Missing UCPE data paths: {missing_ucpe_data_paths}")
        if conf.data_config.feature_val_holdout_size != 0:
            raise ValueError("The referenced UCPE training experiment uses feature_val_holdout_size=0")
        if conf.model_config.camera_condition != "relray_absmap":
            raise ValueError(
                "The migrated Helios training bridge intentionally supports relray_absmap only, "
                f"got {conf.model_config.camera_condition}"
            )
        if conf.model_config.train_ucpe_only:
            raise ValueError("Joint RepEncoder-memory + DiT LoRA + UCPE training requires train_ucpe_only=false")
        if conf.model_config.lora_layers is None and not conf.model_config.lora_target_modules:
            raise ValueError("Joint training requires an enabled Helios DiT LoRA adapter")
        if (
            conf.model_config.lora_layers != "all-linear"
            or int(conf.model_config.lora_rank) != 128
            or float(conf.model_config.lora_alpha) != 128.0
        ):
            raise ValueError(
                "The joint Helios adapter must use all-linear rank-128/alpha-128 LoRA"
            )
        if conf.model_config.adaptation_method != "parallel":
            raise ValueError(
                "The referenced UCPE experiment uses adaptation_method=parallel, "
                f"got {conf.model_config.adaptation_method}"
            )
        if conf.model_config.attn_compress != 8:
            raise ValueError(
                f"The referenced UCPE experiment uses attn_compress=8, got {conf.model_config.attn_compress}"
            )
        if float(conf.model_config.camera_translation_scale) != 1.0:
            raise ValueError(
                "UCPE training must retain the original metric translation scale; "
                "LagerNVS performs its separate normalization only inside its runtime"
            )
        if not conf.training_config.is_enable_stage1:
            raise ValueError("UCPE random-chunk camera training requires is_enable_stage1=true")
        if not conf.training_config.has_multi_term_memory_patch:
            raise ValueError("UCPE random-chunk camera training requires has_multi_term_memory_patch=true")
        if int(conf.training_config.memory_size) not in (4, 9) or list(conf.training_config.history_sizes) != [2, 1]:
            raise ValueError(
                "UCPE random-chunk training requires memory_size in {4, 9} and history_sizes=[2, 1]; "
                "memory_size=9 is the 9-frame identity concat path and still uses the [mid2, recent1] tail, "
                f"got memory_size={conf.training_config.memory_size}, "
                f"history_sizes={conf.training_config.history_sizes}"
            )
        if (
            int(conf.training_config.train_batch_size) != 1
            or int(conf.training_config.gradient_accumulation_steps) != 1
        ):
            raise ValueError(
                "V1 training is fixed to physical batch_size=1 with "
                "gradient_accumulation_steps=1; "
                f"got batch_size={conf.training_config.train_batch_size}, "
                "gradient_accumulation_steps="
                f"{conf.training_config.gradient_accumulation_steps}"
            )
        expected_learning_rate = 3e-5
        if not math.isclose(
            float(conf.training_config.learning_rate), expected_learning_rate, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(f"Helios LoRA and UCPE must use learning_rate={expected_learning_rate}")
        if conf.training_config.lagernvs_learning_rate is not None:
            raise ValueError("Frozen LagerNVS must not define lagernvs_learning_rate")
        if conf.model_config.repencoder_trainable:
            raise ValueError("Clean V1 requires repencoder_trainable=false")
        if (
            conf.training_config.is_enable_stage2
            or conf.training_config.allow_identity_mid_stage2
            or conf.training_config.allow_identity_dmd
            or conf.training_config.is_train_dmd
            or conf.training_config.is_use_ode_regression
            or conf.training_config.is_use_gan
            or conf.training_config.is_use_reward_model
            or conf.data_config.use_stage3_dataset
        ):
            raise NotImplementedError(
                "DMD distillation and stage-2 training are not included in this release; "
                "only WorldBind-Base (stage-1) training is supported."
            )
        if conf.training_config.use_error_recycling:
            raise ValueError("UCPE random-chunk camera training does not use bucket-based error recycling")
        if list(conf.training_config.latent_window_size) != [9]:
            raise ValueError(
                f"The referenced UCPE dataset uses latent_window_size=[9], got {conf.training_config.latent_window_size}"
            )
        if (conf.data_config.single_height, conf.data_config.single_width) != (384, 640):
            raise ValueError(
                "The referenced UCPE adapter token grid is fixed to 384x640 for this experiment config"
            )
        if conf.training_config.random_drop_first_chunk_i2v_ratio != 0:
            raise ValueError(
                "The migrated UCPE random-chunk helper does not use Helios first-chunk I2V drop; "
                "set random_drop_first_chunk_i2v_ratio=0"
            )
        if conf.data_config.first_chunk_i2v_ratio != 0:
            raise ValueError("LagerNVS source[0]=recent[-1] requires first_chunk_i2v_ratio=0")
        if conf.training_config.random_drop_i2v_ratio != 0:
            raise ValueError("The LagerNVS branch contract only supports t2v/v2v/full; set random_drop_i2v_ratio=0")
        drop_ratios = (float(conf.training_config.random_drop_t2v_ratio), float(conf.training_config.random_drop_v2v_ratio))
        if conf.training_config.eval_only:
            if drop_ratios not in ((0.4, 0.4), (0.0, 0.0)):
                raise ValueError(f"eval_only supports drop ratios 0.4/0.4 or 0/0 (full branch only), got {drop_ratios}")
        elif drop_ratios not in ((0.4, 0.4), (0.2, 0.2)):
            raise ValueError(
                "The retained sequential branch contract requires t2v/v2v ratios of 0.4/0.4 or 0.2/0.2, "
                f"got {drop_ratios}"
            )
        if sampling_mode == "fixed_1_3" and (
            int(conf.data_config.lagernvs_dl3dv_sampling_weight) != 1
            or int(conf.data_config.lagernvs_osp_sampling_weight) != 3
        ):
            raise ValueError("The fixed_1_3 mode requires DL3DV:OSP weights 1:3")
        if list(conf.data_config.lagernvs_target_slots) != [2, 4, 6, 8]:
            raise ValueError("LagerNVS target slots must be exactly [2, 4, 6, 8]")
        if not conf.model_config.repencoder_checkpoint_path:
            raise ValueError("Frozen clean RepEncoder checkpoint path is required")
        if conf.model_config.repencoder_checkpoint_sha256 != (
            "f4bfdad9ac4ec451a5d08ec19d94befc928032574367564143dce1cfe6f91504"
        ):
            raise ValueError("Clean RepEncoder must use the audited step-5000 model SHA256")
        has_warmstart = bool(conf.model_config.load_checkpoints_custom and conf.model_config.load_model_path)
        has_ucpe_init = conf.model_config.ucpe_adapter_init_ckpt_path is not None
        if has_warmstart and has_ucpe_init:
            raise ValueError(
                "UCPE is already present in the portable warm start; "
                "a second adapter initialization is forbidden"
            )
        if not has_warmstart and not has_ucpe_init:
            raise ValueError(
                "Stage-1 memory training requires either a portable LoRA+UCPE warm start "
                "(load_checkpoints_custom + load_model_path) or ucpe_adapter_init_ckpt_path"
            )
        if conf.training_config.use_ema:
            raise ValueError("V1 training currently requires use_ema=false")
        if conf.validation_config.validation_camera_restart_each_chunk:
            raise ValueError("LagerNVS memory inference requires validation_camera_restart_each_chunk=false")
        if float(conf.validation_config.validation_camera_translation_scale) != 1.0:
            raise ValueError(
                "UCPE validation must retain metric translation scale=1.0 so the "
                "shared input trajectory remains valid for LagerNVS retrieval"
            )
        if conf.training_config.is_add_saturation:
            saturation_min = float(conf.training_config.saturation_ratio_min)
            saturation_max = float(conf.training_config.saturation_ratio_max)
            saturation_clean_prob = float(conf.training_config.saturation_ratio_clean_prob)
            if not (0.0 < saturation_min < 1.0 < saturation_max):
                raise ValueError(
                    "Saturation ratios must satisfy 0 < min < 1 < max, "
                    f"got min={saturation_min} max={saturation_max}"
                )
            if not (0.0 <= saturation_clean_prob <= 1.0):
                raise ValueError(
                    f"saturation_ratio_clean_prob must be in [0,1], got {saturation_clean_prob}"
                )
        if conf.validation_config.validation_prompts is not None:
            if conf.validation_config.validation_images is None:
                raise ValueError("UCPE camera validation requires validation_images")
            if conf.validation_config.validation_camera_pose is None:
                raise ValueError("UCPE camera validation requires validation_camera_pose")
            if conf.validation_config.validation_retrieval_camera_pose is None:
                raise ValueError(
                    "trajectory-FOV/RepEncoder validation requires the independent global-metric "
                    "validation_retrieval_camera_pose"
                )
            if (
                float(conf.validation_config.validation_trajectory_fov_horizontal_fov_degrees)
                != 100.0
                or float(conf.validation_config.validation_trajectory_fov_vertical_fov_degrees)
                != 71.13349068444832
                or int(conf.validation_config.validation_trajectory_fov_samples_per_axis) != 10
            ):
                raise ValueError(
                    "Validation trajectory-FOV retrieval is fixed to FOV "
                    "100x71.13349068444832 and samples_per_axis=10"
                )
            if len(conf.validation_config.validation_images) != len(conf.validation_config.validation_prompts):
                raise ValueError("validation_images must match validation_prompts length")
    elif conf.model_config.camera_condition != "none":
        raise ValueError("camera_condition requires use_ucpe_random_chunk_dataset=true during training")

    if conf.model_config.repencoder_enabled and not conf.data_config.use_ucpe_random_chunk_dataset:
        raise ValueError("repencoder_enabled requires the strict UCPE random-chunk LagerNVS data contract")

    if conf.model_config.train_ucpe_only and conf.model_config.camera_condition == "none":
        raise ValueError("train_ucpe_only requires an enabled camera_condition")

    global_rank = int(os.environ.get("RANK", -1))
    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != conf.training_config.local_rank:
        conf.training_config.local_rank = env_local_rank

    assert (
        len(conf.validation_config.validation_latent_window_size) == 1
        and len(conf.validation_config.validation_stream_chunk_size) == 1
    ), "Only a single value is currently supported for validation_latent_window_size and validation_stream_chunk_size"

    assert not (conf.data_config.use_stage1_dataset and conf.training_config.offload), (
        "use_stage1_dataset and offload cannot both be True"
    )

    assert not (conf.data_config.use_stage1_dataset and conf.training_config.offload), (
        "use_stage1_dataset and offload cannot both be True"
    )

    if conf.model_config.lora_layers is not None:
        assert len(conf.model_config.lora_target_modules) == 0, (
            f"Error: lora_target_modules length is {len(conf.model_config.lora_target_modules)}, expected 0 when lora_layers is not None."
        )

    if conf.training_config.efficient_sample:
        assert conf.training_config.pyramid_sample_mode == "full", (
            f"efficient_sample requires pyramid_sample_mode='full', got '{conf.training_config.pyramid_sample_mode}'"
        )

    if conf.data_config.dataset_sampling_ratios:
        assert conf.data_config.use_stage1_dataset, (
            "dataset_sampling_ratios is only supported when use_stage1_dataset=True"
        )
        if len(conf.data_config.instance_data_root) != len(conf.data_config.dataset_sampling_ratios):
            raise ValueError(
                f"Length mismatch: instance_data_root ({len(conf.data_config.instance_data_root)}) "
                f"vs dataset_sampling_ratios ({len(conf.data_config.dataset_sampling_ratios)})"
            )

        basenames = []
        for temp_key, temp_value in zip(conf.data_config.instance_data_root, conf.data_config.dataset_sampling_ratios):
            basename = temp_key.rstrip("/")
            if basename in basenames:
                raise ValueError(f"Duplicate dataset name: {basename}")
            basenames.append(basename)

    if conf.data_config.single_res:
        assert conf.data_config.force_rebuild, "force_rebuild must be True when single_res is enabled"

    # ---------------------- For Wan ----------------------
    if (
        conf.training_config.is_train_full_multi_term_memory_patchg
        or conf.training_config.is_train_lora_multi_term_memory_patchg
        or conf.training_config.zero_history_timestep
    ):
        assert conf.training_config.has_multi_term_memory_patch, "Missing clean patch embedding configuration."
        assert conf.training_config.is_enable_stage1, (
            "is_enable_stage1 must be enabled when using clean patch embedding."
        )

    if conf.training_config.restrict_lora:
        assert conf.training_config.restrict_self_attn, (
            "Self-attention restriction must be enabled when restricting LoRA."
        )

    if conf.training_config.is_train_restrict_lora:
        assert conf.training_config.restrict_lora, (
            "LoRA restriction must be enabled when training with LoRA restriction."
        )

    assert not (
        conf.training_config.is_train_full_multi_term_memory_patchg
        and conf.training_config.is_train_lora_multi_term_memory_patchg
    ), (
        "Both 'is_train_full_multi_term_memory_patchg' and 'is_train_lora_multi_term_memory_patchg' cannot be True at the same time."
    )
    assert not (
        conf.training_config.is_train_full_patch_embedding and conf.training_config.is_train_lora_patch_embedding
    ), "Both 'is_train_full_patch_embedding' and 'is_train_lora_patch_embedding' cannot be True at the same time."

    assert not (conf.training_config.use_error_recycling and conf.training_config.corrupt_history), (
        "Both 'use_error_recycling' and 'corrupt_history' cannot be True at the same time."
    )

    if conf.validation_config.use_kv_cache:
        assert conf.training_config.restrict_self_attn, "When use_kv_cache=True, restrict_self_attn must also be True!"

    assert not (conf.training_config.use_error_recycling and conf.training_config.corrupt_model_input), (
        "Both 'use_error_recycling' and 'corrupt_model_input' cannot be True at the same time."
    )

    if conf.training_config.use_ema_validation:
        assert conf.training_config.use_ema, "EMA validation requires use_ema to be enabled"

    if conf.training_config.stage_cold_start_step is not None:
        assert conf.training_config.stage_cold_start_step <= conf.training_config.cold_start_step, (
            f"stage_cold_start_step ({conf.training_config.stage_cold_start_step}) must be less than or equal to cold_start_step ({conf.training_config.cold_start_step})"
        )

    main(conf)

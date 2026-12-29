"""Stage-2 inference rollout that consumes a checkpoint DMD timestep contract.

The default ``HeliosPipeline.stage2_sample`` path is left in place. This
function runs only when the caller has attached ``dmd_timestep_contract``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from einops import rearrange

from helios.utils.dmd_inference import resolve_dmd_inference_trace


def run_stage2_dmd_contract(
    pipeline,
    *,
    latents: torch.Tensor,
    prompt_embeds: torch.Tensor,
    negative_prompt_embeds: torch.Tensor,
    guidance_scale: float,
    indices_hidden_states,
    indices_latents_history_short,
    indices_latents_history_mid,
    indices_latents_history_long,
    latents_history_short,
    latents_history_mid,
    latents_history_long,
    latents_memory_add,
    attention_kwargs_per_stage: list,
    device,
    transformer_dtype,
    generator,
    use_cfg_zero_star: bool,
    use_zero_init: bool,
    zero_steps: int,
    progress_bar,
    chunk_index: int,
):
    contract = pipeline.dmd_timestep_contract
    if contract is None:
        raise RuntimeError("DMD rollout requires dmd_timestep_contract")
    if attention_kwargs_per_stage is None:
        raise RuntimeError("DMD rollout requires one camera kwargs dict per pyramid stage")

    num_stages = len(contract.normal_stages)
    if len(attention_kwargs_per_stage) != num_stages:
        raise RuntimeError(
            f"expected {num_stages} camera stages, got {len(attention_kwargs_per_stage)}"
        )
    trace = resolve_dmd_inference_trace(
        contract,
        latent_shape=latents.shape[1:],
        history_tensors=(latents_history_short, latents_history_mid, latents_history_long),
        num_stages=num_stages,
    )
    schedule_log = getattr(pipeline, "dmd_schedule_trace", None)
    if schedule_log is not None:
        schedule_log.append(
            {
                "chunk_index": int(chunk_index),
                "fingerprint": trace.fingerprint,
                "empty_history": bool(trace.empty_history),
                "steps_per_stage": [len(stage) for stage in trace.stages],
                "history_short_norm": _norm(latents_history_short),
                "history_mid_norm": _norm(latents_history_mid),
                "history_long_norm": _norm(latents_history_long),
                "memory_finite": bool(torch.isfinite(latents_history_long).all().item()),
            }
        )

    batch_size, _channels, num_frames, height, width = latents.shape
    patch_size = pipeline.transformer.config.patch_size
    latents = rearrange(latents, "b c t h w -> (b t) c h w")
    for _ in range(num_stages - 1):
        height //= 2
        width //= 2
        latents = F.interpolate(latents, size=(height, width), mode="bilinear") * 2
    latents = rearrange(latents, "(b t) c h w -> b c t h w", t=num_frames)
    start_point_list = [latents]

    for stage_index in range(num_stages):
        stage_contract = contract.stage_tensors(
            stage_index, empty_history=trace.empty_history, device=device
        )
        pipeline.scheduler.timesteps = stage_contract["model_timestep"]
        pipeline.scheduler.sigmas = stage_contract["current_sigma"]
        timesteps = pipeline.scheduler.timesteps
        if stage_index > 0:
            height *= 2
            width *= 2
            num_frames = latents.shape[2]
            latents = rearrange(latents, "b c t h w -> (b t) c h w")
            latents = F.interpolate(latents, size=(height, width), mode="nearest")
            latents = rearrange(latents, "(b t) c h w -> b c t h w", t=num_frames)
            ori_sigma = 1 - pipeline.scheduler.ori_start_sigmas[stage_index]
            gamma = pipeline.scheduler.config.gamma
            alpha = 1 / (math.sqrt(1 + (1 / gamma)) * (1 - ori_sigma) + ori_sigma)
            beta = alpha * (1 - ori_sigma) / math.sqrt(gamma)
            batch_size, channel, num_frames, height, width = latents.shape
            noise = pipeline.sample_block_noise(
                batch_size,
                channel,
                num_frames,
                height,
                width,
                patch_size,
                device,
                generator,
            ).to(device=device, dtype=transformer_dtype)
            latents = alpha * latents + beta * noise
            start_point_list.append(latents)

        stage_attention = attention_kwargs_per_stage[stage_index]
        for idx, timestep_value in enumerate(timesteps):
            timestep = contract.student_condition(timestep_value, latents.shape[0], device=latents.device)
            first_step = stage_index == 0 and idx == 0
            noise_pred = _forward(
                pipeline,
                latents,
                timestep,
                prompt_embeds,
                stage_attention,
                transformer_dtype,
                indices_hidden_states,
                indices_latents_history_short,
                indices_latents_history_mid,
                indices_latents_history_long,
                latents_history_short,
                latents_history_mid,
                latents_history_long,
                latents_memory_add,
                is_first_denoising_step=first_step,
            )
            if pipeline.do_classifier_free_guidance:
                noise_uncond = _forward(
                    pipeline,
                    latents,
                    timestep,
                    negative_prompt_embeds,
                    stage_attention,
                    transformer_dtype,
                    indices_hidden_states,
                    indices_latents_history_short,
                    indices_latents_history_mid,
                    indices_latents_history_long,
                    latents_history_short,
                    latents_history_mid,
                    latents_history_long,
                    latents_memory_add,
                    is_first_denoising_step=first_step,
                )
                noise_pred = _apply_guidance(
                    noise_pred,
                    noise_uncond,
                    guidance_scale,
                    stage_index,
                    idx,
                    use_cfg_zero_star,
                    use_zero_init,
                    zero_steps,
                )
            current_sigma = stage_contract["current_sigma"][idx].float()
            next_sigma = stage_contract["next_sigma"][idx].float()
            predicted_x0 = latents.float() - current_sigma * noise_pred.float()
            latents = contract.renoise_x0(predicted_x0, start_point_list[stage_index].float(), next_sigma)
            if progress_bar is not None:
                progress_bar.update()
    return latents


def _norm(tensor) -> float:
    if tensor is None:
        return 0.0
    value = tensor.detach().float()
    if value.numel() == 0:
        return 0.0
    return float(torch.linalg.vector_norm(value).item())


def _forward(
    pipeline,
    latents,
    timestep,
    prompt_embeds,
    attention_kwargs,
    transformer_dtype,
    indices_hidden_states,
    indices_latents_history_short,
    indices_latents_history_mid,
    indices_latents_history_long,
    latents_history_short,
    latents_history_mid,
    latents_history_long,
    latents_memory_add,
    is_first_denoising_step=False,
):
    return pipeline.transformer(
        hidden_states=latents.to(transformer_dtype),
        timestep=timestep,
        encoder_hidden_states=prompt_embeds,
        attention_kwargs=attention_kwargs,
        return_dict=False,
        indices_hidden_states=indices_hidden_states,
        indices_latents_history_short=indices_latents_history_short,
        indices_latents_history_mid=indices_latents_history_mid,
        indices_latents_history_long=indices_latents_history_long,
        latents_history_short=latents_history_short.to(transformer_dtype),
        latents_history_mid=latents_history_mid.to(transformer_dtype),
        latents_history_long=latents_history_long.to(transformer_dtype),
        latents_memory_add=None if latents_memory_add is None else latents_memory_add.to(transformer_dtype),
        is_first_denoising_step=is_first_denoising_step,
    )[0]


def _apply_guidance(
    noise_pred,
    noise_uncond,
    guidance_scale,
    stage_index,
    step_index,
    use_cfg_zero_star,
    use_zero_init,
    zero_steps,
):
    if not use_cfg_zero_star:
        return noise_uncond + guidance_scale * (noise_pred - noise_uncond)
    positive_flat = noise_pred.view(noise_pred.shape[0], -1)
    negative_flat = noise_uncond.view(noise_uncond.shape[0], -1)
    dot = torch.sum(positive_flat * negative_flat, dim=1, keepdim=True)
    norm = torch.sum(negative_flat * negative_flat, dim=1, keepdim=True).clamp_min(1e-8)
    alpha = (dot / norm).view(noise_pred.shape[0], *([1] * (noise_pred.ndim - 1)))
    alpha = alpha.to(noise_pred.dtype)
    if stage_index == 0 and step_index <= zero_steps and use_zero_init:
        return noise_pred * 0.0
    return noise_uncond * alpha + guidance_scale * (noise_pred - noise_uncond * alpha)

"""Shared RepEncoder inference and validation visualizations."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .trajectory_memory_provider import RepEncoderInferenceMemoryProvider, TARGET_SLOTS


def _font() -> ImageFont.ImageFont:
    return ImageFont.load_default()


def _array_to_pil(value: np.ndarray | torch.Tensor) -> Image.Image:
    if isinstance(value, torch.Tensor):
        tensor = value.detach().float().cpu()
        if tensor.ndim != 3 or tensor.shape[0] != 3:
            raise ValueError(f"RGB tensor must be [3,H,W], got {tuple(tensor.shape)}")
        array = tensor.permute(1, 2, 0).numpy()
    else:
        array = np.asarray(value)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"RGB array must be [H,W,3], got {array.shape}")
    if np.issubdtype(array.dtype, np.floating):
        array = np.rint(np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def _grid(
    images: Sequence[Image.Image],
    labels: Sequence[str],
    *,
    cols: int,
    title: str,
    highlights: Iterable[int] = (),
    tile_size: tuple[int, int] = (320, 192),
) -> Image.Image:
    if len(images) != len(labels) or not images:
        raise ValueError("grid images/labels must be non-empty and aligned")
    rows = math.ceil(len(images) / cols)
    tile_w, tile_h = tile_size
    gap = 8
    title_h = 38
    label_h = 30
    canvas = Image.new(
        "RGB",
        (
            cols * tile_w + (cols + 1) * gap,
            title_h + rows * (tile_h + label_h) + (rows + 1) * gap,
        ),
        "#151515",
    )
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 10), title, fill="white", font=_font())
    highlighted = {int(value) for value in highlights}
    for index, (image, label) in enumerate(zip(images, labels, strict=True)):
        row, col = divmod(index, cols)
        x = gap + col * tile_w
        y = title_h + gap + row * (tile_h + label_h)
        canvas.paste(image.resize((tile_w, tile_h), Image.Resampling.LANCZOS), (x, y))
        border = "#ffd34d" if index in highlighted else "#555555"
        draw.rectangle((x, y, x + tile_w - 1, y + tile_h - 1), outline=border, width=4)
        draw.text((x + 4, y + tile_h + 6), label, fill="white", font=_font())
    return canvas


def _stack_vertical(panels: Sequence[Image.Image], *, gap: int = 12) -> Image.Image:
    width = max(panel.width for panel in panels)
    height = sum(panel.height for panel in panels) + gap * (len(panels) - 1)
    canvas = Image.new("RGB", (width, height), "#0b0b0b")
    y = 0
    for panel in panels:
        canvas.paste(panel, ((width - panel.width) // 2, y))
        y += panel.height + gap
    return canvas


def _trajectory_panel(source_c2w: torch.Tensor, target_c2w: torch.Tensor) -> Image.Image:
    source = source_c2w.detach().float().cpu()[..., :3, 3].numpy()
    target = target_c2w.detach().float().cpu()[..., :3, 3].numpy()
    width, height = 1296, 360
    canvas = Image.new("RGB", (width, height), "#151515")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (12, 10),
        "Global metric camera centers; gold=S0 recent[-1], blue=S1..S8, red=T2/4/6/8",
        fill="white",
        font=_font(),
    )

    def plot(rect: tuple[int, int, int, int], dims: tuple[int, int], name: str) -> None:
        x0, y0, x1, y1 = rect
        values = np.concatenate([source[:, list(dims)], target[:, list(dims)]], axis=0)
        low = values.min(axis=0)
        high = values.max(axis=0)
        span = np.maximum(high - low, 1e-6)
        low -= 0.08 * span
        high += 0.08 * span

        def xy(point: np.ndarray) -> tuple[int, int]:
            normalized = (point[list(dims)] - low) / np.maximum(high - low, 1e-6)
            return (
                int(x0 + 12 + normalized[0] * max(x1 - x0 - 24, 1)),
                int(y1 - 12 - normalized[1] * max(y1 - y0 - 24, 1)),
            )

        draw.rectangle(rect, outline="#555555", width=2)
        draw.text((x0 + 6, y0 + 5), name, fill="white", font=_font())
        for index, point in enumerate(source):
            px, py = xy(point)
            colour = "#ffd34d" if index == 0 else "#4aa3ff"
            draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=colour)
            draw.text((px + 7, py - 6), f"S{index}", fill=colour, font=_font())
        for index, point in enumerate(target):
            px, py = xy(point)
            draw.rectangle((px - 5, py - 5, px + 5, py + 5), fill="#ff5a5a")
            draw.text((px + 7, py - 6), f"T{TARGET_SLOTS[index]}", fill="#ff8a8a", font=_font())

    plot((12, 38, 420, 344), (0, 1), "XY")
    plot((444, 38, 852, 344), (0, 2), "XZ")
    plot((876, 38, 1284, 344), (1, 2), "YZ")
    return canvas


def _decode_standardized_chunk(pipe: Any, standardized: torch.Tensor) -> torch.Tensor:
    """Decode one standardized nine-latent Wan chunk and return its 9 RGB anchors."""

    if tuple(standardized.shape) != (1, 16, 9, 48, 80):
        raise ValueError(f"standardized chunk must be [1,16,9,48,80], got {tuple(standardized.shape)}")
    vae = pipe.vae
    try:
        vae_parameter = next(vae.parameters())
    except StopIteration as exc:
        raise RuntimeError("validation VAE has no parameters") from exc
    device = vae_parameter.device
    dtype = vae.dtype
    mean = torch.as_tensor(
        vae.config.latents_mean,
        device=device,
        dtype=dtype,
    ).view(1, 16, 1, 1, 1)
    std = torch.as_tensor(
        vae.config.latents_std,
        device=device,
        dtype=dtype,
    ).view(1, 16, 1, 1, 1)
    raw_latents = standardized.to(device=device, dtype=dtype) * std + mean
    decoded = vae.decode(raw_latents, return_dict=False)[0]
    expected_temporal = 33
    if decoded.ndim != 5 or decoded.shape[:2] != (1, 3) or decoded.shape[2] != expected_temporal:
        raise RuntimeError(
            f"Wan VAE must decode current9 to [1,3,33,H,W], got {tuple(decoded.shape)}"
        )
    anchor_indices = torch.arange(0, expected_temporal, 4, device=decoded.device)
    anchors = decoded.index_select(2, anchor_indices)[0].permute(1, 0, 2, 3)
    return ((anchors.float() + 1.0) * 0.5).clamp(0.0, 1.0).cpu()


@torch.inference_mode()
def save_repencoder_inference_visualizations(
    *,
    pipe: Any,
    output_video: np.ndarray,
    provider: RepEncoderInferenceMemoryProvider,
    output_dir: str | Path,
) -> list[Path]:
    """Save faithful source9/memory4 diagnostics for all rendered chunks."""

    if not provider.capture_tensors:
        raise ValueError("provider capture_tensors must be enabled for visualization")
    video = np.asarray(output_video)
    if video.ndim != 4 or video.shape[-1] != 3:
        raise ValueError(f"output_video must be [F,H,W,3], got {video.shape}")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for capture in provider.render_captures:
        if capture.current9_std is None:
            raise RuntimeError(
                f"chunk {capture.record.chunk_index} capture lacks its generated current9 scaffold"
            )
        selection = capture.record.selections[0]
        source_raw_frames = selection.source_raw_frames
        invalid = [index for index in source_raw_frames if index < 0 or index >= video.shape[0]]
        if invalid:
            raise IndexError(
                f"source raw-frame indices exceed generated video length {video.shape[0]}: {invalid}"
            )
        chunk_dir = root / f"chunk_{capture.record.chunk_index:02d}"
        chunk_dir.mkdir(parents=True, exist_ok=True)

        current9 = capture.current9_std.float()
        mixed9 = current9.clone()
        slots = torch.as_tensor(TARGET_SLOTS, dtype=torch.long)
        mixed9.index_copy_(2, slots, capture.memory4_std.float())
        generated_rgb9 = _decode_standardized_chunk(pipe, current9)
        mixed_rgb9 = _decode_standardized_chunk(pipe, mixed9)

        source_images = [_array_to_pil(video[index]) for index in source_raw_frames]
        source_labels = [
            f"S{i} c{chunk}:l{local} raw{source_raw_frames[i]}"
            for i, (chunk, local) in enumerate(selection.source_indices)
        ]
        source_panel = _grid(
            source_images,
            source_labels,
            cols=3,
            title=(
                "Clean inference source9; S0 (gold)=recent[-1], "
                f"S1..S8={selection.mode} in retrieval order"
            ),
            highlights=(0,),
        )
        source_path = chunk_dir / "source9_clean.png"
        source_panel.save(source_path)

        current_panel = _grid(
            [_array_to_pil(value) for value in generated_rgb9],
            [f"generated current slot {slot}" for slot in range(9)],
            cols=3,
            title="Generated current9 scaffold; gold target-pose slots are 2/4/6/8",
            highlights=TARGET_SLOTS,
        )
        current_path = chunk_dir / "current9_generated.png"
        current_panel.save(current_path)

        memory_images = [
            *[_array_to_pil(mixed_rgb9[slot]) for slot in TARGET_SLOTS],
            *[_array_to_pil(generated_rgb9[slot]) for slot in TARGET_SLOTS],
        ]
        memory_labels = [
            *[f"RepEncoder memory slot {slot}" for slot in TARGET_SLOTS],
            *[f"generated target slot {slot}" for slot in TARGET_SLOTS],
        ]
        memory_panel = _grid(
            memory_images,
            memory_labels,
            cols=4,
            title=(
                "Top: actual standardized RepEncoder memory4 inserted into current9; "
                "bottom: Helios-generated target4"
            ),
            highlights=range(4),
        )
        memory_path = chunk_dir / "memory4_vs_generated_target4.png"
        memory_panel.save(memory_path)

        trajectory_panel = _trajectory_panel(
            capture.source_c2w_metric[0],
            capture.target_c2w_metric[0],
        )
        trajectory_path = chunk_dir / "camera_trajectory_metric.png"
        trajectory_panel.save(trajectory_path)
        overview = _stack_vertical(
            [source_panel, current_panel, memory_panel, trajectory_panel]
        )
        overview_path = chunk_dir / "overview.png"
        overview.save(overview_path)

        tensor_path = chunk_dir / "memory_trace.pt"
        torch.save(
            {
                "format": "helios_trajectory_fov_repencoder_inference_trace_v1",
                "representation": "standardized_wan_latent",
                "post_corruption_or_saturation": False,
                "source9_std": capture.source9_std,
                "memory4_std": capture.memory4_std,
                "current9_std": capture.current9_std,
                "source_c2w_metric": capture.source_c2w_metric,
                "target_c2w_metric": capture.target_c2w_metric,
                "record": capture.record.to_jsonable(),
            },
            tensor_path,
        )
        metadata_path = chunk_dir / "trace.json"
        metadata_path.write_text(
            json.dumps(capture.record.to_jsonable(), ensure_ascii=False, indent=2, sort_keys=True)
            + "\n"
        )
        saved.extend(
            [
                source_path,
                current_path,
                memory_path,
                trajectory_path,
                overview_path,
                tensor_path,
                metadata_path,
            ]
        )
    return saved


__all__ = [
    "save_repencoder_inference_visualizations",
]

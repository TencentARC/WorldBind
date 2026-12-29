#!/usr/bin/env python3
"""Freeze each chunk's nine Helios sources and write identity memory4.

The packed feature file has latents and cameras. It does not have RGB or
depth, so this script joins them by processed-frame index (the 384x640 grid)
or by raw video frame index. UFM-G assigns slot identity. The four target
cameras are current-chunk slots 2, 4, 6 and 8. Their canvases are VAE-encoded
offline. History corruption and saturation stay in the training step.

Example:
  python scripts/identity_memory/preprocess_identity_memory.py \
    --feature /path/scene_330_384_640.pt \
    --output-root /path/identity_cache \
    --rgb /path/rgb_u8.npy \
    --depth /path/depth_f32.npy \
    --vae /path/Helios-Base \
    --dataset-source dl3dv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from helios.dataset.lagernvs_sampling_contract import LagerNVSSamplingSelection
from helios.dataset.storage_io import storage_stem
from helios.identity_memory.contract import (
    save_frozen_catalog,
    save_precomputed_memory4,
    selection_from_payload,
)
from helios.identity_memory.preprocess_lib import (
    encode_canvases,
    freeze_feature_selections,
    take_frames,
    views_from_selection,
)
from helios.identity_memory.sources import build_bank_from_source_frames, render_four_targets
from helios.identity_memory.ufm_match import load_ufmg, ufm_at_centers


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--dataset-source", default="dl3dv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rgb", default=None, help="uint8 array indexed by --frame-index")
    parser.add_argument("--depth", default=None, help="float depth indexed by --frame-index")
    parser.add_argument("--frame-index", choices=("processed", "raw"), default="processed")
    parser.add_argument("--vae", default=None, help="Helios-Base directory or its vae subfolder")
    parser.add_argument("--selections-only", action="store_true")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    feature_path = Path(args.feature)
    feature = torch.load(feature_path, map_location="cpu", weights_only=False)
    video_id = storage_stem(feature_path)
    selections = freeze_feature_selections(
        feature, dataset_source=args.dataset_source, seed=args.seed
    )
    catalog = save_frozen_catalog(args.output_root, video_id, selections)
    print(f"wrote {len(selections)} frozen selections to {catalog}", flush=True)
    if args.selections_only:
        return
    if not args.rgb or not args.depth or not args.vae:
        raise SystemExit(
            "RGB, depth and a Helios VAE are required to write memory4. "
            "Pass --selections-only to freeze the nine-source draws without them."
        )
    rgb_stack = np.load(args.rgb)
    depth_stack = np.load(args.depth)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    matcher_model = load_ufmg(device)

    def match_centers(src_rgb, tgt_rgb, xy):
        return ufm_at_centers(matcher_model, src_rgb, tgt_rgb, xy)

    from diffusers import AutoencoderKLWan

    vae = AutoencoderKLWan.from_pretrained(args.vae, subfolder="vae")
    vae.requires_grad_(False)
    vae.eval()
    vae.to(device)

    for payload in selections:
        selection = selection_from_payload(payload)
        if not isinstance(selection, LagerNVSSamplingSelection):
            raise TypeError(type(selection).__name__)
        views = views_from_selection(feature, selection, height=384, width=640)
        frame_key = (
            "source_processed_frames" if args.frame_index == "processed" else "source_raw_frames"
        )
        target_key = (
            "target_processed_frames" if args.frame_index == "processed" else "target_raw_frames"
        )
        source_rgb = take_frames(rgb_stack, views[frame_key], "rgb")
        source_depth = take_frames(depth_stack, views[frame_key], "depth")
        bank = build_bank_from_source_frames(
            source_rgb,
            source_depth,
            views["source_c2ws"],
            views["source_intrs"],
            match_centers=match_centers,
        )
        canvases = render_four_targets(bank, views["target_c2ws"], views["target_intrs"])
        preview_dir = catalog.parent / "previews" / f"chunk{selection.target_chunk}"
        preview_dir.mkdir(parents=True, exist_ok=True)
        for index, canvas in enumerate(canvases):
            Image.fromarray(canvas).save(preview_dir / f"target{index}.png")
        memory4 = encode_canvases(vae, canvases, device)
        path = save_precomputed_memory4(
            args.output_root,
            video_id,
            memory4=memory4,
            source_indices=selection.source_indices,
            target_chunk=selection.target_chunk,
            target_indices=selection.target_indices,
        )
        print(
            f"chunk {selection.target_chunk}: slots={len(bank.slots)} memory4={path}",
            flush=True,
        )


if __name__ == "__main__":
    sys.exit(main())

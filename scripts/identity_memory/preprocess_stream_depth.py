#!/usr/bin/env python3
"""DA3 depth for every anchor of the Helios training videos.

``--mode joint`` (default) runs DA3 once over all anchors of a video against
the feature poses; ``--mode stream`` is the causal per-chunk variant, whose
pose scale jumps between chunks when the camera barely moves.

One file per video, ``{output}/{domain}/{video_id}.pt``:

- ``depth``: float16 ``[C, 9, h, w]`` at DA3 output resolution (294x504 for
  ``process_res=504``); resize to 384x640 with ``stream_depth.resize_depth``.
- ``same_chunk``: float32 ``[C, 2]``, anchors 0 and 8 of each chunk reprojected
  into each other, (median relative error, fraction under 5%).
- ``prev_chunk``: float32 ``[C, 2]``, anchor 4 against the previous chunk's
  anchor 4; NaN for chunk 0.
- ``camera_valid``, ``da3_window`` (anchors per DA3 call), the mode, the
  config, the model name and the feature path.

Existing outputs are skipped, so a rerun resumes. Videos are split over ``--num-shards`` jobs and then over the ranks
of each job, balanced by chunk count.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from helios.dataset.storage_io import (
    list_storage_files,
    load_torch_pt,
    normalize_storage_path,
    read_json,
    read_text,
    storage_basename,
    storage_join,
    storage_stem,
)
from helios.identity_memory.sources import denormalize_intrinsics
from helios.identity_memory.stream_depth import (
    HEIGHT,
    WIDTH,
    JointDepthConfig,
    StreamDepthConfig,
    StreamingDepth,
    anchor_frames,
    decode_chunk,
    joint_depth,
    load_da3,
    pair_agreement,
    resize_depth,
)

FORMAT = "joint_depth_v1"
MODEL_NAME = "DA3NESTED-GIANT-LARGE-1.1"

_FRAMES = re.compile(r"_(\d+)_384_640$")


def _parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Set DL3DV_FEATURE_ROOT and DL3DV_VALID_CHUNK_INDICES for DL3DV, "
        "or OSP_TRAIN_POOL and OSP_VALID_CHUNK_INDICES for OSP.",
    )
    parser.add_argument("--output-s3", default=os.environ.get("OUTPUT_S3"), required=not os.environ.get("OUTPUT_S3"))
    parser.add_argument("--mode", choices=("joint", "stream"), default=os.environ.get("DEPTH_MODE", "joint"))
    parser.add_argument("--vae", default=os.environ.get("VAE_DIR"), required=not os.environ.get("VAE_DIR"))
    parser.add_argument("--da3", default=os.environ.get("DA3_MODEL"), required=not os.environ.get("DA3_MODEL"))
    parser.add_argument("--domains", default=os.environ.get("DEPTH_DOMAINS", "dl3dv"))
    parser.add_argument("--shard", type=int, default=int(os.environ.get("SHARD", "0")))
    parser.add_argument("--num-shards", type=int, default=int(os.environ.get("NUM_SHARDS", "1")))
    parser.add_argument("--rank", type=int, default=int(os.environ.get("LOCAL_RANK", "0")))
    parser.add_argument("--nproc", type=int, default=int(os.environ.get("GPU_COUNT", "1")))
    parser.add_argument("--limit", type=int, default=int(os.environ.get("LIMIT", "0")), help="videos per rank, 0 = all")
    parser.add_argument("--scratch", default=os.environ.get("SCRATCH", "./cache/stream_depth"))
    args = parser.parse_args()
    domains = {name.strip() for name in args.domains.split(",") if name.strip()}
    dataset_inputs = {
        "dl3dv": ("DL3DV_FEATURE_ROOT", "DL3DV_VALID_CHUNK_INDICES"),
        "osp": ("OSP_TRAIN_POOL", "OSP_VALID_CHUNK_INDICES"),
    }
    if not domains or domains - dataset_inputs.keys():
        parser.error("--domains must select dl3dv, osp, or both")
    for domain in sorted(domains):
        for name in dataset_inputs[domain]:
            if not os.environ.get(name):
                parser.error(f"set {name} when selecting {domain}")
    return args


def _valid_map(path: str) -> dict[str, list[int]]:
    payload = read_json(path)
    if isinstance(payload, dict) and "valid_chunk_indices" in payload:
        payload = payload["valid_chunk_indices"]
    return {str(name): [int(chunk) for chunk in chunks] for name, chunks in payload.items()}


def _chunk_count(feature: str, valid: list[int]) -> int:
    match = _FRAMES.search(storage_stem(feature))
    return int(match.group(1)) // 33 if match else max(valid) + 1


def _work_items(domains: set[str]) -> list[dict]:
    items = []
    if "dl3dv" in domains:
        for name, chunks in _valid_map(os.environ["DL3DV_VALID_CHUNK_INDICES"]).items():
            if not any(chunk > 0 for chunk in chunks):
                continue
            feature = storage_join(os.environ["DL3DV_FEATURE_ROOT"], name)
            items.append({"domain": "dl3dv", "feature": feature, "chunks": _chunk_count(feature, chunks)})
    if "osp" in domains:
        valid = _valid_map(os.environ["OSP_VALID_CHUNK_INDICES"])
        seen = set()
        for line in read_text(os.environ["OSP_TRAIN_POOL"]).splitlines():
            feature = normalize_storage_path(line.strip())
            name = storage_basename(feature)
            if not line.strip() or name in seen or name not in valid:
                continue
            seen.add(name)
            if not any(chunk > 0 for chunk in valid[name]):
                continue
            items.append({"domain": "osp", "feature": feature, "chunks": _chunk_count(feature, valid[name])})
    for item in items:
        item["video_id"] = storage_stem(item["feature"])
    return items


def _assign(items: list[dict], world: int) -> list[list[dict]]:
    """Longest first onto the least loaded rank; deterministic given the item list."""

    loads = [0] * world
    buckets: list[list[dict]] = [[] for _ in range(world)]
    for item in sorted(items, key=lambda item: (-item["chunks"], item["domain"], item["video_id"])):
        rank = min(range(world), key=lambda index: (loads[index], index))
        buckets[rank].append(item)
        loads[rank] += item["chunks"]
    return buckets


def _s5cmd_cp(src: str, dst: str) -> None:
    for attempt in range(3):
        result = subprocess.run(["s5cmd", "cp", src, dst], capture_output=True, text=True, check=False)
        if result.returncode == 0:
            return
        time.sleep(5 * (attempt + 1))
    detail = (result.stderr or result.stdout or "").strip()
    raise RuntimeError(f"s5cmd cp {src} {dst} failed: {detail}")


def _process(feature, vae, da3, device, mode: str, config) -> dict:
    latents = feature["vae_latent"]
    chunks = int(latents.shape[0])
    poses = torch.as_tensor(feature["camera_pose_rel_video_c2w"], dtype=torch.float32).numpy().astype(np.float64)
    k_norm = torch.as_tensor(feature["camera_K_norm"], dtype=torch.float32).numpy()
    intrs = [[denormalize_intrinsics(k_norm[chunk, slot], HEIGHT, WIDTH) for slot in range(9)] for chunk in range(chunks)]
    info = {}
    if mode == "joint":
        rgbs = np.concatenate([anchor_frames(decode_chunk(vae, latents[chunk], device)) for chunk in range(chunks)])
        flat, info = joint_depth(da3, rgbs, poses.reshape(-1, 4, 4), [k for row in intrs for k in row], config)
        depth = flat.reshape(chunks, 9, *flat.shape[1:])
    else:
        stream = StreamingDepth(da3, config)
        depth = None
        for chunk in range(chunks):
            fresh, _ = stream.step(anchor_frames(decode_chunk(vae, latents[chunk], device)), poses[chunk], intrs[chunk])
            if depth is None:
                depth = np.empty((chunks, *fresh.shape), np.float32)
            depth[chunk] = fresh
    if not np.isfinite(depth).all():
        raise RuntimeError("non-finite DA3 depth")
    same = np.full((chunks, 2), np.nan, np.float32)
    prev_chunk = np.full((chunks, 2), np.nan, np.float32)
    previous = None
    for chunk in range(chunks):
        full = resize_depth(depth[chunk])
        k = intrs[chunk]
        same[chunk] = pair_agreement(full[0], poses[chunk, 0], k[0], full[8], poses[chunk, 8], k[8])
        if previous is not None:
            prev_chunk[chunk] = pair_agreement(full[4], poses[chunk, 4], k[4], *previous)
        previous = (full[4], poses[chunk, 4], k[4])
    valid = feature.get("camera_valid_mask")
    return {
        "depth": torch.from_numpy(depth.astype(np.float16)),
        "same_chunk": torch.from_numpy(same),
        "prev_chunk": torch.from_numpy(prev_chunk),
        "camera_valid": torch.as_tensor(valid).bool() if valid is not None else torch.ones(chunks, 9, dtype=torch.bool),
        "da3_window": int(info.get("window", 32)),
    }


def main() -> int:
    args = _parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
    world = args.num_shards * args.nproc
    global_rank = args.shard * args.nproc + args.rank
    if not (0 <= args.shard < args.num_shards and 0 <= args.rank < args.nproc):
        raise SystemExit(f"bad shard/rank {args.shard}/{args.num_shards} {args.rank}/{args.nproc}")
    domains = {name.strip() for name in args.domains.split(",") if name.strip()}
    items = _work_items(domains)
    assigned = _assign(items, world)[global_rank]
    done = set(list_storage_files(args.output_s3, suffix=".pt"))
    todo = [
        item for item in assigned
        if storage_join(args.output_s3, item["domain"], f"{item['video_id']}.pt") not in done
    ]
    if args.limit > 0:
        todo = todo[: args.limit]
    total_chunks = sum(item["chunks"] for item in todo)
    tag = f"[stream-depth r{global_rank:02d}/{world}]"
    print(
        f"{tag} videos={len(items)} assigned={len(assigned)} todo={len(todo)} chunks={total_chunks} "
        f"output={args.output_s3}",
        flush=True,
    )

    config = JointDepthConfig() if args.mode == "joint" else StreamDepthConfig()
    scratch = Path(args.scratch) / f"rank{global_rank:02d}"
    scratch.mkdir(parents=True, exist_ok=True)
    progress = scratch / f"progress-rank{global_rank:02d}.jsonl"
    progress_uri = storage_join(args.output_s3, "_progress", progress.name)
    if not todo:
        return 0

    device = torch.device("cuda")
    from diffusers import AutoencoderKLWan

    vae = AutoencoderKLWan.from_pretrained(args.vae).eval().to(device)
    vae.requires_grad_(False)
    da3 = load_da3(args.da3, device)

    def load(item):
        return load_torch_pt(item["feature"], map_location="cpu", weights_only=False)

    started = time.time()
    chunks_done = 0
    failures = 0
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(load, todo[0])
        for index, item in enumerate(todo):
            try:
                feature = pending.result()
            except Exception as error:  # noqa: BLE001 - one unreadable video must not stop the rank
                feature = None
                load_error = error
            pending = pool.submit(load, todo[index + 1]) if index + 1 < len(todo) else None
            record = {"domain": item["domain"], "video_id": item["video_id"], "chunks": item["chunks"]}
            try:
                if feature is None:
                    raise RuntimeError(f"load failed: {load_error}")
                video_start = time.time()
                payload = _process(feature, vae, da3, device, args.mode, config)
                payload.update(
                    {
                        "format": FORMAT if args.mode == "joint" else "stream_depth_v1",
                        "mode": args.mode,
                        "model": MODEL_NAME,
                        "config": asdict(config),
                        "feature": item["feature"],
                        "video_id": item["video_id"],
                        "domain": item["domain"],
                    }
                )
                local = scratch / f"{item['video_id']}.pt"
                torch.save(payload, local)
                _s5cmd_cp(str(local), storage_join(args.output_s3, item["domain"], local.name))
                local.unlink()
                chunks_done += int(payload["depth"].shape[0])
                same = payload["same_chunk"][:, 1].float()
                record.update(
                    event="video_done",
                    seconds=round(time.time() - video_start, 1),
                    same_chunk_agree5=round(float(same.nanmean()), 3),
                    prev_chunk_agree5=round(float(payload["prev_chunk"][:, 1].float().nanmean()), 3),
                )
            except Exception as error:  # noqa: BLE001 - logged and retried by resubmitting the shard
                failures += 1
                record.update(event="fail_video", error=str(error)[:300])
            del feature
            elapsed = time.time() - started
            rate = chunks_done / elapsed if elapsed > 0 else 0.0
            record.update(
                videos_done=index + 1,
                videos_todo=len(todo),
                chunks_done=chunks_done,
                chunks_todo=total_chunks,
                chunks_per_hour=round(rate * 3600, 1),
                eta_h=round((total_chunks - chunks_done) / rate / 3600, 2) if rate else None,
                failures=failures,
            )
            print(f"{tag} " + " ".join(f"{key}={value}" for key, value in record.items()), flush=True)
            with progress.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            try:
                _s5cmd_cp(str(progress), progress_uri)
            except RuntimeError as error:
                print(f"{tag} progress upload failed: {error}", flush=True)
    print(f"{tag} finish videos={len(todo)} failures={failures}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

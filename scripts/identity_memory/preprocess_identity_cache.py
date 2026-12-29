#!/usr/bin/env python3
"""Build identity memory4 for the Helios training set and upload each chunk.

Helios draws nine source latents, and long-term memory is built from all nine.
RGB is decoded from the feature latents. Depth is predicted with the same DA3
model that produced the training cameras. Each finished chunk is copied to the output cache before the next one starts.
A video is marked DONE once all chunks and the frozen catalog are available.

Training with ``memory_backend=identity_precomputed`` reads this directory.
The RepEncoder run does not: it still consumes the nine latents and cameras
from the original feature file.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np
import torch

from helios.dataset.lagernvs_sampling_contract import sample_lagernvs_views
from helios.dataset.storage_io import (
    is_s3_uri,
    load_torch_pt,
    normalize_storage_path,
    path_exists,
    read_json,
    read_text,
    storage_basename,
    storage_join,
    storage_stem,
)
from helios.identity_memory.contract import memory_cache_key, validate_memory4
from helios.identity_memory.preprocess_lib import (
    decode_latents,
    encode_canvases,
    identity_source_positions,
)
from helios.identity_memory.sources import (
    build_bank_from_source_frames,
    denormalize_intrinsics,
    render_four_targets,
)
from helios.identity_memory.ufm_match import load_ufmg, ufm_at_centers

def _format_name(source_count: int) -> str:
    return f"identity_memory4_src{int(source_count)}_v1"


def _publish_cache_file(src: str, dst: str) -> None:
    if not is_s3_uri(dst):
        destination = Path(dst)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            shutil.copyfile(src, temporary)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        return
    result = subprocess.run(["s5cmd", "cp", src, dst], capture_output=True, text=True)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(f"s5cmd cp {src} {dst} failed: {detail}")


def _valid_map(path: str) -> dict[str, list[int]]:
    payload = read_json(path)
    if isinstance(payload, dict) and "valid_chunk_indices" in payload:
        payload = payload["valid_chunk_indices"]
    if not isinstance(payload, dict):
        raise ValueError(f"valid chunk file {path} is not a mapping")
    return {str(name): [int(chunk) for chunk in chunks] for name, chunks in payload.items()}


def _eligible(chunks: list[int]) -> list[int]:
    return sorted({int(chunk) for chunk in chunks if int(chunk) > 0})


def _work_items(domains: set[str]) -> list[dict]:
    items = []
    if "dl3dv" in domains:
        valid = _valid_map(os.environ["DL3DV_VALID_CHUNK_INDICES"])
        for name, chunks in valid.items():
            eligible = _eligible(chunks)
            if not eligible:
                continue
            feature = storage_join(os.environ["DL3DV_FEATURE_ROOT"], name)
            items.append(
                {
                    "domain": "dl3dv",
                    "dataset_source": "dl3dv",
                    "feature": feature,
                    "video_id": storage_stem(feature),
                    "chunks": eligible,
                }
            )
    if "osp" in domains:
        valid = _valid_map(os.environ["OSP_VALID_CHUNK_INDICES"])
        seen = set()
        for line in read_text(os.environ["OSP_TRAIN_POOL"]).splitlines():
            line = line.strip()
            if not line:
                continue
            feature = normalize_storage_path(line)
            name = storage_basename(feature)
            if name in seen:
                continue
            seen.add(name)
            chunks = valid.get(name)
            if chunks is None:
                continue
            eligible = _eligible(chunks)
            if not eligible:
                continue
            items.append(
                {
                    "domain": "osp",
                    "dataset_source": "osp",
                    "feature": feature,
                    "video_id": storage_stem(feature),
                    "chunks": eligible,
                }
            )
    items.sort(key=lambda item: (item["domain"], item["video_id"]))
    return items


class Progress:
    def __init__(self, rank: int, world: int, videos: int, chunks: int, output_root: str):
        self.rank = rank
        self.world = world
        self.videos = videos
        self.chunks = chunks
        self.output_root = output_root
        self.started = time.time()
        self.videos_done = 0
        self.chunks_done = 0
        self.local = Path(os.environ.get("SCRATCH", "./cache/identity_memory")) / f"progress-rank{rank:03d}.jsonl"
        self.local.parent.mkdir(parents=True, exist_ok=True)
        self.remote = storage_join(output_root, "_progress", self.local.name)

    def emit(self, event: str, **fields) -> None:
        elapsed = time.time() - self.started
        rate = self.chunks_done / elapsed if elapsed > 0 and self.chunks_done else 0.0
        eta = (self.chunks - self.chunks_done) / rate if rate else None
        record = {
            "event": event,
            "rank": self.rank,
            "world": self.world,
            "videos_done": self.videos_done,
            "videos_total": self.videos,
            "chunks_done": self.chunks_done,
            "chunks_total": self.chunks,
            "elapsed_s": round(elapsed, 1),
            "chunks_per_hour": round(rate * 3600, 2),
            "eta_h": None if eta is None else round(eta / 3600, 2),
            **fields,
        }
        line = "[identity-cache] " + " ".join(f"{key}={value}" for key, value in record.items())
        print(line, flush=True)
        with self.local.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        _publish_cache_file(str(self.local), self.remote)


def _stub_da3_imports() -> None:
    for name in ("pycolmap",):
        try:
            __import__(name)
        except ImportError:
            sys.modules[name] = types.ModuleType(name)
    try:
        __import__("moviepy.editor")
    except ImportError:
        sys.modules.setdefault("moviepy", types.ModuleType("moviepy"))
        sys.modules["moviepy.editor"] = types.ModuleType("moviepy.editor")


def _load_da3(model_dir: str, device: torch.device):
    _stub_da3_imports()
    from depth_anything_3.api import DepthAnything3

    model = DepthAnything3.from_pretrained(model_dir)
    model.eval()
    model = model.to(device)
    return model


def _resize_depth(depth: np.ndarray, height: int, width: int) -> np.ndarray:
    tensor = torch.from_numpy(np.asarray(depth, np.float32))[None, None]
    resized = torch.nn.functional.interpolate(
        tensor, size=(height, width), mode="bilinear", align_corners=False
    )
    return resized[0, 0].numpy()


def _intrinsics_matrix(k_norm, height: int, width: int) -> np.ndarray:
    fx, fy, cx, cy = denormalize_intrinsics(k_norm, height, width)
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], np.float32)


def _predict_depth(da3, rgbs: list[np.ndarray], c2ws: list[np.ndarray], intrs: list[np.ndarray]) -> list[np.ndarray]:
    height, width = rgbs[0].shape[:2]
    extrinsics = np.stack([np.linalg.inv(np.asarray(pose, np.float64)) for pose in c2ws], 0)
    intrinsics = np.stack([_intrinsics_matrix(values, height, width) for values in intrs], 0)
    prediction = da3.inference(
        [np.asarray(rgb) for rgb in rgbs],
        extrinsics=extrinsics,
        intrinsics=intrinsics,
        align_to_input_ext_scale=True,
        infer_gs=False,
        use_ray_pose=False,
        ref_view_strategy="middle",
        process_res=504,
        process_res_method="upper_bound_resize",
        export_dir=None,
    )
    depth = np.asarray(prediction.depth)
    if depth.shape[0] != len(rgbs):
        raise RuntimeError(f"DA3 returned {depth.shape[0]} depths for {len(rgbs)} frames")
    return [_resize_depth(depth[index], height, width) for index in range(len(rgbs))]


def _subset_views(feature, selection, positions: list[int], height: int, width: int):
    poses = torch.as_tensor(feature["camera_pose_rel_video_c2w"], dtype=torch.float32).cpu().numpy()
    k_norm = torch.as_tensor(feature["camera_K_norm"], dtype=torch.float32).cpu().numpy()
    latent = torch.as_tensor(feature["vae_latent"])
    order = sorted(positions, key=lambda index: (int(selection.source_raw_frames[index]), index))
    rgbs_index = []
    c2ws = []
    intrs = []
    latents = []
    for index in order:
        chunk, slot = selection.source_indices[index]
        c2ws.append(np.asarray(poses[int(chunk), int(slot)], np.float32))
        intrs.append(denormalize_intrinsics(k_norm[int(chunk), int(slot)], height, width))
        latents.append(latent[int(chunk), :, int(slot)])
        rgbs_index.append(index)
    target_c2ws = []
    target_intrs = []
    for chunk, slot in selection.target_indices:
        target_c2ws.append(np.asarray(poses[int(chunk), int(slot)], np.float32))
        target_intrs.append(denormalize_intrinsics(k_norm[int(chunk), int(slot)], height, width))
    source_latents = torch.stack(latents, 1).contiguous()
    return source_latents, c2ws, intrs, target_c2ws, target_intrs


def _process_chunk(feature, selection, positions, vae, da3, matcher, device):
    latents, c2ws, intrs, target_c2ws, target_intrs = _subset_views(
        feature, selection, positions, 384, 640
    )
    rgbs = decode_latents(vae, latents, device)
    depths = _predict_depth(da3, rgbs, c2ws, intrs)

    def match_centers(src_rgb, tgt_rgb, xy):
        return ufm_at_centers(matcher, src_rgb, tgt_rgb, xy)

    bank = build_bank_from_source_frames(
        rgbs, depths, c2ws, intrs, match_centers=match_centers
    )
    canvases = render_four_targets(bank, target_c2ws, target_intrs)
    memory4 = encode_canvases(vae, canvases, device)
    validate_memory4(memory4)
    return memory4, len(bank.slots)


def _parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Set DL3DV_FEATURE_ROOT and DL3DV_VALID_CHUNK_INDICES for DL3DV, "
        "or OSP_TRAIN_POOL and OSP_VALID_CHUNK_INDICES for OSP.",
    )
    parser.add_argument(
        "--output-root", "--output-s3", default=os.environ.get("OUTPUT_S3"), required=not os.environ.get("OUTPUT_S3"),
        help="Local cache directory or S3 prefix.",
    )
    parser.add_argument("--vae", default=os.environ.get("VAE_DIR"), required=not os.environ.get("VAE_DIR"))
    parser.add_argument("--da3", default=os.environ.get("DA3_MODEL"), required=not os.environ.get("DA3_MODEL"))
    parser.add_argument("--ufmg", help="Local UFM-G model directory. Defaults to the UFM-G Hub model.")
    parser.add_argument("--source-count", type=int, default=int(os.environ.get("IDENTITY_SOURCE_COUNT", "9")))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rank", type=int, default=int(os.environ.get("RANK", "0")))
    parser.add_argument("--world-size", type=int, default=int(os.environ.get("WORLD_SIZE", "1")))
    parser.add_argument("--domains", default=os.environ.get("IDENTITY_DOMAINS", "dl3dv"))
    parser.add_argument("--limit", type=int, default=0, help="cap videos on this rank, 0 means all")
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


def main() -> int:
    args = _parse_args()
    if not 1 <= args.source_count <= 9:
        raise SystemExit("--source-count must be in 1..9")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    domains = {item.strip() for item in args.domains.split(",") if item.strip()}
    assigned = [
        item for index, item in enumerate(_work_items(domains))
        if index % args.world_size == args.rank
    ]
    if args.limit > 0:
        assigned = assigned[: args.limit]
    chunk_total = sum(len(item["chunks"]) for item in assigned)
    cache_format = _format_name(args.source_count)
    progress = Progress(args.rank, args.world_size, len(assigned), chunk_total, args.output_root)
    progress.emit(
        "start",
        domains=",".join(sorted(domains)),
        source_count=args.source_count,
        format=cache_format,
    )
    if not assigned:
        progress.emit("empty")
        return 0

    from diffusers import AutoencoderKLWan

    vae = AutoencoderKLWan.from_pretrained(args.vae).eval().to(device)
    vae.requires_grad_(False)
    da3 = _load_da3(args.da3, device)
    matcher = load_ufmg(device, args.ufmg)
    failures = 0
    local_root = Path(os.environ.get("SCRATCH", "./cache/identity_memory")) / f"rank{args.rank:03d}"
    local_root.mkdir(parents=True, exist_ok=True)

    for item in assigned:
        video_id = item["video_id"]
        done_uri = storage_join(args.output_root, video_id, "DONE")
        if path_exists(done_uri):
            progress.chunks_done += len(item["chunks"])
            progress.videos_done += 1
            progress.emit("skip_video", domain=item["domain"], video_id=video_id)
            continue
        try:
            feature = load_torch_pt(item["feature"], map_location="cpu", weights_only=False)
        except Exception as error:
            failures += 1
            progress.chunks_done += len(item["chunks"])
            progress.emit("fail_video", domain=item["domain"], video_id=video_id, error=str(error)[:300])
            continue
        catalog = []
        video_failed = False
        for chunk in item["chunks"]:
            counted = False
            try:
                rng = np.random.default_rng(
                    np.random.SeedSequence([args.seed, int(chunk), 0x49444E54])
                )
                selection = sample_lagernvs_views(
                    feature,
                    dataset_source=item["dataset_source"],
                    valid_target_chunks=(int(chunk),),
                    rng=rng,
                )
                positions = identity_source_positions(
                    selection.source_raw_frames, args.source_count
                )
                payload = selection.to_jsonable()
                payload["identity_source_positions"] = positions
                payload["identity_source_count"] = args.source_count
                payload["format"] = cache_format
                remote_name = f"{memory_cache_key(selection.source_indices, selection.target_chunk)}.pt"
                remote = storage_join(args.output_root, video_id, remote_name)
                if not path_exists(remote):
                    memory4, slots = _process_chunk(
                        feature, selection, positions, vae, da3, matcher, device
                    )
                    local = local_root / video_id / remote_name
                    local.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "format": cache_format,
                            "memory4": memory4,
                            "source_indices": torch.as_tensor(
                                selection.source_indices, dtype=torch.int64
                            ),
                            "target_chunk": int(selection.target_chunk),
                            "target_indices": torch.as_tensor(
                                selection.target_indices, dtype=torch.int64
                            ),
                            "identity_source_positions": positions,
                            "identity_source_count": args.source_count,
                        },
                        local,
                    )
                    _publish_cache_file(str(local), remote)
                    local.unlink()
                    progress.chunks_done += 1
                    counted = True
                    progress.emit(
                        "chunk",
                        domain=item["domain"],
                        video_id=video_id,
                        chunk=int(chunk),
                        slots=slots,
                        remote=remote,
                    )
                else:
                    progress.chunks_done += 1
                    counted = True
                    progress.emit(
                        "skip_chunk",
                        domain=item["domain"],
                        video_id=video_id,
                        chunk=int(chunk),
                        remote=remote,
                    )
                catalog.append(payload)
            except Exception as error:
                video_failed = True
                failures += 1
                if not counted:
                    progress.chunks_done += 1
                progress.emit(
                    "fail_chunk",
                    domain=item["domain"],
                    video_id=video_id,
                    chunk=int(chunk),
                    error=str(error)[:300],
                )
        del feature
        if video_failed or not catalog:
            progress.emit("video_incomplete", domain=item["domain"], video_id=video_id, kept=len(catalog))
            continue
        catalog_path = local_root / video_id / "frozen_selections.json"
        catalog_path.parent.mkdir(parents=True, exist_ok=True)
        catalog_path.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
        _publish_cache_file(str(catalog_path), storage_join(args.output_root, video_id, "frozen_selections.json"))
        done_path = local_root / video_id / "DONE"
        done_path.write_text(cache_format + "\n", encoding="utf-8")
        _publish_cache_file(str(done_path), done_uri)
        progress.videos_done += 1
        progress.emit("video_done", domain=item["domain"], video_id=video_id, chunks=len(catalog))
    progress.emit("finish", failures=failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

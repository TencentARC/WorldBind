#!/usr/bin/env python3
"""Precompute surfel-history memory4 for every Helios training video.

One directory per video, ``{output}/{video_id}/``, with no domain folder:

- ``frozen_selections.json``: the frozen nine-source draw, plus scale and coverage
- ``c{chunk}_{sha1}.pt``: memory4 and the same sidecar fields
- ``DONE``: written last; a rerun skips a video that already has it

The main surfel map is causal. Source views that are not in that history are
written on a fork and discarded. Videos are split with the streaming-depth
assignment, balanced by chunk count.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import preprocess_stream_depth as depth_prep

from helios.dataset.storage_io import (
    list_storage_files,
    load_torch_pt,
    storage_basename,
    storage_join,
)
from helios.identity_memory.stream_memory import (
    FORMAT,
    process_video,
    slots_from_count,
)


def _parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Set DL3DV_FEATURE_ROOT and DL3DV_VALID_CHUNK_INDICES for DL3DV, "
        "or OSP_TRAIN_POOL and OSP_VALID_CHUNK_INDICES for OSP.",
    )
    parser.add_argument("--output-s3", default=os.environ.get("OUTPUT_S3"))
    parser.add_argument("--depth-s3", default=os.environ.get("DEPTH_S3"))
    parser.add_argument("--vae", default=os.environ.get("VAE_DIR"))
    parser.add_argument("--domains", default=os.environ.get("MEMORY_DOMAINS", "dl3dv"))
    parser.add_argument("--shard", type=int, default=int(os.environ.get("SHARD", "0")))
    parser.add_argument("--num-shards", type=int, default=int(os.environ.get("NUM_SHARDS", "1")))
    parser.add_argument("--rank", type=int, default=int(os.environ.get("LOCAL_RANK", "0")))
    parser.add_argument("--nproc", type=int, default=int(os.environ.get("GPU_COUNT", "1")))
    parser.add_argument("--limit", type=int, default=int(os.environ.get("LIMIT", "0")), help="videos per rank, 0 = all")
    parser.add_argument("--write-anchors", type=int, default=int(os.environ.get("WRITE_ANCHORS", "3")))
    parser.add_argument("--scratch", default=os.environ.get("SCRATCH", "./cache/stream_memory"))
    parser.add_argument("--assign-only", action="store_true", help="print the rank assignment and exit")
    args = parser.parse_args()
    if not args.assign_only and not (args.output_s3 and args.depth_s3 and args.vae):
        parser.error("--output-s3, --depth-s3 and --vae are required for cache generation")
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


def _items(domains: set[str]) -> list[dict]:
    raw = depth_prep._work_items(domains)
    maps = {}
    if "dl3dv" in domains:
        maps["dl3dv"] = depth_prep._valid_map(os.environ["DL3DV_VALID_CHUNK_INDICES"])
    if "osp" in domains:
        maps["osp"] = depth_prep._valid_map(os.environ["OSP_VALID_CHUNK_INDICES"])
    items = []
    for item in raw:
        name = storage_basename(item["feature"])
        eligible = [int(chunk) for chunk in maps[item["domain"]][name] if int(chunk) > 0]
        copied = dict(item)
        copied["eligible"] = eligible
        items.append(copied)
    return items


def _s5cmd_cp(src: str, dst: str) -> None:
    result = None
    for attempt in range(3):
        result = subprocess.run(["s5cmd", "cp", src, dst], capture_output=True, text=True, check=False)
        if result.returncode == 0:
            return
        time.sleep(5 * (attempt + 1))
    detail = (result.stderr or result.stdout or "").strip() if result is not None else ""
    raise RuntimeError(f"s5cmd cp {src} {dst} failed: {detail}")


def _print_assignment(items: list[dict], world: int) -> int:
    buckets = depth_prep._assign(items, world)
    seen: list[str] = []
    loads = []
    for rank, bucket in enumerate(buckets):
        ids = [item["video_id"] for item in bucket]
        chunks = sum(int(item["chunks"]) for item in bucket)
        loads.append(chunks)
        seen.extend(ids)
        print(f"rank {rank:02d} videos={len(bucket)} chunks={chunks}", flush=True)
    overlap = len(seen) - len(set(seen))
    print(
        f"videos={len(items)} covered={len(set(seen))} overlap={overlap} "
        f"chunk_min={min(loads)} chunk_max={max(loads)} chunk_total={sum(loads)}",
        flush=True,
    )
    if overlap or len(set(seen)) != len(items):
        print("assignment does not cover each video once", flush=True)
        return 1
    return 0


def _load_pair(item: dict, depth_root: str):
    feature = load_torch_pt(item["feature"], map_location="cpu", weights_only=False)
    depth_uri = storage_join(depth_root, item["domain"], f"{item['video_id']}.pt")
    depth = load_torch_pt(depth_uri, map_location="cpu", weights_only=False)
    return feature, depth


def _write_local(directory: Path, result) -> None:
    if not result.catalog:
        raise RuntimeError("refusing to write an empty catalog")
    directory.mkdir(parents=True, exist_ok=True)
    catalog = directory / "frozen_selections.json"
    catalog.write_text(json.dumps(result.catalog, indent=2) + "\n", encoding="utf-8")
    for key, payload in result.sidecars.items():
        torch.save(payload, directory / f"{key}.pt")


def main() -> int:
    args = _parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
    domains = {name.strip() for name in args.domains.split(",") if name.strip()}
    items = _items(domains)
    world = args.num_shards * args.nproc
    if args.assign_only:
        if world < 1:
            raise SystemExit("world size must be positive")
        return _print_assignment(items, world)
    if not (0 <= args.shard < args.num_shards and 0 <= args.rank < args.nproc):
        raise SystemExit(f"bad shard/rank {args.shard}/{args.num_shards} {args.rank}/{args.nproc}")
    write_slots = slots_from_count(args.write_anchors)
    global_rank = args.shard * args.nproc + args.rank
    assigned = depth_prep._assign(items, world)[global_rank]
    done = set(list_storage_files(args.output_s3, suffix="/DONE"))
    todo = [
        item for item in assigned
        if storage_join(args.output_s3, item["video_id"], "DONE") not in done
    ]
    if args.limit > 0:
        todo = todo[: args.limit]
    total_chunks = sum(int(item["chunks"]) for item in todo)
    tag = f"[stream-memory r{global_rank:02d}/{world}]"
    print(
        f"{tag} videos={len(items)} assigned={len(assigned)} todo={len(todo)} chunks={total_chunks} "
        f"anchors={args.write_anchors} output={args.output_s3}",
        flush=True,
    )
    scratch = Path(args.scratch) / f"rank{global_rank:02d}"
    scratch.mkdir(parents=True, exist_ok=True)
    progress = scratch / f"progress-rank{global_rank:02d}.jsonl"
    progress_uri = storage_join(args.output_s3, "_progress", progress.name)
    if not todo:
        return 0

    device = torch.device("cuda")
    from diffusers import AutoencoderKLWan

    from helios.identity_memory.ufm_match import load_ufmg, ufm_dense_flow

    vae = AutoencoderKLWan.from_pretrained(args.vae).eval().to(device)
    vae.requires_grad_(False)
    flow_fn = ufm_dense_flow(load_ufmg(device))

    started = time.time()
    chunks_done = 0
    failures = 0
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(_load_pair, todo[0], args.depth_s3)
        for index, item in enumerate(todo):
            feature = depth = None
            try:
                feature, depth = pending.result()
                load_error = None
            except Exception as error:  # noqa: BLE001 - one unreadable video must not stop the rank
                load_error = error
            if index + 1 < len(todo):
                pending = pool.submit(_load_pair, todo[index + 1], args.depth_s3)
            record = {
                "domain": item["domain"],
                "video_id": item["video_id"],
                "chunks": item["chunks"],
                "eligible": len(item["eligible"]),
            }
            local = scratch / item["video_id"]
            try:
                if feature is None or depth is None:
                    raise RuntimeError(f"load failed: {load_error}")
                video_started = time.perf_counter()
                result = process_video(
                    feature, depth, flow_fn, vae, device,
                    video_id=item["video_id"], domain=item["domain"], eligible=item["eligible"],
                    write_slots=write_slots,
                )
                if not result.catalog:
                    detail = result.skipped[0]["error"] if result.skipped else "no eligible targets"
                    raise RuntimeError(f"no catalog entries: {detail}")
                if local.exists():
                    _remove_tree(local)
                _write_local(local, result)
                remote = storage_join(args.output_s3, item["video_id"])
                upload_started = time.perf_counter()
                _s5cmd_cp(f"{local}/*", remote.rstrip("/") + "/")
                done_path = local / "DONE"
                done_path.write_text(FORMAT + "\n", encoding="utf-8")
                _s5cmd_cp(str(done_path), storage_join(remote, "DONE"))
                upload_s = time.perf_counter() - upload_started
                _remove_tree(local)
                chunks_done += int(result.timings["chunks"])
                record.update(
                    {
                        "event": "video_done",
                        "seconds": round(time.perf_counter() - video_started, 1),
                        "skipped": len(result.skipped),
                        "scale": round(result.scale, 4),
                        "scaled_median": round(result.scaled_median, 3),
                        "surfels": result.surfels,
                        "peak_gib": round(result.peak_bytes / (1024 ** 3), 2),
                        "upload_s": round(upload_s, 1),
                    }
                )
                record.update(
                    {
                        key: round(float(value), 1)
                        for key, value in result.timings.items()
                        if key not in record
                    }
                )
            except Exception as error:  # noqa: BLE001 - logged and retried by resubmitting the shard
                failures += 1
                record.update(event="fail_video", error=str(error)[:300])
                if local.exists():
                    _remove_tree(local)
            del feature, depth
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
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


def _remove_tree(path: Path) -> None:
    if not path.exists():
        return
    for child in sorted(path.glob("*"), reverse=True):
        child.unlink()
    path.rmdir()


if __name__ == "__main__":
    sys.exit(main())

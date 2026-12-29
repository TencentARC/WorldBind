"""Causal surfel history, plus the sample's missing source views, as memory4.

The main map is written in time order. Source views that are not already in
that history are written only onto ``SurfelMap.fork()``, so a future frame
used for one target cannot leak into later targets. Four target canvases are
encoded with the Wan VAE into the ``identity_precomputed`` memory4 contract.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from helios.identity_memory.contract import memory_cache_key, validate_memory4
from helios.identity_memory.depth_scale import chunk_scale_factors
from helios.identity_memory.preprocess_lib import (
    decode_latents,
    downsample_masks,
    encode_canvases,
    freeze_feature_selections,
)
from helios.identity_memory.sources import denormalize_intrinsics
from helios.identity_memory.stream_depth import (
    HEIGHT,
    WIDTH,
    anchor_frames,
    decode_chunk,
    resize_depth,
)
from helios.identity_memory.surfel_map import SurfelConfig, SurfelMap

FORMAT = "identity_memory4_surfel_history_v2"
TARGET_SLOTS = (2, 4, 6, 8)
# DL3DV ``camera_K_norm`` holds DA3 pixel intrinsics at 504x308 divided by the 640x384 frame size.
DA3_WIDTH, DA3_HEIGHT = 504, 308
INTRINSICS_FEATURE = "feature"
INTRINSICS_DA3 = "da3_504"
SPARSE_SLOTS = (0, 4, 8)
DENSE_SLOTS = tuple(range(9))
MODE_HISTORY_SOURCES = "history_sources"
MODE_HISTORY_ONLY = "history_only"
MODE_SOURCES_ONLY = "sources_only"
MODES = (MODE_HISTORY_SOURCES, MODE_HISTORY_ONLY, MODE_SOURCES_ONLY)


def slots_from_count(count: int) -> tuple[int, ...]:
    """Anchors written into the main map. Only the two densities under test."""

    if int(count) == 3:
        return SPARSE_SLOTS
    if int(count) == 9:
        return DENSE_SLOTS
    raise ValueError(f"write anchors must be 3 or 9, got {count}")


def normalization_scale(depth0: np.ndarray) -> tuple[float, float]:
    """``s = 1 / median`` of chunk 0's finite positive depth, and the scaled median."""

    values = np.asarray(depth0, np.float32).reshape(-1)
    keep = np.isfinite(values) & (values > 1e-4)
    if not bool(keep.any()):
        raise RuntimeError("chunk 0 depth has no valid pixels")
    median = float(np.median(values[keep]))
    if median <= 0:
        raise RuntimeError(f"chunk 0 median depth must be positive, got {median}")
    scale = 1.0 / median
    return scale, median * scale


def scaled_c2w(pose, scale: float) -> np.ndarray:
    """Scale the translation. Rotation stays in the feature camera frame."""

    out = np.array(pose, dtype=np.float64, copy=True)
    if out.shape != (4, 4):
        raise ValueError(f"c2w must be 4x4, got {out.shape}")
    out[:3, 3] *= float(scale)
    return out


def extra_views(selection: dict, written: set[tuple[int, int]], valid: np.ndarray, target_chunk: int):
    """Source views missing from ``written``, sorted by raw frame.

    Each item is ``(raw_frame, chunk, slot, kind)`` with kind in
    ``future`` / ``same`` / ``past``. Invalid cameras are left out.
    """

    sources = selection["source_indices"]
    raws = selection["source_raw_frames"]
    if len(sources) != 9 or len(raws) != len(sources):
        raise ValueError(f"expected 9 aligned source views, got {len(sources)} and {len(raws)}")
    extras = []
    seen = set()
    for pair, raw in zip(sources, raws):
        chunk, slot = int(pair[0]), int(pair[1])
        if not (0 <= chunk < valid.shape[0] and 0 <= slot < valid.shape[1]):
            raise IndexError(f"source {(chunk, slot)} is outside valid mask {valid.shape}")
        key = (chunk, slot)
        if key in written or key in seen or not bool(valid[chunk, slot]):
            continue
        seen.add(key)
        if chunk > target_chunk:
            kind = "future"
        elif chunk == target_chunk:
            kind = "same"
        else:
            kind = "past"
        extras.append((int(raw), chunk, slot, kind))
    extras.sort()
    return extras


def masked_psnr(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> float:
    """PSNR over ``mask`` pixels, all color channels. Empty mask is NaN."""

    pred = np.asarray(pred)
    gt = np.asarray(gt)
    mask = np.asarray(mask, dtype=bool)
    if pred.shape[:2] != gt.shape[:2] or mask.shape != pred.shape[:2]:
        raise ValueError(f"psnr shapes pred={pred.shape} gt={gt.shape} mask={mask.shape}")
    if not bool(mask.any()):
        return float("nan")
    err = pred.astype(np.float64) - gt.astype(np.float64)
    mse = float(np.square(err)[mask].mean())
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


@dataclass
class PreparedVideo:
    video_id: str
    domain: str
    chunks: int
    anchors: list[np.ndarray]
    depth: np.ndarray
    poses: np.ndarray
    k_norm: np.ndarray
    valid: np.ndarray
    selections: list[dict]
    scale: float
    scaled_median: float
    same_chunk: np.ndarray | None
    decode_s: float
    # Per-chunk factor from ``depth_scale.chunk_scale_factors``; chunk 0 is 1.
    chunk_scale: np.ndarray | None = None
    # ``(chunk, slot) -> (c2w, intr, depth factor)`` from ``pose_refine.refine_prepared``.
    refined: dict | None = None


@dataclass
class VideoResult:
    catalog: list[dict] = field(default_factory=list)
    sidecars: dict[str, dict] = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    per_chunk: list[dict] = field(default_factory=list)
    captures: dict[int, list[dict]] = field(default_factory=dict)
    surfels: int = 0
    peak_bytes: int = 0
    skipped: list[dict] = field(default_factory=list)
    scale: float = 1.0
    scaled_median: float = 1.0


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _as_numpy_depth(depth_payload) -> np.ndarray:
    depth = torch.as_tensor(depth_payload["depth"]).detach().cpu()
    if depth.ndim != 4 or int(depth.shape[1]) != 9:
        raise RuntimeError(f"stream depth must be [C,9,H,W], got {tuple(depth.shape)}")
    return depth.to(dtype=torch.float16).numpy()


def prepare_video(
    feature, depth_payload, vae, device, *, video_id: str, domain: str, eligible: list[int], seed: int = 42,
    correct_scale: bool = True,
) -> PreparedVideo:
    """Decode every chunk, freeze the training draws, and compute the depth scale."""

    device = torch.device(device)
    latents = torch.as_tensor(feature["vae_latent"])
    poses = torch.as_tensor(feature["camera_pose_rel_video_c2w"], dtype=torch.float32).cpu().numpy()
    k_norm = torch.as_tensor(feature["camera_K_norm"], dtype=torch.float32).cpu().numpy()
    valid = torch.as_tensor(feature["camera_valid_mask"]).bool().cpu().numpy()
    depth = _as_numpy_depth(depth_payload)
    chunks = int(latents.shape[0])
    if int(depth.shape[0]) != chunks or int(poses.shape[0]) != chunks or int(valid.shape[0]) != chunks:
        raise RuntimeError(
            f"{video_id} chunk count mismatch feature={chunks} depth={int(depth.shape[0])} "
            f"poses={int(poses.shape[0])} valid={int(valid.shape[0])}"
        )
    if poses.shape[1:] != (9, 4, 4) or k_norm.shape[:2] != (chunks, 9) or valid.shape[1] != 9:
        raise RuntimeError(f"{video_id} camera tensors are not [C,9,...]")
    if str(depth_payload.get("video_id")) != str(video_id):
        raise RuntimeError(f"{video_id} depth file belongs to {depth_payload.get('video_id')}")
    if str(depth_payload.get("domain", domain)) != str(domain):
        raise RuntimeError(f"{video_id} depth domain {depth_payload.get('domain')} != {domain}")

    kept = [int(chunk) for chunk in eligible if 0 < int(chunk) < chunks]
    selections = freeze_feature_selections(feature, dataset_source=domain, seed=int(seed), chunks=kept)
    scale, scaled_median = normalization_scale(depth[0])
    chunk_scale = np.ones(chunks, np.float64)
    if correct_scale:
        chunk_scale, _records = chunk_scale_factors(depth, poses, k_norm, valid)
    same = depth_payload.get("same_chunk")
    same_chunk = None if same is None else torch.as_tensor(same, dtype=torch.float32).cpu().numpy()

    _sync(device)
    started = time.perf_counter()
    anchors = [anchor_frames(decode_chunk(vae, latents[chunk], device)) for chunk in range(chunks)]
    _sync(device)
    return PreparedVideo(
        video_id=str(video_id),
        domain=str(domain),
        chunks=chunks,
        anchors=anchors,
        depth=depth,
        poses=poses,
        k_norm=k_norm,
        valid=valid,
        selections=selections,
        scale=scale,
        scaled_median=scaled_median,
        same_chunk=same_chunk,
        decode_s=time.perf_counter() - started,
        chunk_scale=chunk_scale,
    )


def da3_intrinsics_refined(prepared: PreparedVideo) -> dict:
    """``prepared.refined`` with every anchor's intrinsics rescaled per axis from 504x308 to 640x384."""

    sx, sy = WIDTH / DA3_WIDTH, HEIGHT / DA3_HEIGHT
    out = {}
    for chunk in range(prepared.chunks):
        for slot in range(prepared.valid.shape[1]):
            if not prepared.valid[chunk, slot]:
                continue
            fx, fy, cx, cy = (float(v) for v in denormalize_intrinsics(prepared.k_norm[chunk, slot], HEIGHT, WIDTH))
            intr = np.asarray([fx * sx, fy * sy, cx * sx, cy * sy], np.float64)
            out[(chunk, slot)] = (scaled_c2w(prepared.poses[chunk, slot], prepared.scale), intr, 1.0)
    return out


def _view_arrays(prepared: PreparedVideo, chunk: int, slot: int):
    rgb = np.ascontiguousarray(prepared.anchors[chunk][slot])
    depth = resize_depth(np.asarray(prepared.depth[chunk, slot], np.float32))
    factor = 1.0 if prepared.chunk_scale is None else float(prepared.chunk_scale[chunk])
    depth = np.ascontiguousarray(depth * np.float32(prepared.scale * factor))
    pose = scaled_c2w(prepared.poses[chunk, slot], prepared.scale)
    intr = denormalize_intrinsics(prepared.k_norm[chunk, slot], HEIGHT, WIDTH)
    if prepared.refined is not None and (chunk, slot) in prepared.refined:
        pose, refined_intr, factor = prepared.refined[(chunk, slot)]
        depth = np.ascontiguousarray(depth * np.float32(factor))
        intr = np.asarray(refined_intr, np.float64).reshape(4)
    return rgb, depth, pose, intr


def _write_view(memory: SurfelMap, prepared: PreparedVideo, chunk: int, slot: int) -> dict:
    rgb, depth, pose, intr = _view_arrays(prepared, chunk, slot)
    return memory.write(rgb, depth, pose, intr)


def _count_kinds(extras) -> dict[str, int]:
    counts = {"future": 0, "same": 0, "past": 0}
    for _raw, _chunk, _slot, kind in extras:
        counts[kind] += 1
    return counts


def _render_target(
    prepared,
    memory,
    selection,
    *,
    encode,
    measure_psnr,
    vae,
    device,
    extras,
    history_frames,
    fork_s,
    extra_s,
    read_all_slots: bool = False,
    inpaint_holes: bool = False,
):
    chunk = int(selection["target_chunk"])
    expected = [[chunk, slot] for slot in TARGET_SLOTS]
    got = [[int(pair[0]), int(pair[1])] for pair in selection["target_indices"]]
    if got != expected:
        raise RuntimeError(f"target {chunk} indices {got} are not slots {TARGET_SLOTS}")
    reads = []
    reads9 = []
    _sync(device)
    read_started = time.perf_counter()
    if read_all_slots:
        by_slot: dict[int, dict] = {}
        for slot in DENSE_SLOTS:
            if not bool(prepared.valid[chunk, slot]):
                raise RuntimeError(f"target {(chunk, slot)} camera is invalid")
            _rgb, _depth, pose, intr = _view_arrays(prepared, chunk, slot)
            result = memory.read(pose, intr)
            mask = np.asarray(result["mask"], dtype=bool)
            rgb = np.asarray(result["rgb"], dtype=np.uint8)
            gt = np.ascontiguousarray(prepared.anchors[chunk][slot])
            item = {"rgb": rgb, "mask": mask, "gt": gt, "slot": slot, "read_ms": float(result["read_ms"])}
            reads9.append(item)
            by_slot[slot] = item
        reads = [by_slot[slot] for slot in TARGET_SLOTS]
    else:
        for target_chunk, slot in got:
            if not bool(prepared.valid[target_chunk, slot]):
                raise RuntimeError(f"target {(target_chunk, slot)} camera is invalid")
            _rgb, _depth, pose, intr = _view_arrays(prepared, target_chunk, slot)
            result = memory.read(pose, intr)
            mask = np.asarray(result["mask"], dtype=bool)
            rgb = np.asarray(result["rgb"], dtype=np.uint8)
            gt = np.ascontiguousarray(prepared.anchors[target_chunk][slot])
            reads.append({"rgb": rgb, "mask": mask, "gt": gt, "slot": slot, "read_ms": float(result["read_ms"])})
    _sync(device)
    read_s = time.perf_counter() - read_started
    coverage = [float(item["mask"].mean()) for item in reads]
    coverage9 = [float(item["mask"].mean()) for item in reads9] if reads9 else None
    psnr_read = [masked_psnr(item["rgb"], item["gt"], item["mask"]) for item in reads]
    decoded = None
    encode_s = 0.0
    memory4 = None
    memory9 = None
    mask4 = None
    mask9 = None
    if encode:
        _sync(device)
        encode_started = time.perf_counter()
        if read_all_slots:
            canvases9 = [item["rgb"] for item in reads9]
            masks9 = [item["mask"] for item in reads9]
            memory9 = encode_canvases(vae, canvases9, device, masks=masks9, inpaint_holes=inpaint_holes)
            mask9 = downsample_masks(masks9)
            memory4 = validate_memory4(memory9[:, list(TARGET_SLOTS), :, :].contiguous())
            mask4 = mask9[:, list(TARGET_SLOTS), :, :].contiguous()
        else:
            canvases4 = [item["rgb"] for item in reads]
            masks4 = [item["mask"] for item in reads]
            memory4 = validate_memory4(
                encode_canvases(vae, canvases4, device, masks=masks4, inpaint_holes=inpaint_holes)
            )
            mask4 = downsample_masks(masks4)
        _sync(device)
        encode_s = time.perf_counter() - encode_started
        if measure_psnr:
            decoded = decode_latents(vae, memory4, device)
    psnr_memory4 = None
    if decoded is not None:
        psnr_memory4 = [masked_psnr(frame, item["gt"], item["mask"]) for frame, item in zip(decoded, reads)]
    known = [bool(value) for value in selection["target_known_mask"]]
    return {
        "reads": reads,
        "reads9": reads9 if reads9 else None,
        "decoded": decoded,
        "memory4": memory4,
        "memory9": memory9,
        "mask4": mask4,
        "mask9": mask9,
        "coverage": coverage,
        "coverage9": coverage9,
        "psnr_read": psnr_read,
        "psnr_memory4": psnr_memory4,
        "known": known,
        "history_frames": int(history_frames),
        "fork_s": float(fork_s),
        "extra_s": float(extra_s),
        "read_s": float(read_s),
        "encode_s": float(encode_s),
        "surfels": int(memory.size),
        "extras": extras,
    }


def _catalog_entry(selection: dict, prepared: PreparedVideo, rendered: dict) -> dict:
    counts = _count_kinds(rendered["extras"])
    entry = dict(selection)
    entry.update(
        {
            "format": FORMAT,
            "scale": float(prepared.scale),
            "coverage": [float(value) for value in rendered["coverage"]],
            "history_frames": int(rendered["history_frames"]),
            "extra_frames": len(rendered["extras"]),
            "extra_future": int(counts["future"]),
            "extra_same_chunk": int(counts["same"]),
            "extra_past": int(counts["past"]),
        }
    )
    if rendered.get("coverage9") is not None:
        entry["coverage9"] = [float(value) for value in rendered["coverage9"]]
    return entry


def _sidecar(entry: dict, rendered: dict) -> dict:
    memory4 = rendered["memory4"]
    out = {
        "memory4": memory4.detach().to(device="cpu", dtype=torch.float32).contiguous(),
        "source_indices": torch.as_tensor(entry["source_indices"], dtype=torch.int64),
        "target_chunk": int(entry["target_chunk"]),
        "target_indices": torch.as_tensor(entry["target_indices"], dtype=torch.int64),
        "format": FORMAT,
        "scale": float(entry["scale"]),
        "coverage": list(entry["coverage"]),
        "history_frames": int(entry["history_frames"]),
        "extra_frames": int(entry["extra_frames"]),
        "extra_future": int(entry["extra_future"]),
        "extra_same_chunk": int(entry["extra_same_chunk"]),
        "extra_past": int(entry["extra_past"]),
    }
    if rendered.get("mask4") is not None:
        out["mask4"] = rendered["mask4"].detach().to(device="cpu", dtype=torch.float16).contiguous()
    if rendered.get("memory9") is not None:
        out["memory9"] = rendered["memory9"].detach().to(device="cpu", dtype=torch.float32).contiguous()
    if rendered.get("mask9") is not None:
        out["mask9"] = rendered["mask9"].detach().to(device="cpu", dtype=torch.float16).contiguous()
    if entry.get("coverage9") is not None:
        out["coverage9"] = list(entry["coverage9"])
    return out


def run_prepared(
    prepared: PreparedVideo,
    flow_fn,
    vae,
    device,
    *,
    mode: str = MODE_HISTORY_SOURCES,
    write_slots: tuple[int, ...] = SPARSE_SLOTS,
    encode: bool = True,
    measure_psnr: bool = False,
    capture_chunks: set[int] | None = None,
    config: SurfelConfig | None = None,
    read_all_slots: bool = False,
    inpaint_holes: bool = False,
) -> VideoResult:
    """Walk one prepared video. ``sources_only`` never touches a causal map."""

    config = config or SurfelConfig()
    if mode not in MODES:
        raise ValueError(f"unknown memory mode {mode!r}")
    slots = tuple(int(slot) for slot in write_slots)
    if slots not in (SPARSE_SLOTS, DENSE_SLOTS):
        raise ValueError(f"write slots must be {SPARSE_SLOTS} or {DENSE_SLOTS}, got {slots}")
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    by_chunk: dict[int, dict] = {}
    for selection in prepared.selections:
        chunk = int(selection["target_chunk"])
        if chunk in by_chunk:
            raise RuntimeError(f"{prepared.video_id} has two frozen draws for chunk {chunk}")
        by_chunk[chunk] = selection

    main = None if mode == MODE_SOURCES_ONLY else SurfelMap(flow_fn, HEIGHT, WIDTH, config, device=device)
    written: set[tuple[int, int]] = set()
    result = VideoResult(scale=float(prepared.scale), scaled_median=float(prepared.scaled_median))
    totals = {"write_s": 0.0, "fork_s": 0.0, "extra_s": 0.0, "read_s": 0.0, "encode_s": 0.0}

    for chunk in range(prepared.chunks):
        record = {"chunk": chunk, "target": chunk in by_chunk, "write_s": 0.0, "surfels": 0}
        if chunk in by_chunk:
            try:
                rendered = _one_target(
                    prepared, main, written, by_chunk[chunk], flow_fn, vae, device,
                    mode=mode, encode=encode, measure_psnr=measure_psnr, config=config,
                    read_all_slots=read_all_slots, inpaint_holes=inpaint_holes,
                )
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as error:  # noqa: BLE001 - one target must not drop the rest of the video
                result.skipped.append({"target_chunk": chunk, "error": str(error)[:300]})
                rendered = None
            if rendered is not None:
                entry = _catalog_entry(by_chunk[chunk], prepared, rendered)
                if encode:
                    key = memory_cache_key(entry["source_indices"], chunk)
                    result.catalog.append(entry)
                    result.sidecars[key] = _sidecar(entry, rendered)
                for name in ("fork_s", "extra_s", "read_s", "encode_s"):
                    totals[name] += float(rendered[name])
                record.update(
                    {
                        "fork_s": rendered["fork_s"],
                        "extra_s": rendered["extra_s"],
                        "read_s": rendered["read_s"],
                        "encode_s": rendered["encode_s"],
                        "coverage": rendered["coverage"],
                        "psnr_read": rendered["psnr_read"],
                        "psnr_memory4": rendered["psnr_memory4"],
                        "history_frames": rendered["history_frames"],
                        "extra_frames": len(rendered["extras"]),
                        "extra_future": _count_kinds(rendered["extras"])["future"],
                        "extra_same_chunk": _count_kinds(rendered["extras"])["same"],
                        "extra_past": _count_kinds(rendered["extras"])["past"],
                        "known": rendered["known"],
                        "read_surfels": rendered["surfels"],
                        "mode_name": by_chunk[chunk].get("mode"),
                    }
                )
                if capture_chunks is not None and chunk in capture_chunks:
                    result.captures[chunk] = _capture_rows(rendered)
        if main is not None:
            _sync(device)
            started = time.perf_counter()
            for slot in slots:
                if not bool(prepared.valid[chunk, slot]):
                    continue
                _write_view(main, prepared, chunk, slot)
                written.add((chunk, slot))
            _sync(device)
            record["write_s"] = time.perf_counter() - started
            record["surfels"] = int(main.size)
            totals["write_s"] += record["write_s"]
        result.per_chunk.append(record)

    result.surfels = 0 if main is None else int(main.size)
    result.peak_bytes = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    result.timings = {
        "decode_s": float(prepared.decode_s),
        "chunks": int(prepared.chunks),
        "targets": int(len(result.catalog) if encode else sum(1 for row in result.per_chunk if row.get("coverage"))),
        **totals,
    }
    del main
    return result


def _one_target(
    prepared,
    main,
    written,
    selection,
    flow_fn,
    vae,
    device,
    *,
    mode,
    encode,
    measure_psnr,
    config=None,
    read_all_slots: bool = False,
    inpaint_holes: bool = False,
):
    chunk = int(selection["target_chunk"])
    if mode == MODE_SOURCES_ONLY:
        view_map = SurfelMap(flow_fn, HEIGHT, WIDTH, config or SurfelConfig(), device=device)
        extras = extra_views(selection, set(), prepared.valid, chunk)
        history_frames = 0
        fork_s = 0.0
        _sync(device)
        started = time.perf_counter()
        for _raw, src_chunk, slot, _kind in extras:
            _write_view(view_map, prepared, src_chunk, slot)
        _sync(device)
        extra_s = time.perf_counter() - started
    else:
        extras = [] if mode == MODE_HISTORY_ONLY else extra_views(selection, written, prepared.valid, chunk)
        history_frames = len(main.frames)
        view_map = main
        fork_s = 0.0
        extra_s = 0.0
        if extras:
            _sync(device)
            started = time.perf_counter()
            view_map = main.fork()
            _sync(device)
            fork_s = time.perf_counter() - started
            _sync(device)
            started = time.perf_counter()
            for _raw, src_chunk, slot, _kind in extras:
                _write_view(view_map, prepared, src_chunk, slot)
            _sync(device)
            extra_s = time.perf_counter() - started
    rendered = _render_target(
        prepared, view_map, selection, encode=encode, measure_psnr=measure_psnr, vae=vae, device=device,
        extras=extras, history_frames=history_frames, fork_s=fork_s, extra_s=extra_s,
        read_all_slots=read_all_slots, inpaint_holes=inpaint_holes,
    )
    if view_map is not main:
        del view_map
    return rendered


def _capture_rows(rendered: dict) -> list[dict]:
    decoded = rendered["decoded"]
    rows = []
    for index, item in enumerate(rendered["reads"]):
        rows.append(
            {
                "slot": int(item["slot"]),
                "gt": np.asarray(item["gt"], dtype=np.uint8),
                "rgb": np.asarray(item["rgb"], dtype=np.uint8),
                "mask": np.asarray(item["mask"], dtype=bool),
                "decoded": None if decoded is None else np.asarray(decoded[index], dtype=np.uint8),
                "coverage": float(rendered["coverage"][index]),
                "psnr_read": float(rendered["psnr_read"][index]),
                "psnr_memory4": None if rendered["psnr_memory4"] is None else float(rendered["psnr_memory4"][index]),
                "known": bool(rendered["known"][index]),
            }
        )
    return rows


def process_video(
    feature,
    depth_payload,
    flow_fn,
    vae,
    device,
    *,
    video_id: str,
    domain: str,
    eligible: list[int],
    seed: int = 42,
    mode: str = MODE_HISTORY_SOURCES,
    write_slots: tuple[int, ...] = SPARSE_SLOTS,
    encode: bool = True,
    measure_psnr: bool = False,
    capture_chunks: set[int] | None = None,
    config: SurfelConfig | None = None,
    intrinsics: str = INTRINSICS_FEATURE,
    read_all_slots: bool = False,
    inpaint_holes: bool = False,
) -> VideoResult:
    prepared = prepare_video(
        feature, depth_payload, vae, device, video_id=video_id, domain=domain, eligible=eligible, seed=seed,
    )
    if intrinsics == INTRINSICS_DA3:
        prepared.refined = da3_intrinsics_refined(prepared)
    elif intrinsics != INTRINSICS_FEATURE:
        raise ValueError(f"intrinsics must be {INTRINSICS_FEATURE!r} or {INTRINSICS_DA3!r}, got {intrinsics!r}")
    return run_prepared(
        prepared, flow_fn, vae, device, mode=mode, write_slots=write_slots, encode=encode,
        measure_psnr=measure_psnr, capture_chunks=capture_chunks, config=config,
        read_all_slots=read_all_slots, inpaint_holes=inpaint_holes,
    )

#!/usr/bin/env python3
"""Run WorldBind Base or Fast camera-controlled video generation and revisit scoring on a single GPU.

Supports ORBIA-style per-frame camera trajectories (`orbia_short` / `orbia_long`,
using non-overlapping 33-frame chunks with sidecar intrinsics) as well as packed
repeated-boundary revisit trajectories (`revisit_no_yaw90`).
`fast` runs the distilled WorldBind-Fast model at guidance scale 1.0.
`base` runs the 50-step WorldBind-Base model at guidance scale 5.0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLWan
from PIL import Image

from helios.identity_memory.stream_depth import HEIGHT, WIDTH, load_da3
from helios.identity_memory.stream_memory import DA3_HEIGHT, DA3_WIDTH
from helios.identity_memory.ufm_match import load_ufmg, ufm_dense_flow
from helios.identity_memory.validation import (
    FRAMES_PER_CHUNK,
    LATENTS_PER_CHUNK,
    TEMPORAL_STRIDE,
    ValidationCase,
    expand_anchor_poses,
    psnr,
)
from helios.utils.dmd_inference import load_dmd_inference_contract, resolve_dmd_inference_trace
from helios.utils.train_config import Args
from scripts.identity_memory.live_inference import (
    ID_V3_CFG,
    LiveSurfelMemoryProvider,
    MultiPassTrajectory,
    _build_pipeline,
    _chunk_rel_from_global,
    _flow_drift_px,
    _resolve_prompt_embeds,
    _run_generation,
)
from scripts.orbia.trajectory import anchor_poses, chunk_trajectory_nonoverlap, live_provider_intrinsics

FAST_METHOD = "worldbind-fast"
BASE_METHOD = "worldbind-base"
FINGERPRINT = "885a85ab8703844628c79dac47e2eaaf148c9fa1a21c92dd35f8975beec96e1c"
DEFAULT_SEED = 42


def _case_map(manifest_path: Path) -> dict[str, dict]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = manifest["cases"]
    if not cases or len({case["case_id"] for case in cases}) != len(cases):
        raise ValueError(f"{manifest_path} must contain a nonempty list of unique cases")
    return {case["case_id"]: case for case in cases}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("fast", "base"), required=True)
    parser.add_argument("--manifest", type=Path, required=True, help="Path to the case manifest JSON.")
    parser.add_argument("--cases", nargs="+", required=True, help="Case IDs from --manifest to run.")
    parser.add_argument("--assets", type=Path, required=True, help="Root directory containing images, prompts, and trajectories.")
    parser.add_argument(
        "--intrinsics",
        type=Path,
        default=None,
        help="Optional directory of per-template intrinsics JSONs (only required for revisit_no_yaw90 tracks).",
    )
    parser.add_argument("--config", required=True, help="Inference YAML config (base.yaml or fast.yaml).")
    parser.add_argument("--base-model", type=Path, help="Override the shared Helios base component directory.")
    parser.add_argument("--transformer", type=Path, help="Override the dense transformer directory.")
    parser.add_argument("--checkpoint", required=True, help="Local WorldBind adapter/checkpoint directory.")
    parser.add_argument("--contract", help="Fast timestep contract JSON. Defaults to the sidecar in --checkpoint.")
    parser.add_argument("--da3", help="Local DA3 model directory. Required for generation.")
    parser.add_argument("--ufmg", help="Local UFM-G model directory. Defaults to the UFM-G Hub model.")
    parser.add_argument("--out", type=Path, help="Local output directory. Required for generation.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for generation (default: 42).")
    parser.add_argument("--max-chunks", type=int, help="Generate a local trajectory prefix without revisit scoring.")
    parser.add_argument("--out-s3", help="Optional S3/OSS prefix for resuming and uploading results.")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate inputs and initialize the specified models without generating video.",
    )
    args = parser.parse_args()
    if args.max_chunks is not None:
        if args.max_chunks < 1:
            parser.error("--max-chunks must be positive")
        if args.check_only or args.out_s3:
            parser.error("--max-chunks is for local generation")
    if not args.check_only and (args.out is None or args.da3 is None):
        parser.error("generation requires --out and --da3")
    return args


def _load_cfg(path: str):
    from omegaconf import OmegaConf

    return OmegaConf.merge(OmegaConf.structured(Args), OmegaConf.load(path))


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _adapt_intrinsics(k_matrix: np.ndarray, src_w: int, src_h: int, dst_w: int, dst_h: int) -> np.ndarray:
    """Center-crop to the target aspect, then scale. Extrinsics stay unchanged."""

    k_matrix = np.asarray(k_matrix, dtype=np.float64).copy()
    if k_matrix.shape != (3, 3) or k_matrix[0, 0] <= 0 or k_matrix[1, 1] <= 0 or not np.isfinite(k_matrix).all():
        raise ValueError("intrinsics must be a finite 3x3 matrix with positive focal lengths")
    src_aspect = src_w / src_h
    dst_aspect = dst_w / dst_h
    if src_aspect > dst_aspect + 1e-8:
        kept_w = src_h * dst_aspect
        k_matrix[0, 2] -= (src_w - kept_w) / 2.0
        scale_x = dst_w / kept_w
        scale_y = dst_h / src_h
    elif src_aspect < dst_aspect - 1e-8:
        kept_h = src_w / dst_aspect
        k_matrix[1, 2] -= (src_h - kept_h) / 2.0
        scale_x = dst_w / src_w
        scale_y = dst_h / kept_h
    else:
        scale_x = dst_w / src_w
        scale_y = dst_h / src_h
    k_matrix[0, 0] *= scale_x
    k_matrix[0, 2] *= scale_x
    k_matrix[1, 1] *= scale_y
    k_matrix[1, 2] *= scale_y
    return k_matrix


def _remote_complete(out_s3: str, case_id: str, method_id: str) -> bool:
    target = f"{out_s3.rstrip('/')}/{case_id}/{method_id}/COMPLETE.json"
    return subprocess.run(["s5cmd", "ls", target], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def _load_inputs(case: dict, asset_root: Path, intrinsics_root: Path | None) -> dict:
    image_path = asset_root / case["image_path"]
    prompt_path = asset_root / case["prompt_path"]
    image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    prompt = prompt_path.read_text(encoding="utf-8").strip()
    if image.shape != (HEIGHT, WIDTH, 3) or not prompt or prompt != case["prompt"].strip():
        raise ValueError(f"{case['case_id']}: image or prompt does not match the manifest")
    trajectory_path = asset_root / case["assigned_trajectory_file"]
    if not trajectory_path.is_file():
        raise FileNotFoundError(trajectory_path)
    return {
        "image": image,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "trajectory_sha256": _sha256_bytes(trajectory_path.read_bytes()),
        "trajectory_path": trajectory_path,
        "intrinsics_root": intrinsics_root,
    }


def _trajectory(
    case: dict,
    inputs: dict,
    max_chunks: int | None = None,
) -> tuple[MultiPassTrajectory, ValidationCase, dict]:
    case_id = case["case_id"]
    track = case["assigned_track"]
    if track == "revisit_no_yaw90":
        if inputs["intrinsics_root"] is None:
            raise ValueError(f"{case_id}: --intrinsics is required for track '{track}'")
        with np.load(inputs["trajectory_path"], allow_pickle=False) as payload:
            anchors = np.asarray(payload["poses_depth_units"], dtype=np.float32).copy()
            events = json.loads(str(payload["events_json"].item()))
        if anchors.shape != (28, LATENTS_PER_CHUNK, 4, 4):
            raise ValueError(f"{case_id}: expected 28x9 anchors, got {anchors.shape}")
        if not (len(anchors) > 1 and np.max(np.abs(anchors[:-1, -1] - anchors[1:, 0])) <= 1e-5):
            raise ValueError(f"{case_id}: revisit trajectory has no repeated chunk boundary")
        source = str(events["source_template"])
        intrinsics = json.loads((inputs["intrinsics_root"] / source / "intrinsics.json").read_text(encoding="utf-8"))
        k_matrix = np.asarray(intrinsics["K"], dtype=np.float64)
        if int(intrinsics["width"]) != WIDTH or int(intrinsics["height"]) != HEIGHT:
            raise ValueError(f"{source}: intrinsics are not {WIDTH}x{HEIGHT}")
        k_row = np.asarray(
            [k_matrix[0, 0] / WIDTH, k_matrix[1, 1] / HEIGHT, k_matrix[0, 2] / WIDTH, k_matrix[1, 2] / HEIGHT],
            dtype=np.float32,
        )
        pose_video = torch.from_numpy(anchors)
        pose_chunk = torch.stack([_chunk_rel_from_global(pose_video[chunk]) for chunk in range(anchors.shape[0])], dim=0)
        pose_local = expand_anchor_poses(pose_chunk).unsqueeze(0)
        pose_global = expand_anchor_poses(pose_video).unsqueeze(0)
        layout = {"chunk_layout": "repeated_boundary", "repeated": True, "requested_frames": 33 + 27 * 32, "fps": 24}
    elif track in ("orbia_short", "orbia_long"):
        with np.load(inputs["trajectory_path"], allow_pickle=False) as payload:
            poses = np.asarray(payload["poses_c2w"], dtype=np.float32)
        document = json.loads((asset_json(inputs["trajectory_path"])).read_text(encoding="utf-8"))
        if poses.shape[0] != int(case["assigned_horizon_frames"]) or poses.shape[0] != int(document["frame_count"]):
            raise ValueError(f"{case_id}: pose count {poses.shape[0]} does not match the manifest and case json")
        if document["case_id"] != case["assigned_source_case_id"] or document["template"] != case["assigned_protocol_name"]:
            raise ValueError(f"{case_id}: ORBIA sidecar does not match the assigned source")
        source_k = document["intrinsics"]
        k_matrix = _adapt_intrinsics(np.asarray(source_k["K"]), int(source_k["width"]), int(source_k["height"]), WIDTH, HEIGHT)
        global_blocks, local_blocks, requested = chunk_trajectory_nonoverlap(poses)
        k_row = live_provider_intrinsics(k_matrix, WIDTH, HEIGHT, DA3_WIDTH, DA3_HEIGHT)
        pose_local = torch.from_numpy(local_blocks.reshape(-1, 4, 4)).unsqueeze(0)
        pose_global = torch.from_numpy(global_blocks.reshape(-1, 4, 4)).unsqueeze(0)
        anchors = anchor_poses(global_blocks)
        events = document
        layout = {"chunk_layout": "nonoverlap", "repeated": False, "requested_frames": int(requested), "fps": 16}
    else:
        raise ValueError(f"{case_id}: unknown track {track}")

    if max_chunks is not None:
        anchors = anchors[:max_chunks]
        chunks = len(anchors)
        pose_local = pose_local[:, : chunks * FRAMES_PER_CHUNK]
        pose_global = pose_global[:, : chunks * FRAMES_PER_CHUNK]
        if layout["repeated"]:
            max_frames = 1 + chunks * (FRAMES_PER_CHUNK - 1)
        else:
            raw_frames = chunks * FRAMES_PER_CHUNK
            max_frames = (raw_frames - 1) // TEMPORAL_STRIDE * TEMPORAL_STRIDE + 1
        layout["requested_frames"] = min(layout["requested_frames"], max_frames)
    chunks = len(anchors)
    k_norm = np.broadcast_to(np.asarray(k_row, dtype=np.float32), (chunks, LATENTS_PER_CHUNK, 4)).copy()
    x_fov = float(np.degrees(2.0 * np.arctan(WIDTH / (2.0 * float(k_matrix[0, 0])))))
    validation_case = ValidationCase(
        video_id=case_id,
        chunks=chunks,
        gt_latents=torch.zeros(1, 16, chunks * LATENTS_PER_CHUNK, 48, 80, dtype=torch.float32),
        pose_local=pose_local,
        pose_global=pose_global,
        x_fov=x_fov,
        prompt_embeds=None,
        catalog={"prompt_text": inputs["prompt"], "case_id": case_id, "benchmark_events": events},
    )
    trajectory = MultiPassTrajectory(
        scene_id=case_id,
        traj_mode=case_id,
        out_chunks=2,
        num_revisits=len(events.get("revisits", [])) if track == "revisit_no_yaw90" else 0,
        total_chunks=chunks,
        case=validation_case,
        pass0_gt_video=np.empty((0, HEIGHT, WIDTH, 3), dtype=np.uint8),
        ref_gt_video=np.empty((0, HEIGHT, WIDTH, 3), dtype=np.uint8),
        poses_video=anchors,
        k_norm=k_norm,
        gt_aligned=False,
    )
    return trajectory, validation_case, {**layout, "events": events, "k_matrix": k_matrix}


def asset_json(trajectory_path: Path) -> Path:
    return trajectory_path.with_suffix(".json")


def _frame_index(event: dict, repeated: bool) -> int:
    stride = (FRAMES_PER_CHUNK - 1) if repeated else FRAMES_PER_CHUNK
    index = int(event["chunk"]) * stride + int(event["anchor"]) * 4
    if "frame_index" in event and int(event["frame_index"]) != index:
        raise ValueError(f"stored frame_index {event['frame_index']} != computed {index}")
    return index


def _pair_metrics(video: np.ndarray, reference: int, frame: int, flow_fn, device: torch.device) -> dict:
    if min(reference, frame) < 0 or max(reference, frame) >= len(video):
        raise ValueError(f"score frame {(reference, frame)} is outside the {len(video)}-frame video")
    return {
        "reference_frame": reference,
        "frame_index": frame,
        "self_psnr_db": float(psnr(video[frame], video[reference])),
        "drift_px": float(_flow_drift_px(flow_fn, video[reference], video[frame], device)),
    }


def _score(video: np.ndarray, track: str, events: dict, repeated: bool, flow_fn, device: torch.device) -> dict:
    if track == "revisit_no_yaw90":
        reference = _frame_index(events["q"], repeated)
        rows = []
        for visit, event in enumerate(events["revisits"], start=1):
            row = _pair_metrics(video, reference, _frame_index(event, repeated), flow_fn, device)
            row["revisit"] = visit
            rows.append(row)
        summary = {
            "primary_reference_frame": reference,
            "revisits": rows,
            "revisit7_self_psnr_db": rows[-1]["self_psnr_db"],
            "revisit7_drift_px": rows[-1]["drift_px"],
            "mean_self_psnr_db": float(np.mean([row["self_psnr_db"] for row in rows])),
            "mean_drift_px": float(np.mean([row["drift_px"] for row in rows])),
        }
    else:
        rows = []
        for name, pair in sorted(events["revisit_pairs"].items()):
            row = _pair_metrics(video, int(pair["first_frame_index"]), int(pair["revisit_frame_index"]), flow_fn, device)
            row["pair"] = name
            rows.append(row)
        closure = _pair_metrics(
            video,
            int(events["events"]["q0"]["frame_index"]),
            int(events["events"]["q0_return"]["frame_index"]),
            flow_fn,
            device,
        )
        summary = {
            "revisit_pairs": rows,
            "q0_return": closure,
            "mean_self_psnr_db": float(np.mean([row["self_psnr_db"] for row in rows])),
            "mean_drift_px": float(np.mean([row["drift_px"] for row in rows])),
        }
    summary["num_frames"] = int(len(video))
    return summary


def _save_video(video: np.ndarray, path: Path, fps: int) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required")
    command = [
        ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{video.shape[2]}x{video.shape[1]}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-pix_fmt", "yuv420p", str(path),
    ]
    subprocess.run(command, input=np.ascontiguousarray(video).tobytes(), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _as_uint8(generated: np.ndarray) -> np.ndarray:
    if np.issubdtype(generated.dtype, np.floating):
        if generated.size and float(np.nanmax(generated)) <= 1.001:
            generated = generated * 255.0
        return np.rint(np.clip(generated, 0.0, 255.0)).astype(np.uint8)
    return np.clip(generated, 0, 255).astype(np.uint8)


def _prepare_model(args, device: torch.device):
    cfg = _load_cfg(args.config)
    if args.base_model is not None:
        cfg.model_config.pretrained_model_name_or_path = str(args.base_model)
    if args.transformer is not None:
        cfg.model_config.transformer_model_name_or_path = str(args.transformer)
    cfg.validation_config.validation_seed = int(getattr(args, "seed", DEFAULT_SEED))
    cfg.validation_config.validation_image_noise_sigma_min = 0.111
    cfg.validation_config.validation_image_noise_sigma_max = 0.135
    cfg.validation_config.validation_camera_translation_scale = 1.0
    cfg.validation_config.use_dynamic_shifting = True
    cfg.validation_config.time_shift_type = "exponential"
    cfg.training_config.history_sizes = [2, 1]
    if args.model == "fast":
        cfg.validation_config.validation_guidance_scale = 1.0
        cfg.training_config.is_enable_stage2 = True
        cfg.training_config.is_train_dmd = True
        cfg.training_config.is_amplify_first_chunk = False
        cfg.training_config.stage2_num_stages = 3
        contract = load_dmd_inference_contract(
            args.contract or args.checkpoint,
            expected_latent_shape=(16, 9, 48, 80),
            expected_fingerprint=FINGERPRINT,
        )
        method_id = FAST_METHOD
    elif args.model == "base":
        cfg.validation_config.validation_guidance_scale = 5.0
        cfg.validation_config.num_inference_steps = 50
        cfg.training_config.is_enable_stage2 = False
        cfg.training_config.is_train_dmd = False
        contract = None
        method_id = BASE_METHOD
    else:
        raise ValueError(args.model)
    dtype = torch.bfloat16
    vae = AutoencoderKLWan.from_pretrained(
        cfg.model_config.pretrained_model_name_or_path, subfolder="vae", torch_dtype=torch.float32, device_map=device,
    ).eval()
    vae.requires_grad_(False)
    pipe = _build_pipeline(cfg, args.checkpoint, vae, device, dtype, identity_dmd=args.model == "fast")
    if contract is not None:
        pipe.dmd_timestep_contract = contract
    return cfg, vae, pipe, dtype, method_id


def _run_one(args, case, runtime, flow_fn, da3, device) -> None:
    cfg, vae, pipe, dtype, method_id = runtime
    preview = args.max_chunks is not None
    result_dir = Path(args.out) / case["case_id"] / method_id
    if preview:
        result_dir = result_dir / f"preview-{args.max_chunks}-chunks"
    result_dir.mkdir(parents=True, exist_ok=True)
    inputs = _load_inputs(case, Path(args.assets), Path(args.intrinsics) if args.intrinsics is not None else None)
    trajectory, validation_case, layout = _trajectory(case, inputs, args.max_chunks)
    _resolve_prompt_embeds(pipe, validation_case, device, dtype)
    provider = LiveSurfelMemoryProvider(
        surfel_cfg=dict(ID_V3_CFG),
        traj=trajectory,
        vae=vae,
        da3=da3,
        flow_fn=flow_fn,
        device=device,
        memory_slots=int(cfg.data_config.identity_memory_slots),
        use_memory_mask=False,
        memory_inject_mode="concat",
        inpaint_holes=True,
    )
    print(
        f"[worldbind] start {case['case_id']} track={case['assigned_track']} "
        f"frames={layout['requested_frames']} chunks={int(trajectory.case.chunks)}",
        flush=True,
    )
    generated = np.asarray(
        _run_generation(
            pipe, cfg, validation_case, inputs["image"], provider, device, dtype,
            stitch_repeated_chunk_boundary=layout["repeated"],
        )
    )
    video = _as_uint8(generated)
    if len(video) < layout["requested_frames"]:
        raise RuntimeError(f"{case['case_id']}: generated {len(video)} frames, need {layout['requested_frames']}")
    video = video[: layout["requested_frames"]]
    np.savez_compressed(result_dir / "video_lossless.npz", frames=video)
    _save_video(video, result_dir / "video_preview.mp4", layout["fps"])
    metrics = None if preview else _score(video, case["assigned_track"], layout["events"], layout["repeated"], flow_fn, device)
    _write_json(result_dir / "metrics.json", {
        "case_id": case["case_id"],
        "method_id": method_id,
        "model": args.model,
        "seed": int(args.seed),
        "preview": preview,
        "assigned_track": case["assigned_track"],
        "assigned_protocol": case.get("assigned_protocol"),
        "assigned_source_case_id": case.get("assigned_source_case_id") or layout["events"].get("source_template"),
        "chunk_layout": layout["chunk_layout"],
        "guidance_scale": float(cfg.validation_config.validation_guidance_scale),
        "num_inference_steps": None if args.model == "fast" else 50,
        "dmd_fingerprint": FINGERPRINT if args.model == "fast" else None,
        "trajectory_sha256": inputs["trajectory_sha256"],
        "prompt_sha256": inputs["prompt_sha256"],
        "metrics": metrics,
    })
    _write_json(result_dir / "COMPLETE.json", {
        "num_frames": int(len(video)),
        "metrics_sha256": _sha256_bytes((result_dir / "metrics.json").read_bytes()),
    })
    if args.out_s3:
        target = args.out_s3.rstrip("/") + f"/{case['case_id']}/{method_id}"
        subprocess.run(["s5cmd", "sync", f"{result_dir}/*", f"{target}/"], check=True)
    summary = f"[worldbind] complete {case['case_id']} frames={len(video)}"
    if metrics is not None:
        summary += f" psnr={metrics['mean_self_psnr_db']:.2f} drift={metrics['mean_drift_px']:.2f}"
    print(summary, flush=True)
    del provider


def _check_models(args, cases: list[dict], device: torch.device) -> None:
    validation_cases = []
    for case in cases:
        inputs = _load_inputs(case, args.assets, args.intrinsics)
        _, validation_case, layout = _trajectory(case, inputs)
        validation_cases.append(validation_case)
        print(f"[worldbind] checked input {case['case_id']} frames={layout['requested_frames']}", flush=True)

    cfg, _, pipe, dtype, method_id = _prepare_model(args, device)
    for validation_case in validation_cases:
        _resolve_prompt_embeds(pipe, validation_case, device, dtype)
    summary = {
        "model": args.model,
        "method_id": method_id,
        "guidance_scale": cfg.validation_config.validation_guidance_scale,
    }
    if args.model == "fast":
        contract = pipe.dmd_timestep_contract
        for label, fill in (("empty_history", 0.0), ("conditioned", 1.0)):
            history = torch.full((1,), fill, device=device)
            trace = resolve_dmd_inference_trace(
                contract,
                latent_shape=contract.latent_shape,
                history_tensors=[history],
                num_stages=cfg.training_config.stage2_num_stages,
            )
            summary[f"{label}_steps"] = trace.num_steps
        summary["timestep_fingerprint"] = contract.fingerprint
    else:
        pipe.scheduler.set_timesteps(cfg.validation_config.num_inference_steps)
        summary["steps_per_chunk"] = len(pipe.scheduler.timesteps)
    if args.da3:
        da3 = load_da3(args.da3, device)
        summary["da3"] = type(da3).__name__
    if args.ufmg:
        ufmg = load_ufmg(device, args.ufmg)
        summary["ufmg"] = type(ufmg).__name__
    print(f"[worldbind] model check passed {json.dumps(summary, sort_keys=True)}", flush=True)


def main(args: argparse.Namespace) -> int:
    cases = _case_map(args.manifest)
    selected = [cases[case_id] for case_id in args.cases]
    if args.check_only:
        _check_models(args, selected, torch.device("cuda"))
        return 0
    method_id = FAST_METHOD if args.model == "fast" else BASE_METHOD
    pending = []
    for case in selected:
        case_id = case["case_id"]
        if args.out_s3 and _remote_complete(args.out_s3, case_id, method_id):
            print(f"[worldbind] already complete {case_id}", flush=True)
            continue
        pending.append(case)
    if not pending:
        return 0
    device = torch.device("cuda")
    runtime = _prepare_model(args, device)
    da3 = load_da3(args.da3, device)
    flow_fn = ufm_dense_flow(load_ufmg(device, args.ufmg))
    failed = []
    for case in pending:
        try:
            _run_one(args, case, runtime, flow_fn, da3, device)
        except Exception as exc:
            failed.append(case["case_id"])
            print(f"[worldbind][error] {case['case_id']}: {exc}", flush=True)
    if failed:
        raise SystemExit(f"failed cases: {', '.join(failed)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(_parse_args()))

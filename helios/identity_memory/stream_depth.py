"""DA3 depth for Helios feature videos.

``joint_depth`` estimates all anchors of a video in one DA3 call (the training
cache). ``StreamingDepth`` is the causal variant inference can run after each
generated chunk: a chunk's nine anchors are estimated together with the most
recent ``context`` anchors whose depth is already fixed, so an anchor's depth
never depends on later frames. Its per-window pose scale is unreliable when
the camera barely moves inside the window.

Feature latents are temporally compressed video latents: a chunk's nine
latent frames decode together into 33 frames, and anchor ``k`` is frame
``4 * k``. Decoding latent frames one at a time only reproduces frame 0.
"""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

HEIGHT, WIDTH = 384, 640
ANCHOR_STRIDE = 4


def decode_chunk(vae, latents, device: torch.device) -> np.ndarray:
    """Decode standardized chunk latents ``[16,T,48,80]`` into ``[1+4(T-1),H,W,3]`` uint8."""

    tensor = torch.as_tensor(latents).detach()
    if tensor.ndim != 4 or tensor.shape[0] != 16:
        raise ValueError(f"latents must be [16,T,48,80], got {tuple(tensor.shape)}")
    mean = torch.as_tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, 16, 1, 1, 1)
    std = torch.as_tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(1, 16, 1, 1, 1)
    weight_dtype = next(vae.parameters()).dtype
    raw = tensor.to(device=device, dtype=torch.float32).unsqueeze(0) * std + mean
    with torch.inference_mode():
        video = vae.decode(raw.to(dtype=weight_dtype), return_dict=False)[0][0]
    expected = 1 + ANCHOR_STRIDE * (tensor.shape[1] - 1)
    if tuple(video.shape[1:]) != (expected, HEIGHT, WIDTH):
        raise RuntimeError(f"VAE decode returned {tuple(video.shape)}, expected [3,{expected},{HEIGHT},{WIDTH}]")
    frames = ((video.float() + 1.0) * 0.5).clamp(0.0, 1.0).permute(1, 2, 3, 0)
    return (frames * 255.0).round().to(torch.uint8).cpu().numpy()


def anchor_frames(frames: np.ndarray) -> np.ndarray:
    return frames[::ANCHOR_STRIDE]


def _fallback_attr_dict():
    class _AttrDict(dict):
        def __init__(self, *args, **kwargs):
            super().__init__()
            for d in args:
                if isinstance(d, dict):
                    for k, v in d.items():
                        self[k] = v
            for k, v in kwargs.items():
                self[k] = v

        def __getattr__(self, key):
            try:
                return self[key]
            except KeyError:
                return _AttrDict()

        def __setattr__(self, key, value):
            self[key] = value

        def __setitem__(self, key, value):
            if isinstance(value, dict) and not isinstance(value, _AttrDict):
                value = _AttrDict(value)
            super().__setitem__(key, value)

    mod = types.ModuleType("addict")
    mod.Dict = _AttrDict
    return mod


def load_da3(model_dir: str, device: torch.device):
    try:
        __import__("addict")
    except ImportError:
        sys.modules["addict"] = _fallback_attr_dict()
    for name in ("pycolmap", "trimesh", "plyfile", "evo"):
        try:
            __import__(name)
        except ImportError:
            sys.modules[name] = types.ModuleType(name)
    try:
        __import__("moviepy.editor")
    except ImportError:
        sys.modules.setdefault("moviepy", types.ModuleType("moviepy"))
        sys.modules["moviepy.editor"] = types.ModuleType("moviepy.editor")
    from depth_anything_3.api import DepthAnything3

    model = DepthAnything3.from_pretrained(model_dir)
    return model.eval().to(device)


def intrinsics_matrix(intr) -> np.ndarray:
    fx, fy, cx, cy = (float(value) for value in np.asarray(intr).reshape(-1)[:4])
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], np.float32)


def resize_depth(depth: np.ndarray, height: int = HEIGHT, width: int = WIDTH) -> np.ndarray:
    depth = np.asarray(depth, np.float32)
    if depth.shape[-2:] == (height, width):
        return depth
    tensor = torch.from_numpy(depth).reshape(-1, 1, *depth.shape[-2:])
    resized = F.interpolate(tensor, size=(height, width), mode="bilinear", align_corners=False)
    return resized.reshape(*depth.shape[:-2], height, width).numpy()


def reproject_rel(depth_a, c2w_a, intr_a, depth_b, c2w_b, intr_b, far_a=np.inf, stride: int = 2):
    """Relative disagreement of ``depth_a`` reprojected into view b against ``depth_b``.

    Both depths are ``[HEIGHT, WIDTH]``. Returns ``None`` when nothing lands in view b.
    """

    ys, xs = np.mgrid[0:HEIGHT:stride, 0:WIDTH:stride]
    z = depth_a[ys, xs]
    keep = np.isfinite(z) & (z > 1e-4) & (z < far_a)
    xs, ys, z = xs[keep].astype(np.float64), ys[keep].astype(np.float64), z[keep].astype(np.float64)
    fx, fy, cx, cy = (float(value) for value in np.asarray(intr_a).reshape(-1)[:4])
    cam = np.stack([(xs - cx) / fx * z, (ys - cy) / fy * z, z], 0)
    c2w_a = np.asarray(c2w_a, np.float64)
    world = c2w_a[:3, :3] @ cam + c2w_a[:3, 3:4]
    w2c_b = np.linalg.inv(np.asarray(c2w_b, np.float64))
    pb = w2c_b[:3, :3] @ world + w2c_b[:3, 3:4]
    fx, fy, cx, cy = (float(value) for value in np.asarray(intr_b).reshape(-1)[:4])
    zb = pb[2]
    front = zb > 1e-4
    u = np.where(front, fx * pb[0] / np.maximum(zb, 1e-4) + cx, -1.0)
    v = np.where(front, fy * pb[1] / np.maximum(zb, 1e-4) + cy, -1.0)
    inside = front & (u >= 0) & (u <= WIDTH - 1) & (v >= 0) & (v <= HEIGHT - 1)
    if not inside.any():
        return None
    u, v, zb = u[inside], v[inside], zb[inside]
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    u1, v1 = np.minimum(u0 + 1, WIDTH - 1), np.minimum(v0 + 1, HEIGHT - 1)
    du, dv = u - u0, v - v0
    sampled = (
        depth_b[v0, u0] * (1 - du) * (1 - dv)
        + depth_b[v0, u1] * du * (1 - dv)
        + depth_b[v1, u0] * (1 - du) * dv
        + depth_b[v1, u1] * du * dv
    )
    ok = np.isfinite(sampled) & (sampled > 1e-4)
    return np.abs(zb[ok] - sampled[ok]) / sampled[ok]


def pair_agreement(depth_a, c2w_a, intr_a, depth_b, c2w_b, intr_b, stride: int = 4) -> tuple[float, float]:
    """Symmetric ``(median relative error, fraction under 5%)``; the farthest 5% of each view is ignored."""

    rels = []
    for d1, p1, k1, d2, p2, k2 in (
        (depth_a, c2w_a, intr_a, depth_b, c2w_b, intr_b),
        (depth_b, c2w_b, intr_b, depth_a, c2w_a, intr_a),
    ):
        rel = reproject_rel(d1, p1, k1, d2, p2, k2, np.nanpercentile(d1, 95), stride)
        if rel is not None and rel.size:
            rels.append(rel)
    if not rels:
        return float("nan"), float("nan")
    values = np.concatenate(rels)
    return float(np.median(values)), float(np.mean(values < 0.05))


@dataclass(frozen=True)
class StreamDepthConfig:
    # Fixed-depth anchors fed alongside each new chunk. 0 estimates every chunk alone.
    context: int = 23
    process_res: int = 504
    # "scale" rescales the new anchors so the context anchors agree with their fixed depth.
    align: str = "none"
    min_align_pixels: int = 4096

    def __post_init__(self):
        if self.align not in ("none", "scale"):
            raise ValueError(f"unknown align {self.align!r}")
        if self.context < 0:
            raise ValueError("context must be >= 0")


@dataclass
class _Anchor:
    rgb: np.ndarray
    w2c: np.ndarray
    k: np.ndarray
    depth: np.ndarray


class StreamingDepth:
    """Feed chunks in time order; ``step`` returns depth for the new anchors only."""

    def __init__(self, da3, config: StreamDepthConfig | None = None):
        self.da3 = da3
        self.config = config or StreamDepthConfig()
        self.history: list[_Anchor] = []

    def step(self, rgbs, c2ws, intrs) -> tuple[np.ndarray, dict]:
        cfg = self.config
        context = self.history[-cfg.context :] if cfg.context else []
        w2cs = [np.linalg.inv(np.asarray(pose, np.float64)) for pose in c2ws]
        ks = [intrinsics_matrix(values) for values in intrs]
        all_w2c = np.stack([anchor.w2c for anchor in context] + w2cs, 0)
        centers = -np.einsum("nji,nj->ni", all_w2c[:, :3, :3], all_w2c[:, :3, 3])
        # Pure rotation or tiny motion has a rank-deficient camera path, so Umeyama Sim(3) cannot fit scale.
        has_span = float(np.linalg.norm(centers - centers[:1], axis=1).max()) >= 1e-2
        images = [anchor.rgb for anchor in context] + [np.asarray(rgb) for rgb in rgbs]
        intrinsics = np.stack([anchor.k for anchor in context] + ks, 0)
        prediction = self._infer(images, all_w2c, intrinsics, align_scale=has_span, process_res=cfg.process_res)
        depth = np.asarray(prediction.depth, np.float32)
        if depth.shape[0] != len(context) + len(rgbs):
            raise RuntimeError(f"DA3 returned {depth.shape[0]} depths for {len(context) + len(rgbs)} frames")
        scale = 1.0
        if cfg.align == "scale" and context:
            fixed = np.stack([resize_depth(anchor.depth, *depth.shape[-2:]) for anchor in context])
            fresh = depth[: len(context)]
            ok = np.isfinite(fixed) & np.isfinite(fresh) & (fixed > 1e-4) & (fresh > 1e-4)
            if int(ok.sum()) >= cfg.min_align_pixels:
                scale = float(np.median(fixed[ok] / fresh[ok]))
        new = depth[len(context) :] * scale
        for rgb, w2c, k, value in zip(rgbs, w2cs, ks, new):
            self.history.append(_Anchor(np.asarray(rgb), w2c, k, value))
        if cfg.context:
            del self.history[: -cfg.context]
        else:
            self.history.clear()
        return new, {"scale": scale, "context": len(context)}

    def _infer(self, images, extrinsics, intrinsics, *, align_scale: bool, process_res: int):
        """Run DA3. A coincident camera path skips the post-hoc Umeyama align.

        ``align_to_input_ext_scale=False`` still calls ``align_poses_umeyama`` inside
        DepthAnything3.inference, and that raises on a pure rotation (all centers coincide).
        Depth is already in the prediction before that align, and later chunks are rescaled
        to the stored context depth, so the align can be skipped entirely.
        """
        kwargs = dict(
            extrinsics=extrinsics,
            intrinsics=intrinsics,
            align_to_input_ext_scale=align_scale,
            infer_gs=False,
            use_ray_pose=False,
            ref_view_strategy="middle",
            process_res=process_res,
            process_res_method="upper_bound_resize",
            export_dir=None,
        )
        if align_scale:
            try:
                return self.da3.inference(images, **kwargs)
            except Exception as exc:
                # Input cameras can move enough to pass the span check while DA3's
                # estimated path is still rank-deficient. Depth is valid before the align.
                if type(exc).__name__ != "GeometryException":
                    raise
                print(
                    "[stream-depth] Umeyama alignment is rank-deficient; keeping unaligned DA3 depth",
                    flush=True,
                )
        original = self.da3._align_to_input_extrinsics_intrinsics

        def _skip_umeyama(extrinsics, intrinsics, prediction, align_to_input_ext_scale=True, **_kwargs):
            del extrinsics, intrinsics, align_to_input_ext_scale, _kwargs
            return prediction

        self.da3._align_to_input_extrinsics_intrinsics = _skip_umeyama
        try:
            return self.da3.inference(images, **kwargs)
        finally:
            self.da3._align_to_input_extrinsics_intrinsics = original


@dataclass(frozen=True)
class JointDepthConfig:
    # Anchors per DA3 call, 0 = the whole video. A whole-video call that runs out of
    # memory falls back to ``fallback_window``. Consecutive windows share ``overlap``
    # anchors and each window is rescaled to agree with the previous one there.
    window: int = 0
    fallback_window: int = 128
    overlap: int = 32
    process_res: int = 504


def _da3_call(da3, rgbs, c2ws, intrs, process_res: int) -> np.ndarray:
    prediction = da3.inference(
        [np.asarray(rgb) for rgb in rgbs],
        extrinsics=np.stack([np.linalg.inv(np.asarray(pose, np.float64)) for pose in c2ws], 0),
        intrinsics=np.stack([intrinsics_matrix(values) for values in intrs], 0),
        align_to_input_ext_scale=True,
        infer_gs=False,
        use_ray_pose=False,
        ref_view_strategy="middle",
        process_res=process_res,
        process_res_method="upper_bound_resize",
        export_dir=None,
    )
    depth = np.asarray(prediction.depth, np.float32)
    if depth.shape[0] != len(rgbs):
        raise RuntimeError(f"DA3 returned {depth.shape[0]} depths for {len(rgbs)} frames")
    return depth


def _windowed(da3, rgbs, c2ws, intrs, window: int, overlap: int, process_res: int) -> tuple[np.ndarray, list[float]]:
    if overlap >= window:
        raise ValueError("overlap must be smaller than window")
    count = len(rgbs)
    out = None
    scales = []
    start = 0
    while True:
        end = min(count, start + window)
        depth = _da3_call(da3, rgbs[start:end], c2ws[start:end], intrs[start:end], process_res)
        if out is None:
            out = np.empty((count, *depth.shape[1:]), np.float32)
            out[:end] = depth
        else:
            fixed, fresh = out[start : start + overlap], depth[:overlap]
            ok = np.isfinite(fixed) & np.isfinite(fresh) & (fixed > 1e-4) & (fresh > 1e-4)
            scale = float(np.median(fixed[ok] / fresh[ok])) if ok.any() else 1.0
            scales.append(scale)
            out[start + overlap : end] = depth[overlap:] * np.float32(scale)
        if end == count:
            return out, scales
        start = end - overlap


def joint_depth(da3, rgbs, c2ws, intrs, config: JointDepthConfig | None = None) -> tuple[np.ndarray, dict]:
    """DA3 over all anchors of a video together, so one pose-to-depth scale covers the video.

    Per-window scales are fit to the input poses, so windows with little camera
    motion get unreliable scales; one call over the whole trajectory avoids that.
    Every anchor's depth may depend on later frames of the same video.
    """

    cfg = config or JointDepthConfig()
    window = cfg.window or len(rgbs)
    if window >= len(rgbs):
        try:
            return _da3_call(da3, rgbs, c2ws, intrs, cfg.process_res), {"window": len(rgbs), "scales": []}
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            window = cfg.fallback_window
    depth, scales = _windowed(da3, rgbs, c2ws, intrs, window, cfg.overlap, cfg.process_res)
    return depth, {"window": window, "scales": scales}

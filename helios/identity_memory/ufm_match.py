"""UFM-G correspondences at cell centers. No other matcher is substituted."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

_UFM_HUB_ID = "infinity1096/UFM-Base-DINOv2G-init"


def _ufm_config(model_id: str) -> dict:
    path = Path(model_id)
    if path.is_dir():
        return json.loads((path / "config.json").read_text(encoding="utf-8"))
    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(model_id, "config.json")
    return json.loads(Path(downloaded).read_text(encoding="utf-8"))


def _ufm_init_overrides(model_id: str) -> dict:
    """The Hub config stores ``mlp_layer`` as the name ``SwiGLU``.

    That name is the fused SwiGLU used by the published UFM-G checkpoint.
    Passing the string through leaves the block trying to call it.
    """

    info = dict(_ufm_config(model_id).get("info_sharing_kwargs") or {})
    if info.get("mlp_layer") != "SwiGLU":
        return {}
    from uniception.models.utils.transformer_blocks import SwiGLUFFNFused

    info["mlp_layer"] = SwiGLUFFNFused
    return {"info_sharing_kwargs": info}


def load_ufmg(device: torch.device, model_dir: str | None = None):
    try:
        from uniflowmatch.models.ufm import UniFlowMatchConfidence
    except ImportError as error:
        raise RuntimeError(
            "UFM-G is not installed. Identity memory requires "
            "infinity1096/UFM-Base-DINOv2G-init and does not substitute another matcher."
        ) from error
    model_id = model_dir or _UFM_HUB_ID
    return UniFlowMatchConfidence.from_pretrained(model_id, **_ufm_init_overrides(model_id)).eval().to(device)


def ufm_dense_flow(model):
    """``flow_fn(src, tgt)`` on uint8 CHW tensors. Returns ``flow [2,H,W]`` and ``cov [H,W]``."""

    @torch.no_grad()
    def flow_fn(src_chw: torch.Tensor, tgt_chw: torch.Tensor):
        result = model.predict_correspondences_batched(src_chw, tgt_chw)
        height, width = src_chw.shape[-2:]
        flow = result.flow.flow_output.reshape(-1, 2, height, width)[0].float()
        cov = result.covisibility.mask.reshape(-1, height, width)[0].float()
        return flow, cov

    return flow_fn


@torch.no_grad()
def ufm_at_centers(model, src_u8: np.ndarray, tgt_u8: np.ndarray, xy: np.ndarray):
    import torch.nn.functional as F

    device = next(model.parameters()).device
    src = torch.from_numpy(np.asarray(src_u8)).permute(2, 0, 1).to(device)
    tgt = torch.from_numpy(np.asarray(tgt_u8)).permute(2, 0, 1).to(device)
    result = model.predict_correspondences_batched(src, tgt)
    flow = result.flow.flow_output
    cov = result.covisibility.mask
    if flow.dim() == 3:
        flow = flow.unsqueeze(0)
    if cov.dim() == 2:
        cov = cov.view(1, 1, *cov.shape)
    elif cov.dim() == 3:
        cov = cov.unsqueeze(1)
    _batch, _channels, height, width = flow.shape
    u = torch.as_tensor(xy[:, 0], device=device)
    v = torch.as_tensor(xy[:, 1], device=device)
    grid = torch.stack([2.0 * u / (width - 1) - 1.0, 2.0 * v / (height - 1) - 1.0], -1)
    grid = grid.view(1, 1, -1, 2)
    sampled = F.grid_sample(flow, grid, mode="bilinear", align_corners=True)
    scores = F.grid_sample(cov.float(), grid, mode="bilinear", align_corners=True)
    return xy + sampled[0, :, 0, :].T.float().cpu().numpy(), scores[0, 0, 0].float().cpu().numpy()

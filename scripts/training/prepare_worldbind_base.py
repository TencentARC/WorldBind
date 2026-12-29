"""Prepare the WorldBind G3 training configuration from local model and data paths."""

from __future__ import annotations

import argparse
from pathlib import Path

from omegaconf import OmegaConf

from helios.utils.train_config import Args


REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "scripts/training/configs"
REPENCODER_STEP5000_SHA256 = "f4bfdad9ac4ec451a5d08ec19d94befc928032574367564143dce1cfe6f91504"


def _directory(value: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"directory does not exist: {path}")
    return path


def _file(value: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"file does not exist: {path}")
    return path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=_directory, required=True, help="Helios-Base model directory.")
    parser.add_argument("--transformer", type=_directory, required=True, help="Initial dense memory transformer.")
    parser.add_argument("--ucpe-init", type=_file, required=True, help="Initial UCPE transformer_partial.pth.")
    parser.add_argument("--repencoder", type=_directory, required=True, help="Frozen RepEncoder checkpoint directory.")
    parser.add_argument("--features", type=_directory, required=True, help="DL3DV feature tensors.")
    parser.add_argument("--cameras", type=_directory, required=True, help="DL3DV camera JSON directory.")
    parser.add_argument("--valid-chunk-indices", type=_file, required=True)
    parser.add_argument("--memory-cache", type=_directory, required=True, help="Precomputed G3 memory4 cache.")
    parser.add_argument("--video-manifest", type=_file, help="Override the paper's DL3DV training manifest.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Directory for the resolved config and training outputs.")
    parser.add_argument("--smoke", action="store_true", help="Use one fresh optimizer step with no learning-rate warmup.")
    return parser.parse_args()


def build_config(args: argparse.Namespace):
    config = OmegaConf.merge(
        OmegaConf.structured(Args),
        OmegaConf.load(CONFIG_DIR / "stage_1_post_ucpe_camera.yaml"),
        OmegaConf.load(CONFIG_DIR / "stage_1_identity_v1_dl3dv_8g.yaml"),
        OmegaConf.load(CONFIG_DIR / "ucpe5k_20261029_g3_old_inpaint_nomask_p64.yaml"),
    )
    run_dir = args.run_dir.expanduser().resolve()
    config.output_dir = str(run_dir)
    config.report_to.wandb_name = run_dir.name

    model = config.model_config
    model.pretrained_model_name_or_path = str(args.base_model)
    model.transformer_model_name_or_path = str(args.transformer)
    model.ucpe_adapter_init_ckpt_path = str(args.ucpe_init)
    model.repencoder_checkpoint_path = str(args.repencoder)
    model.repencoder_checkpoint_sha256 = REPENCODER_STEP5000_SHA256

    data = config.data_config
    data.dl3dv_feature_root = str(args.features)
    data.dl3dv_camera_json_root = str(args.cameras)
    data.dl3dv_valid_chunk_indices_json = str(args.valid_chunk_indices)
    data.identity_memory_root = str(args.memory_cache)
    data.dl3dv_split_json = str(REPO_ROOT / data.dl3dv_split_json)
    data.dl3dv_video_ids_manifest = str(args.video_manifest or REPO_ROOT / data.dl3dv_video_ids_manifest)

    # G3 has validation disabled. Clear paths inherited from the camera-only recipe.
    config.validation_config.validation_images = None
    config.validation_config.validation_camera_pose = None

    if args.smoke:
        training = config.training_config
        training.max_train_steps = 1
        training.lr_warmup_steps = 0
        training.resume_from_checkpoint = None
    return config


def main() -> None:
    config = build_config(_parse_args())
    yaml = OmegaConf.to_yaml(config, resolve=True)
    output = Path(config.output_dir) / "config.resolved.yaml"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()

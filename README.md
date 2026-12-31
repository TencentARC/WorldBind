<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/worldbind-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/readme/worldbind-logo.svg">
    <img src="assets/readme/worldbind-logo.svg" alt="WorldBind" width="320">
  </picture>
</p>

<h2 align="center">Surfel-Anchored Memory for Persistent World Generation</h2>

<p align="center">
  Zijie Wu<sup>1,2</sup>,
  Wenbo Hu<sup>2&dagger;</sup>,
  Wangbo Yu<sup>2</sup>,
  Kunhao Liu<sup>2</sup>,
  Menghan Xia<sup>1</sup>,
  Ying Shan<sup>2</sup>,
  Xiang Bai<sup>1*</sup>
</p>

<p align="center">
  <sup>1</sup>Huazhong University of Science and Technology &nbsp;&nbsp; <sup>2</sup>ARC Lab, Tencent IEG
</p>

<p align="center">
  <sup>&dagger;</sup>Project lead. &nbsp;&nbsp; <sup>*</sup>Corresponding author.
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.47186"><img src="https://img.shields.io/badge/arXiv-2612.47186-b31b1b?style=plastic" alt="arXiv Paper" height="25"></a> &nbsp;
  <a href="https://huggingface.co/papers/2612.47186"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Daily%20Papers-ffcc00?style=plastic" alt="Hugging Face Daily Papers" height="25"></a> &nbsp;
  <a href="https://jarrentwu1031.github.io/WorldBind/"><img src="https://img.shields.io/badge/Project-Website-31a354?style=plastic" alt="Project Website" height="25"></a> &nbsp;
  <a href="https://youtu.be/F3cvhYpTSOU"><img src="https://img.shields.io/badge/YouTube-Demo%20Video-ff0000?style=plastic&logo=youtube" alt="Demo Video" height="25"></a> &nbsp;
  <a href="https://huggingface.co/TencentARC/WorldBind-Fast"><img src="https://img.shields.io/badge/%F0%9F%A4%97-WorldBind--Fast-8a2be2?style=plastic" alt="WorldBind-Fast" height="25"></a> &nbsp;
  <a href="https://huggingface.co/TencentARC/WorldBind-Base"><img src="https://img.shields.io/badge/%F0%9F%A4%97-WorldBind--Base-007ec6?style=plastic" alt="WorldBind-Base" height="25"></a> &nbsp;
  <a href="LICENSE.txt"><img src="https://img.shields.io/badge/License-Apache--2.0-f28e2b?style=plastic" alt="License" height="25"></a>
</p>

🤗 If you find WorldBind useful, please consider giving this repo a ⭐. Your support helps us share and improve the project. Thank you!

<p align="center">
  <img src="assets/readme/teaser.png" alt="WorldBind teaser: fine-grained detail preservation and multi-cycle revisit consistency" width="100%">
</p>

## 🔆 Introduction

- **[2026-12]**: **WorldBind** ranks 🥉 **#3 overall** (`76.80`) and 🥇 **#1 in 3D self-consistency among all camera-controlled world models** (`75.75`) on the official **[ORBIA v1.1 Leaderboard](https://orbia-bench.github.io/)** (35 evaluated models, as of Dec 2026).
- **[2026-12]**: Paper released on **[arXiv (2612.47186)](https://arxiv.org/abs/2612.47186)** and **[Hugging Face Daily Papers](https://huggingface.co/papers/2612.47186)** along with inference code, WorldBind-Base training code, and **[WorldBind-Fast](https://huggingface.co/TencentARC/WorldBind-Fast)** / **[WorldBind-Base](https://huggingface.co/TencentARC/WorldBind-Base)** model weights.

**WorldBind** is a camera-controlled video world model equipped with a **hybrid surfel-anchored 3D memory** that couples explicit 3D surfel geometry with historical keyframe textures. Rather than relying on noisy metric 3D proximity, WorldBind tracks surface correspondences in 2D space, updates 3D surfel geometry only when multi-view rays are consistent, and anchors appearance to trusted earlier keyframes via backward warping through surfel depth—suppressing closed-loop drift and preserving fine-grained details across long horizons and repeated revisits.

We release both **[WorldBind-Base](https://huggingface.co/TencentARC/WorldBind-Base)** (50-step diffusion model) and **[WorldBind-Fast](https://huggingface.co/TencentARC/WorldBind-Fast)** (few-step DMD-distilled model for fast inference). Watch the **[Demo Video on YouTube](https://youtu.be/F3cvhYpTSOU)** or visit the **[Project Page](https://jarrentwu1031.github.io/WorldBind/)** for interactive video comparisons and long-horizon results.

## ⚙️ Setup

### 1. Clone WorldBind

```bash
git clone https://github.com/TencentARC/WorldBind.git
cd WorldBind
```

### 2. Environment

WorldBind targets Linux with a BF16-capable NVIDIA GPU, Python 3.12, [uv](https://docs.astral.sh/uv/getting-started/installation/), and `ffmpeg` / `ffprobe` for video export.

```bash
# Ubuntu / Debian (install OpenGL libs if missing for geometry preprocessing)
sudo apt-get update
sudo apt-get install -y ffmpeg libgl1 libegl1

uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --index https://download.pytorch.org/whl/cu128 \
  torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0
uv pip install --torch-backend cu128 -r requirements.txt
```

For video generation or memory-cache preparation, install the pinned revisions of **Depth Anything 3** and **UFM-G**:

```bash
mkdir -p external
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git external/Depth-Anything-3
git -C external/Depth-Anything-3 checkout 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
git clone https://github.com/UniFlowMatch/UFM.git external/UFM
git -C external/UFM checkout ff78d6c3db807c91578acccb58ee67d4394d5e5f
git -C external/UFM submodule update --init --recursive
uv pip install --torch-backend cu128 -c requirements.txt addict \
  -e external/Depth-Anything-3 -e external/UFM/UniCeption -e external/UFM
```

### 3. Model Weights

| Model | Download Link | Notes |
| --- | --- | --- |
| **WorldBind-Fast** | 🤗 [TencentARC/WorldBind-Fast](https://huggingface.co/TencentARC/WorldBind-Fast) | Self-contained distilled Fast model (shared Helios components, pre-merged Fast transformer, Fast adapter, and Base training init weights) |
| **WorldBind-Base** | 🤗 [TencentARC/WorldBind-Base](https://huggingface.co/TencentARC/WorldBind-Base) | 50-step Base model (dense transformer + Base adapter); shares `tokenizer/`, `text_encoder/`, `vae/`, `scheduler/` with `WorldBind-Fast` |
| **DA3-Nested-Giant-Large-1.1** | 🤗 [depth-anything/DA3NESTED-GIANT-LARGE-1.1](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1) | Monocular depth estimator for online surfel memory |
| **UFM-Base-DINOv2G** | 🤗 [infinity1096/UFM-Base-DINOv2G-init](https://huggingface.co/infinity1096/UFM-Base-DINOv2G-init) | Dense 2D correspondence matcher for surfel association |

Download weights with the Hugging Face CLI:

```bash
hf download TencentARC/WorldBind-Fast --local-dir ./models/WorldBind-Fast
hf download TencentARC/WorldBind-Base --local-dir ./models/WorldBind-Base
hf download depth-anything/DA3NESTED-GIANT-LARGE-1.1 config.json model.safetensors \
  --local-dir ./models/DA3NESTED-GIANT-LARGE-1.1
hf download infinity1096/UFM-Base-DINOv2G-init config.json model.safetensors \
  --local-dir ./models/UFM-Base-DINOv2G-init
```

> **Note:** Both `WorldBind-Fast` and `WorldBind-Base` ship with ready-to-use `transformer/` and `adapter/` directories—no manual LoRA merging is needed. If you only want to run **WorldBind-Base** without downloading `WorldBind-Fast`, download the shared components from [Helios-Base](https://huggingface.co/BestWishYsh/Helios-Base) and pass `--base-model ./models/Helios-Base`:
> ```bash
> hf download BestWishYsh/Helios-Base \
>   --include model_index.json 'scheduler/*' 'tokenizer/*' 'text_encoder/*' 'vae/*' \
>   --local-dir ./models/Helios-Base
> ```

## 💫 Inference

### 1. Verify Model Loading

Run a quick `--check-only` pass to confirm that both Base and Fast checkpoints load properly:

```bash
example=examples/orbia_case_0001
case_args=(
  --manifest "$example/manifest.json"
  --assets "$example"
  --cases case_0001
  --base-model ./models/WorldBind-Fast
)
base_args=(
  --model base
  --config scripts/inference/configs/base.yaml
  --transformer ./models/WorldBind-Base
  --checkpoint ./models/WorldBind-Base/adapter
)
fast_args=(
  --model fast
  --config scripts/inference/configs/fast.yaml
  --transformer ./models/WorldBind-Fast
  --checkpoint ./models/WorldBind-Fast/adapter
)

python -m scripts.inference.run_worldbind "${case_args[@]}" "${base_args[@]}" --check-only
python -m scripts.inference.run_worldbind "${case_args[@]}" "${fast_args[@]}" --check-only
```

A successful check prints `model check passed` along with the guidance scale and sampling step counts. Append `"${geometry_args[@]}"` below to also verify DA3 and UFM-G initialization.

### 2. Generate a Short Preview (2 Chunks / 65 Frames)

In the same shell, run two chunks to exercise the first memory write-back and readout on the bundled ORBIA `case_0001` example:

```bash
geometry_args=(
  --da3 ./models/DA3NESTED-GIANT-LARGE-1.1
  --ufmg ./models/UFM-Base-DINOv2G-init
)

# Base
python -m scripts.inference.run_worldbind \
  "${case_args[@]}" "${base_args[@]}" "${geometry_args[@]}" --max-chunks 2 --out ./outputs/base

# Fast
python -m scripts.inference.run_worldbind \
  "${case_args[@]}" "${fast_args[@]}" "${geometry_args[@]}" --max-chunks 2 --out ./outputs/fast
```

### 3. Generate and Score a Full Trajectory

Omit `--max-chunks 2` to generate the full 357-frame trajectory and compute revisit consistency metrics. To run custom scenes, add entries to the [sample manifest](examples/orbia_case_0001/manifest.json) (or create your own manifest following the same schema) and pass their IDs after `--cases`. Preview runs are written under `preview-2-chunks/` inside each output directory.

| Output File | Description |
| --- | --- |
| `video_preview.mp4` | Rendered video along the target camera trajectory |
| `video_lossless.npz` | Lossless RGB frames for quantitative evaluation |
| `metrics.json` | Revisit self-PSNR and drift metrics (full trajectories) |
| `COMPLETE.json` | Frame count and completion metadata |

## 🚀 Training

We provide the data preprocessing and fine-tuning pipeline for **WorldBind-Base**.

### 1. Prepare Data and Memory Cache

Training uses preprocessed DL3DV features at `640 × 384`. Each `<video_id>.pt` stores VAE latents, prompt embeddings, camera poses/intrinsics, camera-valid masks, and frame indices; camera JSONs live in a separate directory as `<video_id>.json` containing `camera_pose_rel_chunk_c2w`; and the valid-chunk JSON maps feature basenames to eligible chunk indices (e.g., `{"sample.pt": [1, 2, 3]}`).

To build the four-slot surfel memory cache from preprocessed features:

```bash
DL3DV_FEATURE_ROOT=/path/to/dl3dv/features \
DL3DV_VALID_CHUNK_INDICES=/path/to/dl3dv/valid_chunk_indices.json \
python -m scripts.identity_memory.preprocess_identity_cache \
  --vae ./models/WorldBind-Fast/vae \
  --da3 ./models/DA3NESTED-GIANT-LARGE-1.1 \
  --ufmg ./models/UFM-Base-DINOv2G-init \
  --output-root /path/to/dl3dv/memory4
```

Each cached video directory contains `frozen_selections.json`, per-selection tensors, and a `DONE` marker.

### 2. Single-GPU Smoke Test

For a one-step smoke test on a small subset manifest (e.g., `{"video_ids": ["<video_id>"]}`), `WorldBind-Base` supplies the dense initialization transformer while `WorldBind-Fast` bundles the UCPE init adapter (`ucpe_init/`) and frozen RepEncoder (`repencoder/`):

```bash
python -m scripts.training.prepare_worldbind_base \
  --base-model ./models/WorldBind-Fast \
  --transformer ./models/WorldBind-Base \
  --ucpe-init ./models/WorldBind-Fast/ucpe_init/transformer_partial.pth \
  --repencoder ./models/WorldBind-Fast/repencoder \
  --features /path/to/dl3dv/features \
  --cameras /path/to/dl3dv/cameras \
  --valid-chunk-indices /path/to/dl3dv/valid_chunk_indices.json \
  --memory-cache /path/to/dl3dv/memory4 \
  --video-manifest /path/to/dl3dv/smoke_subset.json \
  --run-dir ./runs/base-smoke --smoke

HELIOS_3D_DEBUG_SINGLE_GPU_SMOKE=1 \
HELIOS_3D_DEBUG_FORCE_HISTORY_MODE=none \
WANDB_MODE=disabled \
accelerate launch \
  --config_file scripts/accelerate_configs/multi_node_example_zero2.yaml \
  --num_machines 1 --machine_rank 0 --num_processes 1 \
  --main_process_ip 127.0.0.1 --main_process_port 29500 \
  train_worldbind.py --config ./runs/base-smoke/config.resolved.yaml
```

Verify that training reports a finite loss and exports `checkpoint-1-final`, which can be tested directly by passing `--checkpoint ./runs/base-smoke/checkpoint-1-final` to the Base inference check.

### 3. Multi-GPU Training (8 GPUs)

Re-run `scripts.training.prepare_worldbind_base` without `--smoke` (and without `--video-manifest` to use the bundled full training manifest) into a fresh `--run-dir ./runs/base`, then launch on 8 GPUs:

```bash
accelerate launch \
  --config_file scripts/accelerate_configs/multi_node_example_zero2.yaml \
  --num_machines 1 --machine_rank 0 --num_processes 8 \
  --main_process_ip 127.0.0.1 --main_process_port 29500 \
  train_worldbind.py --config ./runs/base/config.resolved.yaml
```

## 📂 Repository Layout

| Path | Description |
| --- | --- |
| [`scripts/inference/run_worldbind.py`](scripts/inference/run_worldbind.py) | WorldBind Base & Fast camera-controlled inference and revisit scoring |
| [`examples/orbia_case_0001/`](examples/orbia_case_0001/) | Sample ORBIA `case_0001` input (image, prompt, camera trajectory, and manifest) |
| [`scripts/training/prepare_worldbind_base.py`](scripts/training/prepare_worldbind_base.py) | WorldBind-Base training configuration builder |
| [`train_worldbind.py`](train_worldbind.py) | Training entrypoint for WorldBind-Base |
| [`helios/identity_memory/`](helios/identity_memory/) | Hybrid surfel-anchored 3D memory (readout & ray-gated write-back) |

## 📝 Citation

If you find WorldBind useful in your research, please cite:

```bibtex
@article{wu2026worldbind,
  title   = {WorldBind: Surfel-Anchored Memory for Persistent World Generation},
  author  = {Wu, Zijie and Hu, Wenbo and Yu, Wangbo and Liu, Kunhao and Xia, Menghan and Shan, Ying and Bai, Xiang},
  journal = {arXiv preprint arXiv:2612.47186},
  year    = {2026}
}
```

## 📄 License

WorldBind builds on Helios as its video backbone and retains the `helios` Python namespace. See [LICENSE.txt](LICENSE.txt) for license terms and third-party attributions. The DINO and VGGT layers under `helios/repencoder/vggt/` remain under the [FAIR Noncommercial Research License](helios/repencoder/LAGER_NVS_LICENSE).

## 🤗 Acknowledgements

WorldBind is built upon several outstanding open-source projects. We sincerely thank the authors and communities behind [Helios](https://github.com/PKU-YuanGroup/Helios) (video diffusion backbone), [WorldCrafter](https://github.com/TencentARC/WorldCrafter) (video world modeling and release inspiration), [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) (monocular depth estimation), [UFM](https://github.com/UniFlowMatch/UFM) (dense 2D surface correspondence matching), and [LagerNVS](https://github.com/facebookresearch/lagernvs) (3D representation encoder and multi-view geometry layers) for making their code and models publicly available.

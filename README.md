<h1 align="center">[ECCV 2026] DefenseSplat: Enhancing the Robustness of 3D Gaussian Splatting via Frequency-Aware Filtering</h1>

<p align="center">
  <a href="mailto:yxq350@case.edu">Yiran Qiao</a><sup>1</sup>, Yiren Lu<sup>1</sup>, Yunlai Zhou<sup>1</sup>, Rui Yang<sup>1</sup>, Linlin Hou<sup>1</sup>, Yu Yin<sup>1</sup>, Jing Ma<sup>1,*</sup>
</p>

<p align="center">
  <sup>1</sup>Case Western Reserve University &nbsp;&nbsp;·&nbsp;&nbsp; <sup>*</sup>Corresponding author
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2602.19323"><img src="https://img.shields.io/badge/arXiv-2602.19323-b31b1b.svg" alt="Paper"></a>
  <a href="assets/poster.png"><img src="https://img.shields.io/badge/Poster-ECCV%202026-4c6ef5.svg" alt="Poster"></a>
</p>

<p align="center">
  <a href="assets/poster.png"><img src="assets/poster.png" alt="DefenseSplat ECCV 2026 poster" width="100%"></a>
</p>

<p align="center">
  <sub>ECCV 2026 poster &nbsp;·&nbsp; <a href="assets/poster.png">full resolution</a></sub>
</p>

---

## Overview

Poison-Splat inflates a 3DGS victim's memory and training time by pushing high-frequency
noise into the training images. DefenseSplat removes that noise in the wavelet domain
before training, and regularizes Gaussian anisotropy during training.

The pipeline below runs end to end on one scene:

```
download dataset  ->  poison it  ->  frequency-aware filtering  ->  train 3DGS  ->  render + metrics
```

Every command uses `bonsai` from MIP-NeRF 360 as the running example. Substitute any other
scene name to reproduce the rest of the table.

## Contents

- [Setup](#setup)
- [1. Datasets and poisoned data](#1-datasets-and-poisoned-data)
- [2. Frequency-aware filtering](#2-frequency-aware-filtering)
- [3. Training, rendering and metrics](#3-training-rendering-and-metrics)
- [Repository layout](#repository-layout)
- [Acknowledgements](#acknowledgements)

## Setup

Three stages, three environments. Create only the ones you need.

```bash
# attack  -- generating poisoned datasets
conda create -n poison_splat python=3.11 -y && conda activate poison_splat
pip install -r poison_splat_requirement.txt

# defense -- frequency-aware filtering
conda create -n deep-image-matching python=3.9 -y && conda activate deep-image-matching
pip install -r deep_image_matching_requirement.txt
pip install --no-deps python-tsp          # optional; see the file header

# victim  -- 3DGS training / rendering / metrics
conda create -n gs python=3.12 -y && conda activate gs
pip install -r gaussian-splatting/gs_requirement.txt
export CUDA_HOME=/usr/local/cuda-12.4     # must match the torch wheel's CUDA
pip install gaussian-splatting/submodules/diff-gaussian-rasterization
pip install gaussian-splatting/submodules/simple-knn
pip install gaussian-splatting/submodules/fused-ssim
```

Each requirement file carries its own notes on pinned versions and known pitfalls.

## 1. Datasets and poisoned data

### 1.1 Download the clean datasets

**MIP-NeRF 360** — download the COLMAP-processed scenes from the
[official page](https://jonbarron.info/mipnerf360/), unzip *Dataset Pt. 1* and *Dataset Pt. 2*,
and merge them into `dataset/MIP_Nerf_360/`:

```
dataset/MIP_Nerf_360/bonsai/{images,images_2,images_4,images_8,sparse/0,poses_bounds.npy}
```

**Tanks and Temples** — download the processed data released by
[Pixel-GS](https://github.com/zhengzhang01/Pixel-GS)
([OneDrive](https://connecthkuhk-my.sharepoint.com/:u:/g/personal/u3009782_connect_hku_hk/EehzMcKeoclAnVdgPyyBxNwB24ve5bk3ZSct38AUWPbprw?e=uWEc5a),
please accept the official license first) into `dataset/Tanks_and_Temples/`:

```
dataset/Tanks_and_Temples/Auditorium/{input,sparse}
```

Per-dataset notes live in `dataset/*/README.md`.

### 1.2 Generate a poisoned dataset

One scene, one command. `--adv_epsilon 16` is the L∞ budget in 8-bit units (16/255):

```bash
python attacker/poison_splat_bounded.py --gpu 0 --adv_epsilon 16 --adv_iters 12000 --data_path dataset/MIP_Nerf_360/bonsai/ --data_output_path dataset/MIP_Nerf_360_eps16/bonsai/ --decoy_log_path log/attacker_eps16_mip_nerf_360/bonsai/
```

This writes the poisoned images to `dataset/MIP_Nerf_360_eps16/bonsai/images/` and copies the
COLMAP model alongside them, so the result is a drop-in 3DGS scene. Use `--adv_iters 36000`
for Tanks-and-Temples scenes, matching the batch scripts under `exp/01_main_exp/`.

`--beta` additionally enables the RemedyGS-style adaptive attack, which trades total variation
against mutual information with the clean image. It defaults to `0`, i.e. the original
Poison-Splat objective.

### 1.3 Or download the poisoned data

The Poison-Splat authors release their poisoned datasets, which can be used directly instead
of running §1.2:

> Google Drive: https://drive.google.com/file/d/11EZwsxRxWEAOnOThoOEJVre77Q5_SQfx/view?usp=sharing

## 2. Frequency-aware filtering

Each image is split into `LL`, `LH`, `HL`, `HH` with a single-level DWT and rebuilt from the
original `LL` plus filtered high-frequency bands. Two modes are available.

Both write into a new scene folder, so first place the COLMAP model next to the output:

```bash
mkdir -p dataset/MIP_Nerf_360_eps16/bonsai_fine_ll dataset/MIP_Nerf_360_eps16/bonsai_ll
cp -r dataset/MIP_Nerf_360_eps16/bonsai/sparse dataset/MIP_Nerf_360_eps16/bonsai_fine_ll/
cp -r dataset/MIP_Nerf_360_eps16/bonsai/sparse dataset/MIP_Nerf_360_eps16/bonsai_ll/
```

### 2.1 Fine-grained filtering

High-frequency coefficients are kept **only where Deep Image Matching (SuperPoint + LightGlue)
finds a correspondence with the frame's left-hand-side neighbour** — detail that is consistent
across nearby views survives, adversarial noise does not. `--poses` sequences the frames along
a camera-pose TSP tour so that "neighbour" means the nearest camera rather than the
alphabetically adjacent file:

```bash
python Fine_grined_ll.py dataset/MIP_Nerf_360_eps16/bonsai/images dataset/MIP_Nerf_360_eps16/bonsai_fine_ll/images --poses dataset/MIP_Nerf_360_eps16/bonsai/sparse/0
```

`--poses` accepts a COLMAP model directory, an `images.bin`, an `images.txt`, or a
Blender / NeRF-Synthetic `transforms_*.json`. Omit it to fall back to filename order.
Useful knobs: `--mask-radius` (default `3`), `--pipeline`, `--quality`, `--seed`.

### 2.2 Plain (LL-only) filtering

`LH`, `HL` and `HH` are dropped entirely and every image is rebuilt from its `LL` band alone.
No matching, no pose ordering, no GPU:

```bash
python Fine_grined_ll.py dataset/MIP_Nerf_360_eps16/bonsai/images dataset/MIP_Nerf_360_eps16/bonsai_ll/images --no-fine-grained
```

Both modes keep the original file names, so the output stays aligned with the scene's
`sparse/` model, and both write a `dwt_dim_summary.json` recording the ordering used and the
number of coefficients kept per band.

## 3. Training, rendering and metrics

All three commands run from the `gaussian-splatting/` directory.

### 3.1 Train

```bash
cd gaussian-splatting
python train.py -s ../dataset/MIP_Nerf_360_eps16/bonsai_fine_ll -m output/bonsai_fine_ll --eval
```

`--eval` holds out every 8th view, which the metrics step needs. Two hyperparameters control
the scale-variance regularizer that suppresses the needle-like Gaussians Poison-Splat induces:

| Flag | Default | Meaning |
|---|---|---|
| `--tau` | `1.6` | Anisotropy budget; a Gaussian is penalized only once its normalized scale variance exceeds `tau`. |
| `--lambda_scale` | `1e5` | Weight of the penalty. Set to `0` to disable it and recover stock 3DGS. |

Peak GPU memory — the quantity the attack targets — is logged throughout training to
`GPU_Memory_Log/gpu_<model_name>.log`:

```bash
grep -oP '(?<=and \[)\d+' GPU_Memory_Log/gpu_bonsai_fine_ll.log | sort -n | tail -1   # peak MB
```

### 3.2 Render

```bash
python render.py -m output/bonsai_fine_ll
```

Writes `output/bonsai_fine_ll/{train,test}/ours_30000/{renders,gt}/` and prints the pure
rasterization time and average FPS.

### 3.3 Metrics

```bash
python metrics.py -m output/bonsai_fine_ll
```

Prints SSIM / PSNR / LPIPS over the test split and writes `results.json` and
`per_view.json` into the model directory. Pass several `-m` paths to evaluate them at once.

For the ablation sweep, `compute_metric.py` aggregates image metrics, training time and peak
GPU memory across scenes and `tau` values:

```bash
python compute_metric.py --scenes bonsai --taus 1.6 --variant fine_ll
```

## Repository layout

```
attacker/               Poison-Splat attack (poison_splat_bounded.py, --beta adaptive attack)
Fine_grined_ll.py       Frequency-aware filtering: fine-grained and LL-only modes
pose_rearrange.py       Standalone camera-pose reordering (optional; folded into the above)
gaussian-splatting/     3DGS trainer with the scale-variance regularizer
victim/                 Victim implementations shipped with Poison-Splat
exp/                    Batch scripts reproducing the full benchmark
dataset/, log/          Data and logs (contents are git-ignored)
```

Requirements: `poison_splat_requirement.txt`, `deep_image_matching_requirement.txt`,
`gaussian-splatting/gs_requirement.txt`.

## Acknowledgements

This repository builds on [Poison-Splat](https://github.com/jiahaolu97/poison-splat)
(ICLR 2025) and [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
(SIGGRAPH 2023); filtering uses [Deep Image Matching](https://github.com/3DOM-FBK/deep-image-matching).
The original Poison-Splat instructions are preserved in
[`README_poison_splat.md`](README_poison_splat.md).

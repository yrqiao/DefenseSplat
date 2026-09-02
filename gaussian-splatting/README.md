# 3D Gaussian Splatting trainer (scale-regularized)

A fork of [graphdeco-inria/gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting)
used as the *defended* victim in this project. Only the training/evaluation code and the three
vendored CUDA extensions are kept here; the SIBR real-time viewer, the upstream README media
(80 MB of GIFs) and all experiment outputs are not part of this repository.

Refer to the [upstream README](https://github.com/graphdeco-inria/gaussian-splatting)
for the standard flags — everything below is what differs from it.

## Install

See [`gs_requirement.txt`](gs_requirement.txt); it carries the pinned versions and the
build instructions for `submodules/`.

## Scale-variance regularizer

Poison-Splat inflates a victim's memory by driving the Gaussians toward extremely
anisotropic (needle-like) shapes. `train.py` adds a penalty on the per-Gaussian
*normalized variance* of the three scale axes, applied only to Gaussians visible in
the current view:

```python
variance  = torch.var(gaussians.get_scaling[visibility_filter].squeeze(1), dim=1)
mean      = torch.mean(gaussians.get_scaling[visibility_filter].squeeze(1), dim=1)
norm_var  = variance / (mean**2 + 1e-9)          # scale-free: a squared coefficient of variation
scale_loss = F.relu(norm_var - tau).mean()        # hinge: free below tau, penalized above
loss += lambda_scale * scale_loss
```

Two hyperparameters control it:

| Flag | Default | Meaning |
|---|---|---|
| `-tau`, `--tau` | `1.6` | Anisotropy budget. A Gaussian pays nothing while its normalized scale variance stays below `tau`; raising `tau` permits more elongated Gaussians. |
| `-lambda_scale`, `--lambda_scale` | `1e5` | Weight of the penalty in the total loss. **Set to `0` to disable the regularizer** and recover stock 3DGS training. |

The weight is large because `scale_loss` is a hinge on a ratio and sits near zero for
most of training, while the photometric term is O(1e-2).

```bash
python train.py -s <dataset> -m output/<name>                       # defaults: tau=1.6, lambda_scale=1e5
python train.py -s <dataset> -m output/<name> --lambda_scale 0      # regularizer off
python train.py -s <dataset> -m output/<name> --tau 1.2 --lambda_scale 5e4
```

`scale_loss` is written to TensorBoard as `train_loss_patches/scale_loss`.

## Other local changes

- **GPU memory logging.** `train.py` starts a background process that samples
  `nvidia-smi` every 0.2 s and appends to `GPU_Memory_Log/gpu_<model_path>.log`.
  This is what `compute_metric.py` reads to report peak memory. Requires `gpuinfo`.
- **Render timing.** `gaussian_renderer.render` returns `render_time` (a
  `time.perf_counter` delta around the rasterizer call), and `render.py` prints
  total pure-render time and average FPS per split.
- **NeRF-Synthetic alpha compositing** moved into `utils/camera_utils.loadCam`, so
  images are composited against the background at load time rather than only in
  `dataset_readers`. The `np.byte` cast in `readCamerasFromTransforms` is also
  fixed to `np.uint8` — `np.byte` is signed, which wrapped values above 127.
- **NeRF-Synthetic test split is disabled.** `readNerfSyntheticInfo` no longer reads
  `transforms_test.json`; `test_cam_infos` is always empty. Poisoned NeRF-Synthetic
  datasets only carry perturbed *training* views, so the test transforms have no
  matching images. Uncomment the two blocks in `scene/dataset_readers.py` to restore
  upstream behaviour if you evaluate on clean NeRF-Synthetic.
- **Stable output folder.** When `-m` is omitted, the run id is drawn once at import
  time (`model_id`) instead of per call.

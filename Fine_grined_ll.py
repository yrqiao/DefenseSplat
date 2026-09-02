#!/usr/bin/env python3
"""DWT high-frequency filtering, with or without Deep Image Matching.

Every image is split into `LL`, `LH`, `HL`, and `HH` with a single-level DWT, the
three high-frequency bands are filtered, and the image is rebuilt from the original
`LL` plus the filtered bands. How the bands are filtered depends on the mode:

Fine-grained (`--fine-grained`, the default)
1. Match each current high-frequency band (`LH`, `HL`, `HH`) against the same band
	of its left-hand-side neighbour image by using Deep Image Matching. The first
	image's left-hand-side neighbour is the last image.
2. Keep only coefficients at matched current-image keypoints and zero the rest, so
	high-frequency detail that is consistent across neighbouring views survives.

Coarse (`--no-fine-grained`)
1. Zero `LH`, `HL`, and `HH` entirely, keeping only `LL`. No matching is performed,
	so Deep Image Matching is not needed, no ordering is required, and images are
	processed independently.

Fine-grained mode walks the images in filename order by default. Pass `--poses
<model>` (or `--order pose`) to instead sequence them along a camera-pose TSP tour,
so each frame's left-hand-side neighbour is the pose-adjacent camera rather than
merely the filename-adjacent one. Poses are read straight from a COLMAP model
(`images.bin` / `images.txt`) or a Blender / NeRF-Synthetic `transforms_*.json`,
so no separate renaming pass is needed and outputs keep their original file names,
staying aligned with COLMAP `sparse/`.

Runs in the `deep-image-matching` environment. Only `--fine-grained` needs Deep
Image Matching; `python-tsp` is optional (a built-in solver is used without it).
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import shutil
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import pywt
from PIL import Image
from tqdm import tqdm


BANDS = ("LH", "HL", "HH")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


@dataclass(frozen=True)
class ImageRecord:
	"""Original image path and generated DIM image name."""

	source_path: Path
	dim_name: str


def natural_key(path: Path) -> list[object]:
	"""Sort paths naturally, so `2.png` comes before `10.png`."""
	return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def list_images(input_dir: Path, extensions: Iterable[str] = IMAGE_EXTENSIONS) -> list[Path]:
	"""Return image files from `input_dir` in deterministic natural order."""
	allowed = {ext.lower() for ext in extensions}
	images = [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in allowed]
	return sorted(images, key=natural_key)


def load_rgb_float(path: Path) -> tuple[np.ndarray, tuple[int, int]]:
	"""Load an image as RGB float32 in `[0, 255]` and return original `(height, width)`."""
	with Image.open(path) as image:
		rgb = image.convert("RGB")
		arr = np.asarray(rgb, dtype=np.float32)
	return arr, arr.shape[:2]


def save_rgb_uint8(path: Path, image: np.ndarray) -> None:
	"""Save an RGB array after clipping to uint8."""
	path.parent.mkdir(parents=True, exist_ok=True)
	out = np.clip(np.rint(image), 0, 255).astype(np.uint8)
	Image.fromarray(out).save(path)


def robust_uint8(values: np.ndarray) -> np.ndarray:
	"""Convert an arbitrary float map to uint8 using robust percentile normalization."""
	finite = values[np.isfinite(values)]
	if finite.size == 0:
		return np.zeros(values.shape, dtype=np.uint8)

	lo, hi = np.percentile(finite, [1.0, 99.0])
	if hi <= lo:
		lo = float(finite.min())
		hi = float(finite.max())
	if hi <= lo:
		return np.zeros(values.shape, dtype=np.uint8)

	normalized = (values - lo) / (hi - lo)
	return np.clip(normalized * 255.0, 0, 255).astype(np.uint8)


def decompose_rgb(
	image: np.ndarray,
	wavelet: str,
	mode: str,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
	"""Apply single-level 2D DWT to each RGB channel."""
	ll_channels: list[np.ndarray] = []
	band_channels: dict[str, list[np.ndarray]] = {band: [] for band in BANDS}

	for channel_idx in range(image.shape[2]):
		ll, (lh, hl, hh) = pywt.dwt2(image[:, :, channel_idx], wavelet, mode=mode)
		ll_channels.append(ll)
		band_channels["LH"].append(lh)
		band_channels["HL"].append(hl)
		band_channels["HH"].append(hh)

	ll_rgb = np.stack(ll_channels, axis=2)
	bands_rgb = {band: np.stack(channels, axis=2) for band, channels in band_channels.items()}
	return ll_rgb, bands_rgb


def reconstruct_rgb(
	ll: np.ndarray,
	bands: dict[str, np.ndarray],
	wavelet: str,
	mode: str,
	output_shape: tuple[int, int],
) -> np.ndarray:
	"""Reconstruct RGB image from DWT coefficients and crop to the original shape."""
	rec_channels = []
	for channel_idx in range(ll.shape[2]):
		rec = pywt.idwt2(
			(
				ll[:, :, channel_idx],
				(
					bands["LH"][:, :, channel_idx],
					bands["HL"][:, :, channel_idx],
					bands["HH"][:, :, channel_idx],
				),
			),
			wavelet,
			mode=mode,
		)
		rec_channels.append(rec[: output_shape[0], : output_shape[1]])
	return np.stack(rec_channels, axis=2)


def band_visualization(band_rgb: np.ndarray) -> np.ndarray:
	"""Build a matcher-friendly grayscale visualization from signed RGB DWT coefficients."""
	magnitude = np.linalg.norm(band_rgb, axis=2)
	return robust_uint8(magnitude)


def create_band_match_inputs(
	records: list[ImageRecord],
	work_dir: Path,
	wavelet: str,
	mode: str,
) -> None:
	"""Create normalized high-frequency band images consumed by Deep Image Matching."""
	for band in BANDS:
		(work_dir / band / "images").mkdir(parents=True, exist_ok=True)

	for record in tqdm(records, desc="Creating DWT band images"):
		image, _ = load_rgb_float(record.source_path)
		_, bands = decompose_rgb(image, wavelet=wavelet, mode=mode)
		for band in BANDS:
			band_img = band_visualization(bands[band])
			Image.fromarray(band_img).save(work_dir / band / "images" / record.dim_name)


def import_deep_image_matching(dim_root: Path):
	"""Import Deep Image Matching from an editable checkout or installed package."""
	dim_src = dim_root / "src"
	if dim_src.exists():
		sys.path.insert(0, str(dim_src))
	try:
		import deep_image_matching as dim  # type: ignore
	except ImportError as exc:
		raise ImportError(
			"Cannot import deep_image_matching. Install it or pass --dim-root pointing to "
			"the deep-image-matching checkout."
		) from exc
	return dim


def run_dim_for_band(
	dim,
	band_dir: Path,
	pipeline: str,
	quality: str,
	tiling: str,
	force_cpu: bool,
	verbose: bool,
	min_inliers: int,
	min_inlier_ratio: float,
) -> tuple[Path, Path]:
	"""Run DIM matching for adjacent left-neighbour pairs in one band folder."""
	image_names = [path.name for path in list_images(band_dir / "images", extensions=(".png",))]
	pair_file = band_dir / "adjacent_pairs.txt"
	with pair_file.open("w", encoding="utf-8") as file:
		file.write(f"{image_names[-1]} {image_names[0]}\n")
		for previous_name, current_name in zip(image_names[:-1], image_names[1:]):
			file.write(f"{previous_name} {current_name}\n")

	args = {
		"dir": band_dir,
		"pipeline": pipeline,
		"strategy": "custom_pairs",
		"pair_file": pair_file,
		"quality": quality,
		"tiling": tiling,
		"camera_options": None,
		"openmvg": None,
		"force": True,
		"skip_reconstruction": True,
		"graph": False,
		"global_feature": None,
		"verbose": verbose,
	}

	config = dim.Config(args)
	config.general["force_cpu"] = force_cpu
	config.general["geom_verification"] = dim.GeometricVerification.NONE
	config.general["min_inliers_per_pair"] = min_inliers
	config.general["min_inlier_ratio_per_pair"] = min_inlier_ratio

	matcher = dim.ImageMatcher(config)
	feature_path, match_path = matcher.run()
	return Path(feature_path), Path(match_path)


def read_current_matched_points(
	feature_path: Path,
	match_path: Path,
	previous_name: str,
	current_name: str,
) -> np.ndarray:
	"""Read current-image keypoint coordinates for a previous/current pair."""
	if not match_path.exists():
		raw_match_path = match_path.parent / "raw_matches.h5"
		match_path = raw_match_path if raw_match_path.exists() else match_path

	with h5py.File(feature_path, "r", libver="latest") as features_file:
		if current_name not in features_file:
			return np.empty((0, 2), dtype=np.float32)
		current_keypoints = np.asarray(features_file[current_name]["keypoints"], dtype=np.float32)

	if not match_path.exists():
		return np.empty((0, 2), dtype=np.float32)

	with h5py.File(match_path, "r", libver="latest") as matches_file:
		if previous_name in matches_file and current_name in matches_file[previous_name]:
			matches = np.asarray(matches_file[previous_name][current_name], dtype=np.int64)
			current_column = 1
		elif current_name in matches_file and previous_name in matches_file[current_name]:
			matches = np.asarray(matches_file[current_name][previous_name], dtype=np.int64)
			current_column = 0
		else:
			raw_match_path = match_path.parent / "raw_matches.h5"
			if raw_match_path.exists() and raw_match_path != match_path:
				return read_current_matched_points(feature_path, raw_match_path, previous_name, current_name)
			return np.empty((0, 2), dtype=np.float32)

	if matches.size == 0:
		return np.empty((0, 2), dtype=np.float32)

	current_indices = matches[:, current_column]
	valid = (current_indices >= 0) & (current_indices < len(current_keypoints))
	if not np.any(valid):
		return np.empty((0, 2), dtype=np.float32)
	return current_keypoints[current_indices[valid]]


def points_to_mask(points: np.ndarray, shape: tuple[int, int], radius: int) -> np.ndarray:
	"""Rasterize matched keypoints to a coefficient mask."""
	mask = np.zeros(shape, dtype=bool)
	if points.size == 0:
		return mask

	xy = np.rint(points).astype(np.int64)
	height, width = shape
	for x, y in xy:
		if 0 <= x < width and 0 <= y < height:
			y0 = max(0, y - radius)
			y1 = min(height, y + radius + 1)
			x0 = max(0, x - radius)
			x1 = min(width, x + radius + 1)
			mask[y0:y1, x0:x1] = True
	return mask


def build_band_masks(
	records: list[ImageRecord],
	match_outputs: dict[str, tuple[Path, Path]],
	radius: int,
) -> dict[str, dict[str, np.ndarray]]:
	"""Build per-band masks from DIM matches with the left-hand-side neighbour."""
	masks: dict[str, dict[str, np.ndarray]] = {record.dim_name: {} for record in records}

	for band, (feature_path, match_path) in match_outputs.items():
		with h5py.File(feature_path, "r", libver="latest") as features_file:
			for record in records:
				if record.dim_name not in features_file:
					continue
				image_size = np.asarray(features_file[record.dim_name].get("image_size", []))
				if image_size.size >= 2:
					height, width = int(image_size[0]), int(image_size[1])
				else:
					keypoints = np.asarray(features_file[record.dim_name]["keypoints"])
					width = int(np.ceil(keypoints[:, 0].max() + 1)) if keypoints.size else 0
					height = int(np.ceil(keypoints[:, 1].max() + 1)) if keypoints.size else 0
				masks[record.dim_name][band] = np.zeros((height, width), dtype=bool)

		for idx in range(len(records)):
			previous_name = records[idx - 1].dim_name
			current_name = records[idx].dim_name
			points = read_current_matched_points(feature_path, match_path, previous_name, current_name)
			if current_name not in masks or band not in masks[current_name]:
				continue
			masks[current_name][band] = points_to_mask(points, masks[current_name][band].shape, radius)

	return masks


def apply_masks_and_reconstruct(
	records: list[ImageRecord],
	output_dir: Path,
	masks: dict[str, dict[str, np.ndarray]],
	wavelet: str,
	mode: str,
) -> list[dict[str, object]]:
	"""Apply coefficient masks, reconstruct images, and save outputs."""
	output_dir.mkdir(parents=True, exist_ok=True)
	summary: list[dict[str, object]] = []

	for idx, record in enumerate(tqdm(records, desc="Reconstructing images")):
		image, original_shape = load_rgb_float(record.source_path)
		ll, bands = decompose_rgb(image, wavelet=wavelet, mode=mode)

		kept_counts: dict[str, int] = {}
		for band in BANDS:
			mask = masks.get(record.dim_name, {}).get(band)
			if mask is None or mask.shape != bands[band].shape[:2]:
				mask = np.zeros(bands[band].shape[:2], dtype=bool)

			kept_counts[band] = int(mask.sum())
			bands[band] = np.where(mask[:, :, None], bands[band], 0.0)

		reconstructed = reconstruct_rgb(ll, bands, wavelet=wavelet, mode=mode, output_shape=original_shape)
		output_path = output_dir / record.source_path.name
		save_rgb_uint8(output_path, reconstructed)
		summary.append(
			{
				"input": str(record.source_path),
				"output": str(output_path),
				"dim_name": record.dim_name,
				"kept_coefficients": kept_counts,
			}
		)

	return summary


# ---------------------------------------------------------------------------
# Camera-pose (TSP) ordering
#
# Fine-grained filtering keeps only the coefficients that survive a match against
# each frame's *left-hand-side neighbour*, so the sequence decides what "neighbour"
# means. Filename order is arbitrary; ordering the frames along a short tour
# through pose space makes every neighbour the nearest camera, which is what the
# multi-view consistency argument assumes.
#
# Pose distance, on camera-to-world SE(3) poses:
#     dist(i, j) = w_rot   * geodesic_angle(R_i, R_j)     # rotation term
#                + w_trans * mean((t_i - t_j) ** 2)       # translation term
#
# The tour is a Hamiltonian *cycle*, matching the wrap-around pairing above (the
# first image's left neighbour is the last one). It is solved with python_tsp's
# Lin-Kernighan when that package is installed, else with a self-contained
# nearest-neighbour + 2-opt fallback.
#
# Only the ordering changes: outputs keep their original file names, so a COLMAP
# scene stays aligned with its sparse/ model.
# ---------------------------------------------------------------------------

ColmapImage = collections.namedtuple("ColmapImage", ["id", "qvec", "tvec", "name"])


def _read_record_bytes(fid, num_bytes, format_char_sequence, endian="<"):
	"""Read and unpack the next bytes from a binary COLMAP file."""
	return struct.unpack(endian + format_char_sequence, fid.read(num_bytes))


def read_colmap_images_binary(path: Path) -> dict[int, ColmapImage]:
	"""Read camera extrinsics from a COLMAP `images.bin` (2D points are skipped)."""
	images: dict[int, ColmapImage] = {}
	with open(path, "rb") as fid:
		num_reg_images = _read_record_bytes(fid, 8, "Q")[0]
		for _ in range(num_reg_images):
			props = _read_record_bytes(fid, 64, "idddddddi")
			image_id = props[0]
			qvec = np.array(props[1:5], dtype=np.float64)
			tvec = np.array(props[5:8], dtype=np.float64)
			name = ""
			char = _read_record_bytes(fid, 1, "c")[0]
			while char != b"\x00":
				name += char.decode("utf-8")
				char = _read_record_bytes(fid, 1, "c")[0]
			num_points2D = _read_record_bytes(fid, 8, "Q")[0]
			fid.seek(24 * num_points2D, os.SEEK_CUR)
			images[image_id] = ColmapImage(image_id, qvec, tvec, name)
	return images


def read_colmap_images_text(path: Path) -> dict[int, ColmapImage]:
	"""Read camera extrinsics from a COLMAP `images.txt`."""
	images: dict[int, ColmapImage] = {}
	with open(path, "r", encoding="utf-8") as fid:
		while True:
			line = fid.readline()
			if not line:
				break
			line = line.strip()
			if not line or line.startswith("#"):
				continue
			elems = line.split()
			image_id = int(elems[0])
			qvec = np.array(tuple(map(float, elems[1:5])), dtype=np.float64)
			tvec = np.array(tuple(map(float, elems[5:8])), dtype=np.float64)
			name = elems[9]
			fid.readline()
			images[image_id] = ColmapImage(image_id, qvec, tvec, name)
	return images


def resolve_colmap_images_file(colmap_path: Path) -> Path:
	"""Resolve a user-supplied COLMAP path to a concrete images.bin/.txt file."""
	path = colmap_path.expanduser().resolve()
	if path.is_file():
		return path
	candidates = [
		path / "images.bin",
		path / "images.txt",
		path / "sparse" / "0" / "images.bin",
		path / "sparse" / "0" / "images.txt",
		path / "0" / "images.bin",
		path / "0" / "images.txt",
	]
	for candidate in candidates:
		if candidate.exists():
			return candidate
	raise FileNotFoundError(f"No images.bin/images.txt found under COLMAP path: {colmap_path}")


def read_colmap_images(colmap_path: Path) -> dict[int, ColmapImage]:
	"""Load COLMAP camera extrinsics from a model directory or a direct images file."""
	images_file = resolve_colmap_images_file(colmap_path)
	if images_file.suffix == ".bin":
		return read_colmap_images_binary(images_file)
	if images_file.suffix == ".txt":
		return read_colmap_images_text(images_file)
	raise ValueError(f"Unsupported COLMAP images file (expected .bin/.txt): {images_file}")


def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
	"""Quaternion (w, x, y, z) to rotation matrix, COLMAP convention."""
	w, x, y, z = qvec
	return np.array(
		[
			[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
			[2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
			[2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
		]
	)


def c2w_from_colmap(qvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
	"""Build a 4x4 camera-to-world matrix from a COLMAP world-to-camera pose."""
	w2c = np.eye(4, dtype=np.float64)
	w2c[:3, :3] = qvec_to_rotmat(qvec)
	w2c[:3, 3] = tvec
	return np.linalg.inv(w2c)


def poses_from_colmap(colmap_path: Path) -> tuple[list[str], np.ndarray]:
	"""Return image names and camera-to-world matrices from a COLMAP model."""
	images = read_colmap_images(colmap_path)
	image_ids = sorted(images)
	names = [Path(images[i].name).name for i in image_ids]
	c2w = np.stack([c2w_from_colmap(images[i].qvec, images[i].tvec) for i in image_ids])
	return names, c2w


def poses_from_transforms(
	path: Path, extension: str, legacy_translation: bool
) -> tuple[list[str], np.ndarray]:
	"""Return image names and camera-to-world matrices from a Blender transforms file.

	The stored `transform_matrix` is already camera-to-world in Blender/OpenGL axes
	(Y up, Z back); columns 1 and 2 are negated to reach the COLMAP convention
	(Y down, Z forward), matching `readCamerasFromTransforms` in 3DGS.

	`legacy_translation` reproduces the extra transpose that `get_c2w_from_caminfo`
	applied in `pose_rearrange.ipynb`. It yields a wrong camera centre and is kept
	only to reproduce orderings generated before the fix.
	"""
	with open(path) as file:
		contents = json.load(file)

	names: list[str] = []
	mats: list[np.ndarray] = []
	for frame in contents["frames"]:
		c2w = np.array(frame["transform_matrix"], dtype=np.float64)
		c2w[:3, 1:3] *= -1  # Blender/OpenGL -> COLMAP axes

		if legacy_translation:
			# 3DGS stores R as the c2w rotation and T as the w2c translation; the
			# notebook then recovered the centre as -R.T @ T instead of -R @ T.
			rot_c2w = c2w[:3, :3]
			t_w2c = -rot_c2w.T @ c2w[:3, 3]
			c2w = c2w.copy()
			c2w[:3, 3] = -rot_c2w.T @ t_w2c

		names.append(Path(frame["file_path"]).name + extension)
		mats.append(c2w)

	return names, np.stack(mats)


def load_poses(
	pose_path: Path, blender_extension: str, legacy_translation: bool
) -> tuple[list[str], np.ndarray]:
	"""Load poses from a COLMAP model (dir, images.bin, images.txt) or transforms_*.json."""
	path = pose_path.expanduser()
	if path.is_file() and path.suffix.lower() == ".json":
		return poses_from_transforms(path.resolve(), blender_extension, legacy_translation)
	if legacy_translation:
		print("Note: --legacy-translation only affects transforms_*.json inputs; ignoring.")
	return poses_from_colmap(path)


def pose_distance_matrix(c2w: np.ndarray, rot_weight: float, trans_weight: float) -> np.ndarray:
	"""Pairwise `w_rot * geodesic(R_i, R_j) + w_trans * mse(t_i, t_j)` over SE(3) poses.

	The geodesic term is the rotation angle of `R_i @ R_j.T`, which is what the norm
	of the SO(3) logarithm evaluates to. Computing it directly keeps this on numpy
	alone. Vectorized over the upper triangle: a per-pair Python loop cost O(n^2)
	calls and became the bottleneck on scenes with many hundreds of views.
	"""
	rot = c2w[:, :3, :3]
	trans = c2w[:, :3, 3]

	n = len(c2w)
	i, j = np.triu_indices(n, k=1)

	relative = rot[i] @ np.transpose(rot[j], (0, 2, 1))
	trace = np.trace(relative, axis1=1, axis2=2)
	rot_loss = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
	trans_loss = ((trans[i] - trans[j]) ** 2).mean(axis=-1)
	pair = rot_weight * rot_loss + trans_weight * trans_loss

	distance = np.zeros((n, n), dtype=np.float64)
	distance[i, j] = pair
	distance[j, i] = pair
	return distance


def _tour_length(distances: np.ndarray, tour: list[int]) -> float:
	order = np.asarray(tour)
	return float(distances[order, np.roll(order, -1)].sum())


def nearest_neighbour_two_opt(distances: np.ndarray, max_passes: int = 80) -> list[int]:
	"""Closed-tour TSP heuristic: nearest-neighbour build + 2-opt refinement."""
	count = distances.shape[0]
	if count <= 3:
		return list(range(count))

	unvisited = set(range(1, count))
	tour = [0]
	current = 0
	while unvisited:
		nxt = min(unvisited, key=lambda j: distances[current, j])
		unvisited.discard(nxt)
		tour.append(nxt)
		current = nxt

	improved = True
	passes = 0
	while improved and passes < max_passes:
		improved = False
		passes += 1
		for i in range(count - 1):
			node_a, node_b = tour[i], tour[i + 1]
			for k in range(i + 2, count):
				node_c = tour[k]
				node_d = tour[(k + 1) % count]
				if node_d == node_a:
					continue
				delta = (distances[node_a, node_c] + distances[node_b, node_d]) - (
					distances[node_a, node_b] + distances[node_c, node_d]
				)
				if delta < -1e-12:
					tour[i + 1 : k + 1] = tour[i + 1 : k + 1][::-1]
					improved = True
					node_b = tour[i + 1]
	return tour


def solve_tsp_order(distances: np.ndarray, seed: int) -> tuple[list[int], str]:
	"""Return a short closed tour; prefer python_tsp's Lin-Kernighan when installed.

	`solve_tsp_lin_kernighan` draws its random starting tour with `random.sample`,
	so the standard library generator is what has to be seeded. Seeding numpy alone
	-- as this function and `pose_rearrange.ipynb` used to -- left the solver
	non-reproducible: the same seed could yield different tours across runs.
	"""
	try:
		from python_tsp.heuristics import solve_tsp_lin_kernighan
	except ImportError:
		return nearest_neighbour_two_opt(distances), "nearest_neighbour+2opt (python_tsp not installed)"

	random.seed(seed)
	np.random.seed(seed)
	try:
		permutation, _ = solve_tsp_lin_kernighan(distances)
	except Exception as exc:  # noqa: BLE001 - fall back rather than lose the run
		print(f"  WARNING: Lin-Kernighan failed ({exc!r}); falling back to nearest-neighbour + 2-opt.")
		return nearest_neighbour_two_opt(distances), "nearest_neighbour+2opt (fallback)"
	return list(permutation), "lin_kernighan"


def order_by_camera_pose(
	image_paths: list[Path],
	pose_path: Path,
	rot_weight: float = 1.0,
	trans_weight: float = 1.0,
	start_image: str | None = None,
	seed: int = 0,
	blender_extension: str = ".png",
	legacy_translation: bool = False,
	verbose: bool = False,
) -> list[Path]:
	"""Reorder `image_paths` along a camera-pose TSP tour, keeping their file names."""
	names, c2w = load_poses(pose_path, blender_extension, legacy_translation)
	index_by_name = {name: idx for idx, name in enumerate(names)}
	lower_lookup = {name.lower(): name for name in names}

	matched: list[Path] = []
	matched_indices: list[int] = []
	missing: list[Path] = []
	for path in image_paths:
		if path.name in index_by_name:
			matched.append(path)
			matched_indices.append(index_by_name[path.name])
		elif path.name.lower() in lower_lookup:
			matched.append(path)
			matched_indices.append(index_by_name[lower_lookup[path.name.lower()]])
		else:
			missing.append(path)

	if len(matched) < 2:
		raise ValueError(
			"Camera-pose ordering needs >=2 input images present in the pose file; "
			f"matched {len(matched)} of {len(image_paths)}."
		)

	distances = pose_distance_matrix(c2w[matched_indices], rot_weight, trans_weight)
	tour, solver = solve_tsp_order(distances, seed)
	ordered = [matched[i] for i in tour]

	ordered_names = [path.name for path in ordered]
	if start_image is not None and start_image in ordered_names:
		pivot = ordered_names.index(start_image)
	else:
		if start_image is not None:
			print(f"  start image '{start_image}' not found among matched frames; using natural-first.")
		pivot = min(range(len(ordered)), key=lambda i: natural_key(ordered[i]))
	ordered = ordered[pivot:] + ordered[:pivot]

	mean_step = _tour_length(distances, tour) / len(ordered)
	print(
		f"Camera-pose ordering: matched {len(matched)}/{len(image_paths)} images, "
		f"solver={solver}, mean consecutive pose-distance={mean_step:.5f}."
	)
	if missing:
		print(
			f"  WARNING: {len(missing)} image(s) lack a pose and were appended in "
			"filename order; their neighbours are not pose-adjacent."
		)
		if verbose:
			for path in missing:
				print(f"    - {path.name}")
		ordered.extend(sorted(missing, key=natural_key))

	return ordered


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Filter DWT LH/HL/HH bands (optionally with Deep Image Matching) and reconstruct images."
	)
	parser.add_argument(
		"input_folder",
		type=Path,
		help="Folder with input images. Processed in filename order, or camera-pose order when --poses is given.",
	)
	parser.add_argument("output_folder", type=Path, help="Folder where processed images will be written.")
	parser.add_argument(
		"--fine-grained",
		action=argparse.BooleanOptionalAction,
		default=True,
		help="Keep high-frequency coefficients that Deep Image Matching matches against the "
		"left-hand-side neighbour (default). With --no-fine-grained, LH/HL/HH are dropped "
		"entirely and only LL is kept, which needs neither matching nor pose ordering.",
	)

	dim_group = parser.add_argument_group("Deep Image Matching (fine-grained mode only)")
	dim_group.add_argument("--dim-root", type=Path, default=Path("/home/qyr/deep-image-matching"))
	dim_group.add_argument("--work-dir", type=Path, default=None, help="Temporary DIM working folder to keep/reuse.")
	dim_group.add_argument("--keep-work-dir", action="store_true", help="Do not delete the auto-created temporary work folder.")
	dim_group.add_argument("--pipeline", default="superpoint+lightglue", help="Deep Image Matching pipeline.")
	dim_group.add_argument("--quality", default="high", choices=["lowest", "low", "medium", "high", "highest"])
	dim_group.add_argument("--tiling", default="none", choices=["none", "preselection", "grid", "exhaustive", "preselection_affine_transform"])
	dim_group.add_argument("--force-cpu", action="store_true", help="Force DIM to run on CPU.")
	dim_group.add_argument("--min-inliers", type=int, default=1, help="DIM minimum inliers per pair after verification.")
	dim_group.add_argument("--min-inlier-ratio", type=float, default=0.0, help="DIM minimum inlier ratio per pair.")

	dwt_group = parser.add_argument_group("DWT")
	dwt_group.add_argument("--wavelet", default="haar", help="PyWavelets wavelet name.")
	dwt_group.add_argument("--dwt-mode", default="symmetric", help="PyWavelets signal extension mode.")
	dwt_group.add_argument("--mask-radius", type=int, default=3, help="Radius around each matched coefficient to keep.")

	pose_group = parser.add_argument_group("Camera-pose ordering (fine-grained mode only)")
	pose_group.add_argument(
		"--poses",
		"--colmap",
		dest="poses",
		type=Path,
		default=None,
		help="COLMAP model dir (with images.bin/.txt or sparse/0), a direct images.bin/.txt, "
		"or a Blender transforms_*.json. Enables camera-pose TSP ordering.",
	)
	pose_group.add_argument(
		"--order",
		choices=["auto", "filename", "pose"],
		default="auto",
		help="Sequencing for left-neighbour matching: 'pose' (needs --poses), 'filename', "
		"or 'auto' (pose when --poses is given, else filename).",
	)
	pose_group.add_argument("--rot-weight", type=float, default=1.0, help="Weight of the geodesic rotation term in the pose distance.")
	pose_group.add_argument("--trans-weight", type=float, default=1.0, help="Weight of the translation MSE term in the pose distance.")
	pose_group.add_argument("--start-image", type=str, default=None, help="Filename placed first in the pose-ordered sequence (tour is cyclic; default: natural-first).")
	pose_group.add_argument("--seed", type=int, default=0, help="Seed for the Lin-Kernighan TSP solver.")
	pose_group.add_argument("--blender-extension", default=".png", help="Extension appended to file_path entries of a transforms_*.json.")
	pose_group.add_argument(
		"--legacy-translation",
		action="store_true",
		help="Reproduce the wrong camera centre used by pose_rearrange.ipynb for "
		"transforms_*.json inputs. Only for reproducing earlier orderings.",
	)

	parser.add_argument("--verbose", action="store_true", help="Enable verbose DIM logs and per-image warnings.")
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	input_dir = args.input_folder.expanduser().resolve()
	output_dir = args.output_folder.expanduser().resolve()

	if args.mask_radius < 0:
		raise ValueError("--mask-radius must be non-negative")
	if not input_dir.exists() or not input_dir.is_dir():
		raise FileNotFoundError(f"Input folder does not exist: {input_dir}")

	image_paths = list_images(input_dir)
	if not image_paths:
		raise ValueError(f"No images found in {input_dir}")
	if args.fine_grained and len(image_paths) < 2:
		raise ValueError("Fine-grained mode needs at least two images for left-hand-side neighbour matching.")

	ordering_label = "none"
	if args.fine_grained:
		if args.order == "pose" and args.poses is None:
			raise ValueError("--order pose requires --poses pointing to a COLMAP model or a transforms_*.json.")
		use_pose_order = args.order == "pose" or (args.order == "auto" and args.poses is not None)
		if use_pose_order:
			image_paths = order_by_camera_pose(
				image_paths,
				args.poses,
				rot_weight=args.rot_weight,
				trans_weight=args.trans_weight,
				start_image=args.start_image,
				seed=args.seed,
				blender_extension=args.blender_extension,
				legacy_translation=args.legacy_translation,
				verbose=args.verbose,
			)
		else:
			print(f"Filename ordering: {len(image_paths)} images (pass --poses for camera-pose order).")
		ordering_label = "pose" if use_pose_order else "filename"
	elif args.poses is not None or args.order == "pose":
		# Coarse mode zeroes every band, so no image ever looks at a neighbour.
		print("Coarse mode (--no-fine-grained): images are independent, so the ordering options are ignored.")

	records = [ImageRecord(source_path=path, dim_name=f"{idx:06d}.png") for idx, path in enumerate(image_paths)]

	auto_temp_dir: tempfile.TemporaryDirectory[str] | None = None
	work_dir: Path | None = None
	if args.fine_grained:
		if args.work_dir is None:
			auto_temp_dir = tempfile.TemporaryDirectory(prefix="dwt_dim_")
			work_dir = Path(auto_temp_dir.name)
		else:
			work_dir = args.work_dir.expanduser().resolve()
			if work_dir.exists():
				shutil.rmtree(work_dir)
			work_dir.mkdir(parents=True, exist_ok=True)

	try:
		if args.fine_grained:
			dim = import_deep_image_matching(args.dim_root.expanduser().resolve())
			create_band_match_inputs(records, work_dir, wavelet=args.wavelet, mode=args.dwt_mode)

			match_outputs: dict[str, tuple[Path, Path]] = {}
			for band in BANDS:
				print(f"\n=== Running Deep Image Matching for {band} bands ===")
				match_outputs[band] = run_dim_for_band(
					dim=dim,
					band_dir=work_dir / band,
					pipeline=args.pipeline,
					quality=args.quality,
					tiling=args.tiling,
					force_cpu=args.force_cpu,
					verbose=args.verbose,
					min_inliers=args.min_inliers,
					min_inlier_ratio=args.min_inlier_ratio,
				)

			masks = build_band_masks(records, match_outputs, radius=args.mask_radius)
		else:
			# Every band mask stays empty, so apply_masks_and_reconstruct zeros LH/HL/HH
			# and rebuilds each image from its LL band alone.
			print(f"Fine-grained matching disabled: dropping {', '.join(BANDS)} for every image.")
			masks = {}

		summary = apply_masks_and_reconstruct(
			records=records,
			output_dir=output_dir,
			masks=masks,
			wavelet=args.wavelet,
			mode=args.dwt_mode,
		)

		summary_path = output_dir / "dwt_dim_summary.json"
		with summary_path.open("w", encoding="utf-8") as file:
			json.dump(
				{
					"input_folder": str(input_dir),
					"output_folder": str(output_dir),
					"work_dir": str(work_dir) if work_dir is not None else None,
					"fine_grained": bool(args.fine_grained),
					"ordering": ordering_label,
					"poses": str(args.poses) if args.poses is not None else None,
					"bands": BANDS,
					"image_count": len(records),
					"items": summary,
				},
				file,
				indent=2,
			)
		print(f"\nDone. Processed images saved to: {output_dir}")
		print(f"Summary saved to: {summary_path}")
	finally:
		if auto_temp_dir is not None and not args.keep_work_dir:
			auto_temp_dir.cleanup()


if __name__ == "__main__":
	main()

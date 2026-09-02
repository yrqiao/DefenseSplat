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
	so Deep Image Matching is not needed and images are processed independently.

In fine-grained mode the input folder should already be in the desired
camera-pose/TSP order, e.g. the order produced by `pose_rearrange.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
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


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Use Deep Image Matching on DWT LH/HL/HH bands and reconstruct processed images."
	)
	parser.add_argument("input_folder", type=Path, help="Folder containing pose-rearranged input images.")
	parser.add_argument("output_folder", type=Path, help="Folder where processed images will be written.")
	parser.add_argument(
		"--fine-grained",
		action=argparse.BooleanOptionalAction,
		default=True,
		help="Keep high-frequency coefficients that Deep Image Matching matches against the "
		"left-hand-side neighbour (default). With --no-fine-grained, LH/HL/HH are dropped "
		"entirely and only LL is kept, which needs neither matching nor pose ordering.",
	)
	parser.add_argument("--dim-root", type=Path, default=Path("/home/qyr/deep-image-matching"))
	parser.add_argument("--work-dir", type=Path, default=None, help="Temporary DIM working folder to keep/reuse.")
	parser.add_argument("--keep-work-dir", action="store_true", help="Do not delete the auto-created temporary work folder.")
	parser.add_argument("--pipeline", default="superpoint+lightglue", help="Deep Image Matching pipeline.")
	parser.add_argument("--quality", default="high", choices=["lowest", "low", "medium", "high", "highest"])
	parser.add_argument("--tiling", default="none", choices=["none", "preselection", "grid", "exhaustive", "preselection_affine_transform"])
	parser.add_argument("--force-cpu", action="store_true", help="Force DIM to run on CPU.")
	parser.add_argument("--verbose", action="store_true", help="Enable verbose DIM logs.")
	parser.add_argument("--wavelet", default="haar", help="PyWavelets wavelet name.")
	parser.add_argument("--dwt-mode", default="symmetric", help="PyWavelets signal extension mode.")
	parser.add_argument("--mask-radius", type=int, default=3, help="Radius around each matched coefficient to keep.")
	parser.add_argument("--min-inliers", type=int, default=1, help="DIM minimum inliers per pair after verification.")
	parser.add_argument("--min-inlier-ratio", type=float, default=0.0, help="DIM minimum inlier ratio per pair.")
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

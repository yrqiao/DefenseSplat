from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean

from PIL import Image
import torch
import torchvision.transforms.functional as tf
from tqdm import tqdm

from lpipsPyTorch.modules.lpips import LPIPS
from utils.image_utils import psnr
from utils.loss_utils import ssim


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ABLATION_DIR = ROOT / "output_ablation"
DEFAULT_GPU_LOG_DIR = ROOT / "GPU_Memory_Log"
DEFAULT_FULL_RES_DATA_ROOT = Path("/home/qyr/360_v2")
DEFAULT_TAUS = ("0.8", "1.6", "3.2")
DEFAULT_SCENES = ("bicycle", "garden", "room", "bonsai", "counter", "flowers", "kitchen", "stump", "treehill")
DEFAULT_VARIANT = "median_filter"
DEFAULT_IMAGE_SPLIT = "train"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
GPU_LOG_PATTERN = re.compile(r"^\[(?P<timestamp>[^\]]+)\].*?\[(?P<memory_mb>\d+)\] MB$")
PLY_VERTEX_PATTERN = re.compile(r"^element vertex (?P<count>\d+)$")
CFG_SOURCE_PATH_PATTERN = re.compile(r"source_path='(?P<source_path>[^']+)'")
CFG_EVAL_PATTERN = re.compile(r"eval=(?P<eval>True|False)")
VARIANT_SUFFIXES = (
	"_gaussian_blur",
	"_median_filter",
	"_clean_ll",
	"_fine_ll",
	"_ll2",
	"_ll",
	"_fine_ll_r0",
)


@dataclass
class SceneMetrics:
	scene: str
	tau: str
	training_time_seconds: float
	num_gaussians: int
	gpu_peak_memory_mb: int
	psnr: float
	ssim: float
	lpips: float


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Aggregate average training/runtime/image metrics for ablation scenes."
	)
	parser.add_argument(
		"--output-ablation-dir",
		type=Path,
		default=DEFAULT_OUTPUT_ABLATION_DIR,
		help="Directory containing scene outputs such as counter_ll_tau0p8.",
	)
	parser.add_argument(
		"--gpu-log-dir",
		type=Path,
		default=DEFAULT_GPU_LOG_DIR,
		help="Directory containing GPU memory logs.",
	)
	parser.add_argument(
		"--full-res-data-root",
		type=Path,
		default=DEFAULT_FULL_RES_DATA_ROOT,
		help="Root directory containing full-resolution 360_v2 scenes with images folders.",
	)
	parser.add_argument(
		"--taus",
		nargs="+",
		default=list(DEFAULT_TAUS),
		help="Tau values to summarize, e.g. 0.8 1.6 3.2.",
	)
	parser.add_argument(
		"--scenes",
		nargs="+",
		default=list(DEFAULT_SCENES),
		help="Scene name prefixes to include, e.g. bicycle garden room.",
	)
	parser.add_argument(
		"--variant",
		type=str,
		default=DEFAULT_VARIANT,
		help="Scene variant to evaluate without mixing variants, e.g. ll, fine_ll, clean_ll, gaussian_blur.",
	)
	parser.add_argument(
		"--iteration",
		type=int,
		default=30000,
		help="Iteration whose rendered training images should be evaluated.",
	)
	parser.add_argument(
		"--device",
		choices=("auto", "cuda", "cpu"),
		default="auto",
		help="Device used for PSNR/SSIM/LPIPS evaluation.",
	)
	parser.add_argument(
		"--scene-filter",
		type=str,
		default="",
		help="Optional extra substring filter applied after --scenes.",
	)
	parser.add_argument(
		"--json",
		action="store_true",
		help="Print the summary as JSON in addition to the human-readable table.",
	)
	return parser.parse_args()


def canonical_tau_token(tau: str) -> str:
	normalized = tau.strip().lower().replace("tau=", "")
	return normalized.replace(".", "p")


def canonical_tau_value(tau: str) -> str:
	normalized = tau.strip().lower().replace("tau=", "")
	return normalized.replace("p", ".")


def resolve_device(device_arg: str) -> torch.device:
	if device_arg == "cpu":
		return torch.device("cpu")
	if device_arg == "cuda":
		if not torch.cuda.is_available():
			raise RuntimeError("CUDA was requested but is not available.")
		return torch.device("cuda")
	if torch.cuda.is_available():
		return torch.device("cuda")
	return torch.device("cpu")


def discover_scene_dirs(
	output_ablation_dir: Path,
	tau: str,
	scenes: list[str],
	variant: str,
	scene_filter: str,
) -> list[Path]:
	tau_token = canonical_tau_token(tau)
	variant_token = variant.strip().lower()
	expected_scene_names = {
		f"{scene.strip().lower()}_{variant_token}"
		for scene in scenes
		if scene.strip()
	}
	scene_dirs = []
	for entry in sorted(output_ablation_dir.iterdir()):
		if not entry.is_dir():
			continue
		if entry.name == "render_logs":
			continue
		if not entry.name.endswith(f"_tau{tau_token}"):
			continue
		scene_name = entry.name[: -(len(f"_tau{tau_token}"))]
		if expected_scene_names and scene_name.lower() not in expected_scene_names:
			continue
		if scene_filter and scene_filter not in entry.name:
			continue
		scene_dirs.append(entry)
	return scene_dirs


def parse_gpu_log(log_path: Path) -> tuple[float, int]:
	first_timestamp = None
	last_timestamp = None
	peak_memory_mb = 0

	with log_path.open("r", encoding="utf-8") as handle:
		for raw_line in handle:
			line = raw_line.strip()
			if not line:
				continue
			match = GPU_LOG_PATTERN.match(line)
			if match is None:
				continue
			timestamp = datetime.strptime(match.group("timestamp"), "%Y-%m-%d %H:%M:%S")
			memory_mb = int(match.group("memory_mb"))
			if first_timestamp is None:
				first_timestamp = timestamp
			last_timestamp = timestamp
			peak_memory_mb = max(peak_memory_mb, memory_mb)

	if first_timestamp is None or last_timestamp is None:
		raise RuntimeError(f"Could not parse timestamps from {log_path}")

	duration_seconds = max((last_timestamp - first_timestamp).total_seconds(), 0.0)
	return duration_seconds, peak_memory_mb


def find_latest_point_cloud(scene_dir: Path) -> Path:
	point_cloud_root = scene_dir / "point_cloud"
	candidates: list[tuple[int, Path]] = []

	for candidate in point_cloud_root.glob("iteration_*/point_cloud.ply"):
		iteration_name = candidate.parent.name
		try:
			iteration = int(iteration_name.split("_")[-1])
		except ValueError:
			continue
		candidates.append((iteration, candidate))

	if not candidates:
		raise FileNotFoundError(f"No point cloud found under {point_cloud_root}")

	return max(candidates, key=lambda item: item[0])[1]


def read_gaussian_count(ply_path: Path) -> int:
	with ply_path.open("rb") as handle:
		for raw_line in handle:
			line = raw_line.decode("ascii", errors="ignore").strip()
			if line == "end_header":
				break
			match = PLY_VERTEX_PATTERN.match(line)
			if match is not None:
				return int(match.group("count"))

	raise RuntimeError(f"Could not find vertex count in {ply_path}")


def load_image_tensor(image_path: Path, device: torch.device) -> torch.Tensor:
	image = Image.open(image_path).convert("RGB")
	return tf.to_tensor(image).unsqueeze(0).to(device)


def resize_image_long_side(image: Image.Image, target_long_side: int = 1600) -> Image.Image:
	orig_w, orig_h = image.size
	long_side = max(orig_w, orig_h)
	if long_side <= target_long_side:
		return image
	scale = long_side / target_long_side
	new_size = (int(orig_w / scale), int(orig_h / scale))
	return image.resize(new_size, Image.Resampling.LANCZOS)


def load_resized_full_res_image_tensor(image_path: Path, device: torch.device) -> torch.Tensor:
	image = Image.open(image_path).convert("RGB")
	image = resize_image_long_side(image, target_long_side=1600)
	return tf.to_tensor(image).unsqueeze(0).to(device)


def read_cfg_source_path(scene_dir: Path) -> Path:
	cfg_path = scene_dir / "cfg_args"
	cfg_text = cfg_path.read_text(encoding="utf-8")
	match = CFG_SOURCE_PATH_PATTERN.search(cfg_text)
	if match is None:
		raise RuntimeError(f"Could not parse source_path from {cfg_path}")
	return Path(match.group("source_path"))


def read_cfg_eval(scene_dir: Path) -> bool:
	cfg_path = scene_dir / "cfg_args"
	cfg_text = cfg_path.read_text(encoding="utf-8")
	match = CFG_EVAL_PATTERN.search(cfg_text)
	if match is None:
		return False
	return match.group("eval") == "True"


def extract_scene_name(scene_dir: Path) -> str:
	model_name = scene_dir.name.rsplit("_tau", 1)[0]
	for suffix in VARIANT_SUFFIXES:
		if model_name.endswith(suffix):
			return model_name[: -len(suffix)]
	return model_name


def load_train_image_names(scene_dir: Path) -> list[str]:
	cameras_path = scene_dir / "cameras.json"
	with cameras_path.open("r", encoding="utf-8") as handle:
		camera_entries = json.load(handle)
	image_names = [entry["img_name"] for entry in camera_entries]
	if not read_cfg_eval(scene_dir):
		return image_names

	source_path = str(read_cfg_source_path(scene_dir))
	if "360" in source_path:
		sorted_names = sorted(image_names)
		test_names = {name for idx, name in enumerate(sorted_names) if idx % 8 == 0}
		return [name for name in sorted_names if name not in test_names]

	return image_names


def ensure_rendered_outputs(scene_dir: Path, iteration: int) -> Path:
	eval_root = scene_dir / DEFAULT_IMAGE_SPLIT / f"ours_{iteration}"
	renders_dir = eval_root / "renders"

	render_paths = sorted(
		path for path in renders_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
	) if renders_dir.is_dir() else []

	if render_paths:
		return renders_dir
	raise FileNotFoundError(
		f"Expected existing rendered images under {eval_root}, but found renders={len(render_paths)}."
	)


def compute_image_metrics(
	scene_dir: Path,
	iteration: int,
	device: torch.device,
	lpips_model: LPIPS,
	full_res_data_root: Path,
) -> tuple[float, float, float]:
	renders_dir = ensure_rendered_outputs(scene_dir, iteration)
	render_paths_by_name = {
		path.name: path
		for path in renders_dir.iterdir()
		if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
	}
	train_image_names = load_train_image_names(scene_dir)
	scene_name = extract_scene_name(scene_dir)
	full_res_images_dir = full_res_data_root / scene_name / "images"
	if not full_res_images_dir.is_dir():
		raise FileNotFoundError(f"Full-resolution image directory not found: {full_res_images_dir}")

	psnr_values = []
	ssim_values = []
	lpips_values = []
	missing_source_images = []

	with torch.inference_mode():
		for render_file_name in tqdm(sorted(render_paths_by_name), desc=f"Metric evaluation for {scene_dir.name}", leave=False):
			render_index = int(Path(render_file_name).stem)
			if render_index >= len(train_image_names):
				raise IndexError(
					f"Render index {render_index} is out of range for {scene_dir.name}; only {len(train_image_names)} train images are known."
				)
			render_path = render_paths_by_name[render_file_name]
			source_image_name = train_image_names[render_index]
			gt_path = full_res_images_dir / source_image_name
			if not gt_path.is_file():
				missing_source_images.append(source_image_name)
				continue

			render_tensor = load_image_tensor(render_path, device)
			gt_tensor = load_resized_full_res_image_tensor(gt_path, device)
			if render_tensor.shape[-2:] != gt_tensor.shape[-2:]:
				raise ValueError(
					f"Shape mismatch for {scene_dir.name} image {source_image_name}: render {tuple(render_tensor.shape[-2:])} vs resized gt {tuple(gt_tensor.shape[-2:])}."
				)

			psnr_values.append(psnr(render_tensor, gt_tensor).mean().item())
			ssim_values.append(ssim(render_tensor, gt_tensor).item())
			lpips_values.append(lpips_model(render_tensor, gt_tensor).mean().item())

	if missing_source_images:
		print(
			f"Warning: skipped {len(missing_source_images)} renders for {scene_dir.name} because matching full-resolution source images were missing."
		)
	if not psnr_values:
		raise FileNotFoundError(
			f"No full-resolution GT images from {full_res_images_dir} could be paired with renders for {scene_dir.name}."
		)

	return mean(psnr_values), mean(ssim_values), mean(lpips_values)


def compute_scene_metrics(
	scene_dir: Path,
	tau: str,
	gpu_log_dir: Path,
	iteration: int,
	device: torch.device,
	lpips_model: LPIPS,
	full_res_data_root: Path,
) -> SceneMetrics:
	log_path = gpu_log_dir / f"gpu_{scene_dir.name}.log"
	if not log_path.is_file():
		raise FileNotFoundError(f"Missing GPU log: {log_path}")

	training_time_seconds, gpu_peak_memory_mb = parse_gpu_log(log_path)
	point_cloud_path = find_latest_point_cloud(scene_dir)
	num_gaussians = read_gaussian_count(point_cloud_path)
	scene_psnr, scene_ssim, scene_lpips = compute_image_metrics(
		scene_dir,
		iteration,
		device,
		lpips_model,
		full_res_data_root,
	)

	return SceneMetrics(
		scene=scene_dir.name,
		tau=canonical_tau_value(tau),
		training_time_seconds=training_time_seconds,
		num_gaussians=num_gaussians,
		gpu_peak_memory_mb=gpu_peak_memory_mb,
		psnr=scene_psnr,
		ssim=scene_ssim,
		lpips=scene_lpips,
	)


def average_scene_metrics(scene_metrics: list[SceneMetrics]) -> dict[str, float]:
	return {
		"training_time_seconds": mean(item.training_time_seconds for item in scene_metrics),
		"num_gaussians": mean(item.num_gaussians for item in scene_metrics),
		"gpu_peak_memory_mb": mean(item.gpu_peak_memory_mb for item in scene_metrics),
		"psnr": mean(item.psnr for item in scene_metrics),
		"ssim": mean(item.ssim for item in scene_metrics),
		"lpips": mean(item.lpips for item in scene_metrics),
	}


def format_duration(seconds: float) -> str:
	return str(timedelta(seconds=int(round(seconds))))


def print_summary(summary: dict[str, object]) -> None:
	print()
	for tau, payload in summary.items():
		averages = payload["averages"]
		print(f"tau={tau} ({payload['scene_count']} scenes)")
		print(
			"  Average training time: "
			f"{averages['training_time_seconds'] / 60.0:.2f} min "
			f"({format_duration(averages['training_time_seconds'])})"
		)
		print(f"  Average number of gaussians: {averages['num_gaussians']:.2f}")
		print(f"  Average GPU peak memory: {averages['gpu_peak_memory_mb']:.2f} MB")
		print(f"  Average PSNR: {averages['psnr']:.4f}")
		print(f"  Average SSIM: {averages['ssim']:.6f}")
		print(f"  Average LPIPS: {averages['lpips']:.6f}")
		print()


def main() -> None:
	args = parse_args()
	device = resolve_device(args.device)

	if not args.output_ablation_dir.is_dir():
		raise FileNotFoundError(f"Output ablation directory not found: {args.output_ablation_dir}")
	if not args.gpu_log_dir.is_dir():
		raise FileNotFoundError(f"GPU log directory not found: {args.gpu_log_dir}")
	if not args.full_res_data_root.is_dir():
		raise FileNotFoundError(f"Full-resolution data root not found: {args.full_res_data_root}")

	lpips_model = LPIPS(net_type="vgg").to(device).eval()
	summary: dict[str, object] = {}
	processed_tau_count = 0

	for tau in args.taus:
		scene_dirs = discover_scene_dirs(
			args.output_ablation_dir,
			tau,
			args.scenes,
			args.variant,
			args.scene_filter,
		)
		if not scene_dirs:
			print(f"Skipping tau={canonical_tau_value(tau)} because no matching scene directories were found.")
			continue

		tau_scene_metrics = []
		for scene_dir in scene_dirs:
			print(f"Processing {scene_dir.name} on {device}...")
			tau_scene_metrics.append(
				compute_scene_metrics(
					scene_dir=scene_dir,
					tau=tau,
					gpu_log_dir=args.gpu_log_dir,
					iteration=args.iteration,
					device=device,
					lpips_model=lpips_model,
						full_res_data_root=args.full_res_data_root,
				)
			)

		tau_key = canonical_tau_value(tau)
		summary[tau_key] = {
			"scene_count": len(tau_scene_metrics),
			"averages": average_scene_metrics(tau_scene_metrics),
			"per_scene": [asdict(item) for item in tau_scene_metrics],
		}
		processed_tau_count += 1

	if processed_tau_count == 0:
		raise RuntimeError(
			f"No matching scene directories were found for scenes={args.scenes}, variant={args.variant}, and taus={args.taus}."
		)

	print_summary(summary)
	if args.json:
		print(json.dumps(summary, indent=2))


if __name__ == "__main__":
	main()

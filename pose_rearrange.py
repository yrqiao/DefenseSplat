#!/usr/bin/env python3
"""Reorder a scene's images along a short camera-pose path.

Ported from `pose_rearrange.ipynb`.

Neighbouring frames in the output are neighbours in pose space, which is what
`Fine_grined_ll.py` assumes when it matches each image against its left-hand-side
neighbour. Two orderings are available:

* `tsp`     - solve a travelling-salesman problem over the pose distance matrix
              with Lin-Kernighan. The result is a Hamiltonian *cycle*, so the last
              and first images are adjacent too, matching the wrap-around pairing
              in `Fine_grined_ll.py`.
* `nearest` - sort every image by its pose distance to the starting image.

Pose distance is `w_rot * geodesic(R_i, R_j) + w_trans * mse(t_i, t_j)`, computed
on camera-to-world SE(3) poses.

Supported pose sources:

* COLMAP  `sparse/0/images.txt`
* Blender / NeRF-Synthetic `transforms_train.json`

The reordered images are written as `001.EXT`, `002.EXT`, ... and the mapping back
to the original file names is stored in `pose_order.json`, so the renaming can be
undone after downstream processing.

Requires only numpy and python-tsp, so it runs in the same environment as
`Fine_grined_ll.py`.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import shutil
from pathlib import Path

import numpy as np
from python_tsp.heuristics import solve_tsp_lin_kernighan

BaseImage = collections.namedtuple(
    "Image", ["id", "qvec", "tvec", "camera_id", "name", "xys", "point3D_ids"]
)


class Image(BaseImage):
    def qvec2rotmat(self):
        return qvec2rotmat(self.qvec)


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    """Convert a COLMAP quaternion (w, x, y, z) to a rotation matrix."""
    return np.array(
        [
            [
                1 - 2 * qvec[2] ** 2 - 2 * qvec[3] ** 2,
                2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
                2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2],
            ],
            [
                2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
                1 - 2 * qvec[1] ** 2 - 2 * qvec[3] ** 2,
                2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1],
            ],
            [
                2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
                2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
                1 - 2 * qvec[1] ** 2 - 2 * qvec[2] ** 2,
            ],
        ]
    )


def read_images_text(path: Path) -> dict[int, Image]:
    """Read a COLMAP `images.txt` file.

    See `src/colmap/scene/reconstruction.cc`, `Reconstruction::ReadImagesText`.
    """
    images: dict[int, Image] = {}
    with open(path, "r") as fid:
        while True:
            line = fid.readline()
            if not line:
                break
            line = line.strip()
            if len(line) > 0 and line[0] != "#":
                elems = line.split()
                image_id = int(elems[0])
                qvec = np.array(tuple(map(float, elems[1:5])))
                tvec = np.array(tuple(map(float, elems[5:8])))
                camera_id = int(elems[8])
                image_name = elems[9]
                elems = fid.readline().split()
                xys = np.column_stack(
                    [tuple(map(float, elems[0::3])), tuple(map(float, elems[1::3]))]
                )
                point3D_ids = np.array(tuple(map(int, elems[2::3])))
                images[image_id] = Image(
                    id=image_id,
                    qvec=qvec,
                    tvec=tvec,
                    camera_id=camera_id,
                    name=image_name,
                    xys=xys,
                    point3D_ids=point3D_ids,
                )
    return images


def c2w_from_colmap(qvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    """Build a camera-to-world matrix from a COLMAP world-to-camera pose."""
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = qvec2rotmat(qvec)
    w2c[:3, 3] = tvec
    return np.linalg.inv(w2c)


def poses_from_colmap(path: Path) -> tuple[list[str], np.ndarray]:
    """Return image names and camera-to-world matrices from `images.txt`."""
    images = read_images_text(path)
    image_ids = sorted(images.keys())
    names = [images[i].name for i in image_ids]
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


def pose_distance_matrix(c2w: np.ndarray, w_rot: float, w_trans: float) -> np.ndarray:
    """Pairwise `w_rot * geodesic(R_i, R_j) + w_trans * mse(t_i, t_j)` over SE(3) poses.

    The geodesic term is the rotation angle of `R_i @ R_j.T`, which is what the norm
    of the SO(3) logarithm evaluates to. Computing it directly keeps this script on
    numpy alone, so it runs in the same environment as `Fine_grined_ll.py`.
    """
    rot = c2w[:, :3, :3]
    trans = c2w[:, :3, 3]

    n = len(c2w)
    i, j = np.triu_indices(n, k=1)

    relative = rot[i] @ np.transpose(rot[j], (0, 2, 1))
    trace = np.trace(relative, axis1=1, axis2=2)
    rot_loss = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
    trans_loss = ((trans[i] - trans[j]) ** 2).mean(axis=-1)
    pair = w_rot * rot_loss + w_trans * trans_loss

    distance = np.zeros((n, n), dtype=np.float32)
    distance[i, j] = pair
    distance[j, i] = pair
    return distance


def order_by_tsp(distance: np.ndarray, start_index: int, seed: int) -> list[int]:
    """Solve the TSP with Lin-Kernighan and rotate the cycle to begin at `start_index`.

    `solve_tsp_lin_kernighan` draws its random starting tour with `random.sample`, so
    the standard library generator is what has to be seeded. `pose_rearrange.ipynb`
    seeded numpy instead, which left the solver non-reproducible.
    """
    random.seed(seed)
    np.random.seed(seed)
    permutation, _ = solve_tsp_lin_kernighan(distance)
    start_pos = permutation.index(start_index)
    return list(permutation[start_pos:]) + list(permutation[:start_pos])


def order_by_nearest(distance: np.ndarray, start_index: int) -> list[int]:
    """Sort every image by its pose distance to the starting image."""
    return sorted(range(len(distance)), key=lambda idx: distance[start_index, idx])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reorder images along a short camera-pose path, for Fine_grined_ll.py."
    )
    parser.add_argument(
        "pose_file",
        type=Path,
        help="COLMAP sparse/0/images.txt, or a Blender transforms_*.json.",
    )
    parser.add_argument("input_folder", type=Path, help="Folder holding the images to reorder.")
    parser.add_argument("output_folder", type=Path, help="Folder to write the reordered copies to.")
    parser.add_argument(
        "--strategy",
        default="tsp",
        choices=["tsp", "nearest"],
        help="tsp: Lin-Kernighan cycle (default). nearest: sort by distance to --start.",
    )
    parser.add_argument(
        "--start",
        default=None,
        help="Name of the image to place first. Defaults to the first pose in the file.",
    )
    parser.add_argument("--w-rot", type=float, default=1.0, help="Weight of the rotation term.")
    parser.add_argument("--w-trans", type=float, default=1.0, help="Weight of the translation term.")
    parser.add_argument(
        "--blender-extension",
        default=".png",
        help="Extension appended to file_path entries of a transforms_*.json.",
    )
    parser.add_argument(
        "--legacy-translation",
        action="store_true",
        help="Reproduce the wrong camera centre used by pose_rearrange.ipynb for "
        "transforms_*.json inputs. Only for reproducing earlier orderings.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Where to write the order manifest. Defaults to <output_folder>/pose_order.json.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the resulting order without copying files."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pose_file = args.pose_file.expanduser().resolve()
    input_dir = args.input_folder.expanduser().resolve()
    output_dir = args.output_folder.expanduser().resolve()

    if not pose_file.exists():
        raise FileNotFoundError(f"Pose file does not exist: {pose_file}")
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input folder does not exist: {input_dir}")

    if pose_file.suffix.lower() == ".json":
        names, c2w = poses_from_transforms(
            pose_file, args.blender_extension, args.legacy_translation
        )
    elif pose_file.suffix.lower() == ".txt":
        names, c2w = poses_from_colmap(pose_file)
        if args.legacy_translation:
            print("Note: --legacy-translation only affects transforms_*.json inputs; ignoring.")
    elif pose_file.suffix.lower() == ".bin":
        raise ValueError(
            "Binary COLMAP models are not supported. Convert with "
            "`colmap model_converter --output_type TXT`."
        )
    else:
        raise ValueError(f"Unrecognized pose file type: {pose_file.name}")

    if len(names) < 2:
        raise ValueError(f"Need at least two poses to build an order, found {len(names)}.")

    if args.start is None:
        start_index = 0
    elif args.start in names:
        start_index = names.index(args.start)
    else:
        raise ValueError(f"--start {args.start!r} is not among the {len(names)} poses.")

    print(f"Loaded {len(names)} poses from {pose_file}")
    distance = pose_distance_matrix(c2w, args.w_rot, args.w_trans)

    if args.strategy == "tsp":
        order = order_by_tsp(distance, start_index, args.seed)
    else:
        order = order_by_nearest(distance, start_index)

    path_length = sum(distance[order[k], order[(k + 1) % len(order)]] for k in range(len(order)))
    print(f"Strategy {args.strategy}, closed path length {path_length:.4f}")

    if args.dry_run:
        for position, index in enumerate(order, start=1):
            print(f"  {position:03d}  {names[index]}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    missing = []
    for position, index in enumerate(order, start=1):
        original = names[index]
        source = input_dir / original
        if not source.exists():
            missing.append(original)
            continue
        new_name = f"{position:03d}{source.suffix}"
        shutil.copy2(source, output_dir / new_name)
        entries.append({"position": position, "new_name": new_name, "original_name": original})

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} image(s) listed in the pose file are absent from {input_dir}, "
            f"e.g. {missing[:3]}. The order would be broken, so nothing further was written."
        )

    manifest_path = args.manifest or (output_dir / "pose_order.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "pose_file": str(pose_file),
                "input_folder": str(input_dir),
                "output_folder": str(output_dir),
                "strategy": args.strategy,
                "start": names[start_index],
                "w_rot": args.w_rot,
                "w_trans": args.w_trans,
                "seed": args.seed,
                "legacy_translation": bool(args.legacy_translation),
                "closed_path_length": float(path_length),
                "items": entries,
            },
            file,
            indent=2,
        )

    print(f"Wrote {len(entries)} reordered images to: {output_dir}")
    print(f"Order manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()

# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "romav2 @ git+https://github.com/Parskatt/RoMaV2.git@95c9968145c8906b7b59383258e9f73b02853d89",
#     "numpy",
#     "pillow",
#     "torch",
# ]
#
# [tool.uv]
# # an optional CUDA kernel compiled against one torch version; without it RoMa uses torch's own ops
# override-dependencies = ["fused-local-corr ; sys_platform == 'never'"]
# ///
"""3D points on the object from dense matches between the training images of a nerfstudio-format data
dir, written where the nerfstudio dataparser reads them.

    uv run scripts/datasets/dense_points.py DATA_DIR [DATA_DIR ...] [--train-split-fraction 0.9]

The images must be RGBA with the object mask in alpha (as mini-mesh's `process --mask` writes them).
RoMa v2 matches every training image with its NEIGHBOURS nearest by viewing direction. A pixel on the
object becomes a point if at least MIN_VIEWS neighbours agree on one depth along its ray; a match counts
only if it returns to its pixel when matched back and falls on the neighbour's mask. Points in the same
voxel are averaged. Lens distortion (the OpenCV model) is removed from the pixels first.

Writes <data>/dense-points-roma/<image stem>.txt (`x y z` per line, in the frame of `transform_matrix`)
and sets `sfm_sparse_points_view` per frame; train with `--pipeline.model.sparse-points-sdf-loss-mult 0.1`
and the same `--train-split-fraction`. Each file holds a random share of all points, since a training step
reads the file of one frame. A data dir whose images, cameras, bound and split have not changed keeps its
points. transforms.json is replaced, so a hard-linked copy of a data dir never edits its source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

ROMA_REPO = "https://github.com/Parskatt/RoMaV2"
OUT_DIR = "dense-points-roma"
NEIGHBOURS = 8
# Pixel thresholds were set on images of this area and scale with the image's side.
REFERENCE_AREA = 600_000
STRIDE = 2  # reference pixels between the pixels that may become points
MIN_OVERLAP = 0.5  # RoMa's probability that the pixel is visible in the neighbour
MAX_CYCLE = 1.0  # reference pixels between a pixel and where its match matches back to
MAX_RESIDUAL = 1.0  # reference pixels between a match and the point's projection, for a view to agree
MAX_RMS = 0.5  # of the agreeing views' residuals
MIN_VIEWS = 3
MIN_ANGLE_DEG = 15.0  # largest angle between the pixel's ray and an agreeing view's ray
VOXELS_PER_RADIUS = 375  # voxel size as a fraction of object_bound's radius
VOXELS_PER_DISTANCE = 2000  # without a bound: as a fraction of the median camera distance
# RoMa's "precise" areas at 3:4. Its square default needs a third more memory.
MATCH_AREAS = (800 * 600, 1280 * 960)
DISTORTION = ("k1", "k2", "k3", "k4", "p1", "p2")


@dataclass(frozen=True)
class View:
    path: Path
    mask: np.ndarray  # (H, W) bool
    c2w: np.ndarray  # (4, 4), x right, y down, z forward
    focal: np.ndarray  # (2,)
    centre: np.ndarray  # (2,)
    distortion: tuple[float, ...]  # DISTORTION

    @property
    def size(self) -> tuple[int, int]:
        return self.mask.shape[1], self.mask.shape[0]

    @property
    def pixel(self) -> float:
        """Image pixels per reference pixel."""
        return math.sqrt(self.mask.size / REFERENCE_AREA)

    def rays(self, uv: np.ndarray) -> np.ndarray:
        """Undistorted (x, y) at z = 1 of the pixels UV (n, 2)."""
        distorted = (uv - self.centre) / self.focal
        if not any(self.distortion):
            return distorted
        k1, k2, k3, k4, p1, p2 = self.distortion
        xy = distorted
        for _ in range(20):
            x, y = xy.T
            r = x * x + y * y
            radial = 1 + r * (k1 + r * (k2 + r * (k3 + r * k4)))
            tangential = np.stack([2 * p1 * x * y + p2 * (r + 2 * x * x), 2 * p2 * x * y + p1 * (r + 2 * y * y)], 1)
            xy = (distorted - tangential) / radial[:, None]
        return xy


def training_frames(meta: dict, data: Path, fraction: float) -> list[dict]:
    """The frames the nerfstudio dataparser trains on, in its order."""
    frames = [f for f in sorted(meta["frames"], key=lambda f: f["file_path"]) if (data / f["file_path"]).exists()]
    if not frames:
        raise SystemExit(f"{data}: transforms.json names no existing image")
    return [frames[i] for i in np.linspace(0, len(frames) - 1, math.ceil(len(frames) * fraction), dtype=int)]


def load_view(meta: dict, frame: dict, data: Path) -> View:
    camera = {**frame, **meta}  # the dataparser prefers the shared value too
    with Image.open(data / frame["file_path"]) as image:
        if "A" not in image.getbands():
            raise SystemExit(f"{data / frame['file_path']} has no alpha channel to take the object mask from")
        mask = np.asarray(image.getchannel("A")) > 127
    return View(
        path=data / frame["file_path"],
        mask=mask,
        c2w=np.array(frame["transform_matrix"], dtype=float) @ np.diag([1, -1, -1, 1]),
        focal=np.array([camera["fl_x"], camera["fl_y"]], dtype=float),
        centre=np.array([camera["cx"], camera["cy"]], dtype=float),
        distortion=tuple(float(camera.get(key, 0)) for key in DISTORTION),
    )


def fingerprint(meta: dict, frames: list[dict], data: Path) -> str:
    """Hash of everything the points depend on."""
    cameras = ("fl_x", "fl_y", "cx", "cy", *DISTORTION, "camera_model")
    inputs = {
        "shared": {key: meta[key] for key in (*cameras, "object_bound") if key in meta},
        "frames": [{key: f[key] for key in (*cameras, "file_path", "transform_matrix") if key in f} for f in frames],
        "all": sorted(f["file_path"] for f in meta["frames"]),
    }
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(json.dumps(inputs, sort_keys=True).encode())
    for frame in frames:
        digest.update((data / frame["file_path"]).read_bytes())
    return digest.hexdigest()


def neighbours(views: list[View]) -> np.ndarray:
    """Indices of each view's NEIGHBOURS nearest views by the angle between the optical axes."""
    axis = np.array([v.c2w[:3, 2] for v in views])
    cos = axis @ axis.T
    np.fill_diagonal(cos, -np.inf)
    return np.argsort(-cos, axis=1)[:, : min(NEIGHBOURS, len(views) - 1)]


def grid_pixels(view: View) -> np.ndarray:
    """Centres of every STRIDE-th pixel (in reference pixels) on the mask, (n, 2)."""
    stride = max(1, round(STRIDE * view.pixel))
    v, u = np.nonzero(view.mask[::stride, ::stride])
    return np.stack([u, v], 1) * stride + 0.5


def load_roma() -> torch.nn.Module:
    try:
        from romav2 import RoMaV2
    except ModuleNotFoundError as error:
        raise SystemExit(
            f"RoMa v2 is missing ({error}). Run this script with `uv run --script`, which installs it, or put "
            f"src/ of {ROMA_REPO} on PYTHONPATH."
        ) from error
    torch.set_float32_matmul_precision("highest")  # RoMa refuses to run with less
    return RoMaV2()


def sample(field: torch.Tensor, uv: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """FIELD (H, W, C) at pixels UV of an image of SIZE (w, h)."""
    grid = uv / uv.new_tensor(size) * 2 - 1
    field = field.float().permute(2, 0, 1)[None]
    return F.grid_sample(field, grid[None, None], align_corners=False, padding_mode="border")[0, :, 0].T


def match(model: torch.nn.Module, views: list[View], near: np.ndarray, pixels: list[np.ndarray]) -> list[np.ndarray]:
    """For each view, where its pixels fall in its neighbours: (n, neighbours, 4) with the pixel (u, v)
    there, the overlap and the cycle error in reference pixels."""
    found: list[dict[int, np.ndarray]] = [{} for _ in views]
    for i, js in enumerate(near):
        for j in js:
            if j in found[i]:
                continue
            w, h = views[i].size
            (model.H_lr, model.W_lr), (model.H_hr, model.W_hr) = (
                [max(16, 16 * round(math.sqrt(area * side) / 16)) for side in (h / w, w / h)] for area in MATCH_AREAS
            )
            pair = model.match(views[i].path, views[j].path)
            for a, b, ab, ba in ((i, j, "AB", "BA"), (j, i, "BA", "AB")):
                size_a, size_b = views[a].size, views[b].size
                here = torch.tensor(pixels[a], dtype=torch.float32, device=pair[f"warp_{ab}"].device)
                there = (sample(pair[f"warp_{ab}"][0], here, size_a) + 1) / 2 * here.new_tensor(size_b)
                back = (sample(pair[f"warp_{ba}"][0], there, size_b) + 1) / 2 * here.new_tensor(size_a)
                cycle = (back - here).norm(dim=1, keepdim=True) / views[a].pixel
                overlap = sample(pair[f"overlap_{ab}"][0], here, size_a)
                found[a][int(b)] = torch.cat([there, overlap, cycle], 1).cpu().numpy()
    return [np.stack([found[i][int(j)] for j in js], 1) for i, js in enumerate(near)]


def triangulate(view: View, others: list[View], pixels: np.ndarray, matches: np.ndarray) -> np.ndarray:
    """The points (m, 3) of those of VIEW's PIXELS on whose depth enough of OTHERS agree, given their
    MATCHES (n, len(others), 4) from match()."""
    n, k = matches.shape[:2]
    rays = np.concatenate([view.rays(pixels), np.ones((n, 1))], 1) @ view.c2w[:3, :3].T
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    eye = view.c2w[:3, 3]

    # A point eye + t * ray has camera coordinates o + t * r in another view. It projects onto the match m
    # where (x, y) - m * z = 0, one linear equation a * t + b = 0 per image axis.
    a, b, usable = np.zeros((n, k, 2)), np.zeros((n, k, 2)), np.zeros((n, k), bool)
    ray_z, eye_z = np.zeros((n, k)), np.zeros(k)
    for s, other in enumerate(others):
        uv, overlap, cycle = matches[:, s, :2].astype(float), matches[:, s, 2], matches[:, s, 3]
        w2c = np.linalg.inv(other.c2w)
        r, o = rays @ w2c[:3, :3].T, w2c[:3, :3] @ eye + w2c[:3, 3]
        m, scale = other.rays(uv), other.focal / other.pixel
        a[:, s] = scale * (r[:, :2] - m * r[:, 2:])
        b[:, s] = scale * (o[:2] - m * o[2])
        ray_z[:, s], eye_z[s] = r[:, 2], o[2]
        u, v = np.floor(uv).astype(int).T
        on_mask = (u >= 0) & (v >= 0) & (u < other.size[0]) & (v < other.size[1])
        on_mask[on_mask] = other.mask[v[on_mask], u[on_mask]]
        usable[:, s] = on_mask & (overlap > MIN_OVERLAP) & (cycle < MAX_CYCLE)

    def residual(t: np.ndarray) -> np.ndarray:
        depth = eye_z + t[:, None] * ray_z
        distance = np.linalg.norm(a * t[:, None, None] + b, axis=2)
        return np.where(depth > 0, distance / np.where(depth > 0, depth, 1), np.inf)

    def fit(views: np.ndarray) -> np.ndarray:
        weight = views[..., None]
        return -(a * b * weight).sum((1, 2)) / np.maximum((a * a * weight).sum((1, 2)), 1e-12)

    # Each view proposes a depth; the one most views agree with is refitted to them.
    agree = np.zeros((n, k), bool)
    for s in range(k):
        proposal = fit(np.arange(k)[None] == s)
        votes = usable & usable[:, s : s + 1] & (residual(proposal) < MAX_RESIDUAL)
        better = votes.sum(1) > agree.sum(1)
        agree[better] = votes[better]
    for _ in range(3):
        agree = usable & (residual(fit(agree)) < MAX_RESIDUAL)
    t = fit(agree)
    count = agree.sum(1)
    squares = np.where(agree, residual(t), 0) ** 2
    rms = np.sqrt(squares.sum(1) / np.maximum(count, 1))

    points = eye + t[:, None] * rays
    towards = np.array([o.c2w[:3, 3] for o in others]) - points[:, None]
    cos = -(towards * rays[:, None]).sum(2) / np.linalg.norm(towards, axis=2)
    angle = np.degrees(np.arccos(np.clip(np.where(agree, cos, 1), -1, 1))).max(1)
    return points[(count >= MIN_VIEWS) & (rms < MAX_RMS) & (angle >= MIN_ANGLE_DEG)]


def fuse(points: np.ndarray, voxel: float) -> np.ndarray:
    """The mean of the points in each voxel."""
    _, index, size = np.unique(
        np.floor(points / voxel).astype(np.int64), axis=0, return_inverse=True, return_counts=True
    )
    return np.stack([np.bincount(index.ravel(), axis) for axis in points.T], 1) / size[:, None]


def compute(meta: dict, views: list[View]) -> np.ndarray:
    model = load_roma()
    near = neighbours(views)
    pixels = [grid_pixels(view) for view in views]
    start = time.time()
    matches = match(model, views, near, pixels)
    print(f"matched {len(views)} images in {time.time() - start:.0f} s", flush=True)
    points = np.concatenate(
        [triangulate(v, [views[j] for j in js], p, m) for v, js, p, m in zip(views, near, pixels, matches)]
    )
    print(f"{len(points)} of {sum(map(len, pixels))} object pixels became points")
    if not len(points):
        return points
    if "object_bound" in meta:
        voxel = meta["object_bound"]["radius"] / VOXELS_PER_RADIUS
    else:
        eyes = np.array([view.c2w[:3, 3] for view in views])
        voxel = np.median(np.linalg.norm(eyes - np.median(points, axis=0), axis=1)) / VOXELS_PER_DISTANCE
    return fuse(points, voxel)


def run(data: Path, fraction: float) -> None:
    meta = json.loads((data / "transforms.json").read_text())
    if meta.get("camera_model") in ("OPENCV_FISHEYE", "EQUIRECTANGULAR"):
        raise SystemExit(f"{data}: {meta['camera_model']} cameras are not supported, undistort the images first")
    frames = training_frames(meta, data, fraction)
    if len(frames) <= MIN_VIEWS:
        raise SystemExit(f"{data}: {len(frames)} training images, but a point needs {MIN_VIEWS + 1}")
    out, stamp = data / OUT_DIR, fingerprint(meta, frames, data)
    names = [f"{OUT_DIR}/{Path(frame['file_path']).stem}.txt" for frame in meta["frames"]]
    done = out / "inputs.sha256"
    if done.exists() and done.read_text() == stamp:
        print(f"{data}: keeping the points in {OUT_DIR}")
    else:
        points = compute(meta, [load_view(meta, frame, data) for frame in frames])
        if len(points) < len(names):
            raise SystemExit(f"{data}: only {len(points)} points; the images overlap too little or the poses are off")
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir()
        points = np.random.default_rng(0).permutation(points)
        for name, share in zip(names, np.array_split(points, len(names))):
            np.savetxt(data / name, share, fmt="%.8g")
        done.write_text(stamp)
        print(f"{data}: {len(points)} points in {OUT_DIR}")
    for frame, name in zip(meta["frames"], names):
        frame["sfm_sparse_points_view"] = name
    tmp = data / "transforms.json.tmp"
    tmp.write_text(json.dumps(meta, indent=2))
    os.replace(tmp, data / "transforms.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path, nargs="+", help="data dirs with transforms.json and RGBA images")
    parser.add_argument(
        "--train-split-fraction", type=float, default=0.9, help="the value training uses (default: 0.9, as there)"
    )
    args = parser.parse_args()
    for data in args.data:
        run(data, args.train_split_fraction)


if __name__ == "__main__":
    main()

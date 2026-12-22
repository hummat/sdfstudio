import json
import math
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from scripts.datasets import dense_points
from sdfstudio.cameras.camera_utils import get_distortion_params, radial_and_tangential_undistort

CENTRE = np.array([4.0, -2.0, 1.0])
RADIUS = 20.0
SIZE = (120, 160)
FOCAL = 200.0
DISTORTION = {"k1": 0.08, "k2": -0.02, "p1": 0.002, "p2": -0.001}


def _distort(xy):
    x, y = xy[..., 0], xy[..., 1]
    k1, k2, p1, p2 = DISTORTION.values()
    r = x * x + y * y
    radial = 1 + r * (k1 + r * k2)
    return np.stack(
        [x * radial + 2 * p1 * x * y + p2 * (r + 2 * x * x), y * radial + 2 * p2 * x * y + p1 * (r + 2 * y * y)], -1
    )


class _SphereMatcher:
    """Stands in for RoMa: the exact matches of a sphere seen by distorted cameras."""

    def __init__(self, cameras):
        self.cameras = cameras
        self.seen = set()

    def _warp(self, a, b):
        """(H, W, 2) in [-1, 1] and the overlap, by casting A's pixels onto the sphere and projecting to B."""
        w, h = SIZE
        uv = np.stack(np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5), -1).reshape(-1, 2)
        view = self.cameras[a]
        xy = radial_and_tangential_undistort(
            torch.from_numpy((uv - view.centre) / view.focal), get_distortion_params(**DISTORTION).double()
        ).numpy()
        ray = np.concatenate([xy, np.ones((len(xy), 1))], 1) @ view.c2w[:3, :3].T
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        to_centre = CENTRE - view.c2w[:3, 3]
        along = ray @ to_centre
        inside = RADIUS**2 - (to_centre @ to_centre - along**2)
        points = view.c2w[:3, 3] + (along - np.sqrt(np.maximum(inside, 0)))[:, None] * ray
        eye = self.cameras[b].c2w[:3, 3]
        visible = (inside > 0) & (((points - CENTRE) * (eye - points)).sum(1) > 0)
        local = (points - eye) @ self.cameras[b].c2w[:3, :3]
        there = _distort(local[:, :2] / local[:, 2:]) * view.focal + view.centre
        warp = torch.from_numpy(there / SIZE * 2 - 1).float().reshape(1, h, w, 2)
        return warp, torch.from_numpy(visible).float().reshape(1, h, w, 1)

    def match(self, path_a, path_b):
        self.seen |= {path_a.name, path_b.name}
        out = {}
        for key, a, b in (("AB", path_a, path_b), ("BA", path_b, path_a)):
            out[f"warp_{key}"], out[f"overlap_{key}"] = self._warp(a.name, b.name)
        return out


@pytest.fixture
def scene(tmp_path, monkeypatch):
    """Ten RGBA images on an arc around a sphere, and the matcher that stands in for RoMa."""
    (tmp_path / "images").mkdir()
    w, h = SIZE
    frames = []
    v, u = np.mgrid[:h, :w] + 0.5
    disc = np.hypot(u - w / 2, v - h / 2) < 38
    for index in range(10):
        angle = math.radians(12 * index)
        back = np.array([math.cos(angle), math.sin(angle), 0.0])
        right = np.array([-math.sin(angle), math.cos(angle), 0.0])
        c2w = np.eye(4)
        c2w[:3, :4] = np.stack([right, np.cross(back, right), back, CENTRE + 100 * back], 1)
        name = f"images/{index:02d}.png"
        rgba = np.zeros((h, w, 4), np.uint8)
        rgba[..., 3] = disc * 255
        Image.fromarray(rgba).save(tmp_path / name)
        frames.append({"file_path": name, "transform_matrix": c2w.tolist()})
    meta = {"fl_x": FOCAL, "fl_y": FOCAL, "cx": w / 2, "cy": h / 2, "w": w, "h": h, **DISTORTION}
    meta["object_bound"] = {"center": CENTRE.tolist(), "half_extents": [RADIUS] * 3, "radius": RADIUS}
    # registration order, not file order
    (tmp_path / "transforms.json").write_text(json.dumps({**meta, "frames": frames[::-1]}))
    views = {f["file_path"].split("/")[1]: dense_points.load_view(meta, f, tmp_path) for f in frames}
    matcher = _SphereMatcher(views)
    monkeypatch.setattr(dense_points, "load_roma", lambda: matcher)
    return tmp_path, matcher


def _points(data):
    meta = json.loads((data / "transforms.json").read_text())
    return np.concatenate([np.loadtxt(data / f["sfm_sparse_points_view"], ndmin=2) for f in meta["frames"]])


def test_points_lie_on_the_object_seen_through_lens_distortion(scene):
    data, _ = scene
    dense_points.run(data, 1.0)
    distance = np.linalg.norm(_points(data) - CENTRE, axis=1)
    assert len(distance) > 1000
    assert np.abs(distance - RADIUS).max() < 0.01 * RADIUS
    assert np.median(np.abs(distance - RADIUS)) < 0.001 * RADIUS


def test_only_training_images_are_matched(scene):
    data, matcher = scene
    dense_points.run(data, 0.7)
    trained = {f"{i:02d}.png" for i in np.linspace(0, 9, 7, dtype=int)}
    assert matcher.seen == trained


def test_matches_off_the_mask_give_no_points(scene):
    data, _ = scene
    for path in sorted((data / "images").iterdir())[1:]:  # the object leaves the lower half of all other masks
        rgba = np.array(Image.open(path))
        rgba[SIZE[1] // 2 :, :, 3] = 0
        Image.fromarray(rgba).save(path)
    dense_points.run(data, 1.0)
    # the arc is horizontal and its cameras' up is world +z
    assert _points(data)[:, 2].min() > CENTRE[2] - 0.1 * RADIUS


def test_points_are_kept_until_an_input_changes(scene, monkeypatch):
    data, matcher = scene
    dense_points.run(data, 1.0)
    first = _points(data)

    monkeypatch.setattr(dense_points, "load_roma", lambda: pytest.fail("matched again"))
    meta = json.loads((data / "transforms.json").read_text())
    for frame in meta["frames"]:
        del frame["sfm_sparse_points_view"]
    (data / "transforms.json").write_text(json.dumps({**meta, "note": "reprocessed"}))
    dense_points.run(data, 1.0)
    assert np.array_equal(_points(data), first)

    monkeypatch.setattr(dense_points, "load_roma", lambda: matcher)
    matcher.seen.clear()
    meta["frames"][0]["transform_matrix"][0][3] += 0.01
    (data / "transforms.json").write_text(json.dumps(meta))
    dense_points.run(data, 1.0)
    assert matcher.seen


def test_missing_roma_names_the_fix(monkeypatch):
    monkeypatch.setitem(sys.modules, "romav2", None)
    with pytest.raises(SystemExit, match="uv run --script"):
        dense_points.load_roma()

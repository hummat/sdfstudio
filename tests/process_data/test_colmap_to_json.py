"""COLMAP model to transforms.json."""

import json
from pathlib import Path

import numpy as np

from sdfstudio.data.utils.colmap_utils import (
    Camera,
    Image,
    Point3D,
    write_cameras_binary,
    write_images_binary,
    write_points3D_binary,
)
from sdfstudio.process_data.colmap_utils import colmap_to_json
from sdfstudio.process_data.process_data_utils import auto_crop_factors


def write_model(path: Path, cameras: dict[int, Camera], images: list[tuple[int, str]]) -> None:
    """COLMAP model at PATH whose image i + 1 is (camera id, name) images[i]."""
    write_cameras_binary(cameras, path / "cameras.bin")
    images_by_id = {
        i: Image(
            id=i,
            qvec=np.array([1.0, 0.0, 0.0, 0.0]),
            tvec=np.array([0.0, 0.0, float(i)]),
            camera_id=camera_id,
            name=name,
            xys=np.zeros((0, 2)),
            point3D_ids=np.zeros(0, np.int64),
        )
        for i, (camera_id, name) in enumerate(images, start=1)
    }
    write_images_binary(images_by_id, path / "images.bin")
    point = Point3D(
        id=1, xyz=np.zeros(3), rgb=np.zeros(3, np.uint8), error=0.0, image_ids=np.zeros(0), point2D_idxs=np.zeros(0)
    )
    write_points3D_binary({1: point}, path / "points3D.bin")


def test_cameras_per_frame_stay_per_frame(tmp_path):
    # Per-frame crops give each image its own principal point. The last frame's intrinsics used to
    # land at the top level too, where the dataparser applies them to every frame.
    cameras = {
        i: Camera(id=i, model="PINHOLE", width=600, height=800, params=np.array([1000.0, 1000.0, cx, 400.0]))
        for i, cx in ((1, 250.0), (2, 350.0))
    }
    write_model(tmp_path, cameras, [(1, "frame_00001.png"), (2, "frame_00002.png")])

    colmap_to_json(tmp_path, tmp_path)

    meta = json.loads((tmp_path / "transforms.json").read_text())
    assert not {"cx", "cy", "fl_x", "fl_y", "w", "h"} & meta.keys(), "no intrinsics shared by all frames"
    assert [f["cx"] for f in meta["frames"]] == [250.0, 350.0], "each frame keeps its own camera"


def test_auto_crop_windows_follow_each_frame_mask(tmp_path):
    # Masks at opposite edges of a 600x800 frame, and COLMAP lists the images in the other order, so a
    # crop matched by position instead of name lands on the wrong frame.
    names = ["frame_00001.png", "frame_00002.png"]
    boxes = [(520, 100, 590, 300), (10, 200, 110, 260)]  # (left, top, right, bottom)
    crops = auto_crop_factors(list(boxes), [(600, 800)] * 2)
    camera = Camera(id=1, model="PINHOLE", width=600, height=800, params=np.array([1000.0, 1000.0, 300.0, 400.0]))
    write_model(tmp_path, {1: camera}, [(1, names[1]), (1, names[0])])

    colmap_to_json(tmp_path, tmp_path, crop_factor=dict(zip(names, crops)))

    frames = {Path(f["file_path"]).name: f for f in json.loads((tmp_path / "transforms.json").read_text())["frames"]}
    for name, (left, top, right, bottom) in zip(names, boxes):
        frame = frames[name]
        x, y = 300.0 - frame["cx"], 400.0 - frame["cy"]  # the window's corner in the full frame
        assert (frame["w"], frame["h"]) == (120, 240), "one window size: the largest box plus 10% a side"
        assert 0 <= x and x + frame["w"] <= 600 and 0 <= y and y + frame["h"] <= 800, f"{name} window in frame"
        assert x <= left and right <= x + frame["w"] and y <= top and bottom <= y + frame["h"], f"{name} mask kept"

"""COLMAP model to transforms.json."""

import json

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


def test_cameras_per_frame_stay_per_frame(tmp_path):
    # Per-frame crops give each image its own principal point. The last frame's intrinsics used to
    # land at the top level too, where the dataparser applies them to every frame.
    cameras = {
        i: Camera(id=i, model="PINHOLE", width=600, height=800, params=np.array([1000.0, 1000.0, cx, 400.0]))
        for i, cx in ((1, 250.0), (2, 350.0))
    }
    images = {
        i: Image(
            id=i,
            qvec=np.array([1.0, 0.0, 0.0, 0.0]),
            tvec=np.array([0.0, 0.0, float(i)]),
            camera_id=i,
            name=f"frame_{i:05d}.png",
            xys=np.zeros((0, 2)),
            point3D_ids=np.zeros(0, np.int64),
        )
        for i in cameras
    }
    point = Point3D(
        id=1, xyz=np.zeros(3), rgb=np.zeros(3, np.uint8), error=0.0, image_ids=np.zeros(0), point2D_idxs=np.zeros(0)
    )
    write_cameras_binary(cameras, tmp_path / "cameras.bin")
    write_images_binary(images, tmp_path / "images.bin")
    write_points3D_binary({1: point}, tmp_path / "points3D.bin")

    colmap_to_json(tmp_path, tmp_path)

    meta = json.loads((tmp_path / "transforms.json").read_text())
    assert not {"cx", "cy", "fl_x", "fl_y", "w", "h"} & meta.keys(), "no intrinsics shared by all frames"
    assert [f["cx"] for f in meta["frames"]] == [250.0, 350.0], "each frame keeps its own camera"

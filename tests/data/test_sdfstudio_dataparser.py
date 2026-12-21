from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch
from PIL import Image

from sdfstudio.data.dataparsers.sdfstudio_dataparser import SDFStudioDataParserConfig

TARGET = torch.tensor([3.0, -2.0, 1.0])


def _write_orbit(data_dir) -> torch.Tensor:
    """Eight cameras on a third of an orbit around TARGET, all looking at it (OpenCV axes), with TARGET as the only
    SfM point. Returns the camera positions."""
    Image.new("RGB", (2, 2)).save(data_dir / "rgb.png")
    np.savetxt(data_dir / "points.txt", TARGET[None].repeat(2, 1).numpy())
    frames = []
    positions = []
    for angle in torch.linspace(0.0, 2.0 * math.pi / 3.0, 8):
        position = TARGET + torch.stack([2.0 * angle.cos(), 2.0 * angle.sin(), torch.tensor(1.0)])
        forward = torch.nn.functional.normalize(TARGET - position, dim=0)
        right = torch.nn.functional.normalize(torch.linalg.cross(forward, torch.tensor([0.0, 0.0, 1.0])), dim=0)
        pose = torch.eye(4)
        pose[:3, :4] = torch.stack([right, torch.linalg.cross(forward, right), forward, position], dim=1)
        positions.append(position)
        frames.append(
            {
                "rgb_path": "rgb.png",
                "camtoworld": pose.tolist(),
                "intrinsics": torch.eye(4).tolist(),
                "sfm_sparse_points_view": "points.txt",
            }
        )
    scene_box = {"aabb": [[-1] * 3, [1] * 3], "near": 0.5, "far": 4.5, "radius": 1.0, "collider_type": "near_far"}
    meta = {"height": 2, "width": 2, "has_sparse_sfm_points": True, "scene_box": scene_box, "frames": frames}
    (data_dir / "meta_data.json").write_text(json.dumps(meta), encoding="utf-8")
    return torch.stack(positions)


@pytest.mark.parametrize("auto_orient", [False, True])
def test_focus_puts_the_point_the_cameras_look_at_at_the_origin(tmp_path, auto_orient):
    positions = _write_orbit(tmp_path)

    def parse(**options):
        config = SDFStudioDataParserConfig(data=tmp_path, include_sfm_points=True, **options)
        return config.setup().get_dataparser_outputs(split="train")

    unchanged = parse().cameras.camera_to_worlds[:, :3, 3]
    assert torch.allclose(unchanged, positions), "the default moved the cameras"

    focused = parse(center_method="focus", auto_orient=auto_orient, scale_factor=0.5)
    camera_to_worlds = focused.cameras.camera_to_worlds
    origins, view_directions = camera_to_worlds[:, :3, 3], -camera_to_worlds[:, :3, 2]
    distances = origins.norm(dim=-1, keepdim=True)
    assert torch.allclose(distances, torch.full_like(distances, 0.5 * math.sqrt(5.0)), atol=1e-4)
    assert torch.allclose(-origins / distances, view_directions, atol=1e-4), "a camera looks past the origin"
    sfm_points = focused.additional_inputs["sfm_points"]["kwargs"]["sfm_points"]
    assert torch.allclose(torch.stack(sfm_points), torch.zeros(8, 2, 3), atol=1e-4), "the SfM points stayed behind"

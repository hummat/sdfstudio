from __future__ import annotations

import json

import torch
from PIL import Image

from sdfstudio.data.dataparsers.nerfstudio_dataparser import NerfstudioDataParserConfig


def test_per_frame_cameras_keep_their_own_distortion(tmp_path):
    """One camera per frame (per-frame crops): each frame trains with its own k1, k2, p1, p2."""
    distortions = [(-0.08, 0.02, 0.002, -0.001), (0.05, -0.01, -0.003, 0.004)]
    frames = []
    for index, (k1, k2, p1, p2) in enumerate(distortions):
        name = f"{index:04d}.png"
        Image.new("RGB", (2, 2)).save(tmp_path / name)
        transform = torch.eye(4)
        transform[2, 3] = 2.0 + index
        frames.append(
            {
                "file_path": name,
                "transform_matrix": transform.tolist(),
                **{"fl_x": 1.0 + index, "fl_y": 1.0, "cx": 1.0, "cy": 1.0, "h": 2, "w": 2},
                **{"k1": k1, "k2": k2, "p1": p1, "p2": p2},
            }
        )
    (tmp_path / "transforms.json").write_text(json.dumps({"frames": frames}), encoding="utf-8")
    config = NerfstudioDataParserConfig(
        data=tmp_path, orientation_method="none", center_method="none", auto_scale_poses="", use_all_train_images=True
    )

    cameras = config.setup().get_dataparser_outputs(split="train").cameras

    # [k1, k2, k3, k4, p1, p2] per frame
    expected = torch.tensor([[k1, k2, 0.0, 0.0, p1, p2] for k1, k2, p1, p2 in distortions])
    assert torch.allclose(cameras.distortion_params, expected)

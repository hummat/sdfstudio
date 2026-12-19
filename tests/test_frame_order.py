from __future__ import annotations

import json

import torch
from PIL import Image

from sdfstudio.data.dataparsers.nerfstudio_dataparser import NerfstudioDataParserConfig


def _split(data_dir, order: list[int]) -> dict[str, list[str]]:
    """The image names of each split when transforms.json lists the frames in ORDER."""
    frames = []
    for index in order:
        name = f"{index:04d}.png"
        Image.new("RGB", (2, 2)).save(data_dir / name)
        transform = torch.eye(4)
        transform[2, 3] = 2.0 + index
        frames.append({"file_path": name, "transform_matrix": transform.tolist()})
    transforms = {"fl_x": 1.0, "fl_y": 1.0, "cx": 1.0, "cy": 1.0, "h": 2, "w": 2, "frames": frames}
    (data_dir / "transforms.json").write_text(json.dumps(transforms), encoding="utf-8")
    config = NerfstudioDataParserConfig(
        data=data_dir, orientation_method="none", center_method="none", auto_scale_poses="", train_split_fraction=0.75
    )
    parser = config.setup()
    return {
        split: [p.name for p in parser.get_dataparser_outputs(split=split).image_filenames]
        for split in ("train", "val")
    }


def test_split_does_not_depend_on_the_listed_frame_order(tmp_path):
    ordered = _split(tmp_path, list(range(8)))
    shuffled = _split(tmp_path, [5, 2, 7, 0, 3, 6, 1, 4])
    assert shuffled == ordered, "a reordered transforms.json must train on the same frames"
    assert sorted(ordered["train"] + ordered["val"]) == [f"{i:04d}.png" for i in range(8)]

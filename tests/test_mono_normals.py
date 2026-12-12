from __future__ import annotations

import json
import math

import numpy as np
import torch
from PIL import Image

from sdfstudio.data.dataparsers.nerfstudio_dataparser import NerfstudioDataParserConfig
from sdfstudio.data.datasets.base_dataset import InputDataset
from sdfstudio.model_components.losses import monosdf_normal_loss


def test_mono_normals_reach_the_batch_in_world_frame(tmp_path):
    # Camera 1 is camera 0 turned 90 degrees about the world z axis; both see a normal along camera x.
    turn = torch.eye(4)
    turn[:2, :2] = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
    frames = []
    for index, c2w in enumerate((torch.eye(4), turn)):
        Image.new("RGB", (2, 2)).save(tmp_path / f"{index}.png")
        normal = np.zeros((2, 2, 3), np.float16)
        normal[..., 0] = 1.0
        np.savez(tmp_path / f"{index}.npz", normal=normal, confidence=np.full((2, 2), 0.5, np.float16))
        frames.append({"file_path": f"{index}.png", "normal_path": f"{index}.npz", "transform_matrix": c2w.tolist()})
    transforms = {"fl_x": 1.0, "fl_y": 1.0, "cx": 1.0, "cy": 1.0, "h": 2, "w": 2, "frames": frames}
    (tmp_path / "transforms.json").write_text(json.dumps(transforms), encoding="utf-8")
    config = NerfstudioDataParserConfig(
        data=tmp_path, orientation_method="none", center_method="none", auto_scale_poses="", train_split_fraction=1.0
    )

    outputs = config.setup().get_dataparser_outputs(split="train")
    dataset = InputDataset(outputs)

    assert torch.allclose(dataset[0]["normal"][0, 0].float(), torch.tensor([1.0, 0.0, 0.0]))
    assert torch.allclose(dataset[1]["normal"][0, 0].float(), torch.tensor([0.0, 1.0, 0.0])), (
        "camera x of the turned camera is world y"
    )
    assert dataset[1]["normal_confidence"].shape == (2, 2, 1)
    half = InputDataset(outputs, scale_factor=0.5)[1]  # eval datasets render at half resolution
    assert half["normal"].shape == (1, 1, 3) and half["normal_confidence"].shape == (1, 1, 1), (
        "per-pixel inputs follow the rescaled image"
    )
    assert torch.allclose(half["normal"][0, 0].float(), torch.tensor([0.0, 1.0, 0.0]))


def test_alpha_becomes_the_foreground_mask_only_when_transforms_ask(tmp_path):
    rgba = np.zeros((2, 2, 4), np.uint8)
    rgba[0, 0] = (0, 0, 0, 255)  # a black foreground pixel, which the RGB alone cannot tell from background
    Image.fromarray(rgba, "RGBA").save(tmp_path / "0.png")
    transforms = {
        "fl_x": 1.0,
        "fl_y": 1.0,
        "cx": 1.0,
        "cy": 1.0,
        "h": 2,
        "w": 2,
        "frames": [{"file_path": "0.png", "transform_matrix": torch.eye(4).tolist()}],
    }
    config = NerfstudioDataParserConfig(
        data=tmp_path, orientation_method="none", center_method="none", auto_scale_poses="", train_split_fraction=1.0
    )

    for flag in (False, True):
        (tmp_path / "transforms.json").write_text(json.dumps({**transforms, "fg_mask_from_alpha": flag}))
        data = InputDataset(config.setup().get_dataparser_outputs(split="train"))[0]
        assert ("fg_mask" in data) == flag
    assert data["fg_mask"][..., 0].tolist() == [[1.0, 0.0], [0.0, 0.0]]
    assert data["image"].shape == (2, 2, 3) and float(data["image"].max()) == 0.0


def test_zero_confidence_rays_do_not_move_the_normal_loss():
    pred = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    gt = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])  # the second ray disagrees by 90 degrees
    weight = torch.tensor([[1.0], [0.0]])

    assert monosdf_normal_loss(pred, gt, weight).item() == 0.0
    assert math.isclose(monosdf_normal_loss(pred, gt).item(), (2.0 + 1.0) / 2)

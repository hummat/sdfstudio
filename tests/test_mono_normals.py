from __future__ import annotations

import json
import math

import numpy as np
import torch
from PIL import Image

from sdfstudio.data.dataparsers.nerfstudio_dataparser import NerfstudioDataParserConfig
from sdfstudio.data.datasets.base_dataset import InputDataset
from sdfstudio.model_components.losses import (
    RelativeL1Loss,
    dark_pixel_weight,
    gain_aligned_l1_loss,
    linear_decay,
    monosdf_normal_loss,
)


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


def test_iid_npz_reaches_the_batch(tmp_path):
    Image.new("RGB", (2, 2)).save(tmp_path / "0.png")
    albedo = np.zeros((2, 2, 3), np.float16)
    albedo[0, 1] = (0.25, 0.5, 0.75)
    valid = np.array([[0.0, 1.0], [1.0, 0.0]], np.float16)
    iid = {"roughness": np.full((2, 2), 0.5, np.float16), "metallic": np.full((2, 2), 0.125, np.float16)}
    np.savez(tmp_path / "0.npz", albedo=albedo, valid=valid, **iid)
    frame = {"file_path": "0.png", "iid_path": "0.npz", "transform_matrix": torch.eye(4).tolist()}
    transforms = {"fl_x": 1.0, "fl_y": 1.0, "cx": 1.0, "cy": 1.0, "h": 2, "w": 2, "frames": [frame]}
    (tmp_path / "transforms.json").write_text(json.dumps(transforms), encoding="utf-8")
    config = NerfstudioDataParserConfig(
        data=tmp_path, orientation_method="none", center_method="none", auto_scale_poses="", train_split_fraction=1.0
    )

    data = InputDataset(config.setup().get_dataparser_outputs(split="train"))[0]

    assert data["iid_albedo"][0, 1].tolist() == [0.25, 0.5, 0.75]
    assert data["iid_valid"][..., 0].tolist() == valid.tolist()
    assert data["iid_roughness"].shape == data["iid_metallic"].shape == (2, 2, 1)
    assert float(data["iid_metallic"][1, 1, 0]) == 0.125


def test_relative_l1_weighs_a_dark_error_above_an_equal_bright_one():
    loss = RelativeL1Loss(eps=0.05)
    dark = loss(torch.tensor([[0.15, 0.15, 0.15]]), torch.tensor([[0.05, 0.05, 0.05]]))
    bright = loss(torch.tensor([[0.9, 0.9, 0.9]]), torch.tensor([[0.8, 0.8, 0.8]]))
    assert dark > 5 * bright


def test_dark_weight_is_one_at_gamma_zero_and_falls_with_luminance():
    grey = torch.linspace(0.0, 1.0, 5)[:, None].expand(5, 3)
    assert torch.equal(dark_pixel_weight(grey, 0.0), torch.ones(5, 1))
    weight = dark_pixel_weight(grey, 2.0)[:, 0]
    assert weight[0] == 1.0 and weight[-1] < 1e-6
    assert (weight[1:] < weight[:-1]).all()


def test_normal_prior_weight_holds_then_falls_linearly_to_zero():
    factors = [linear_decay(step, 1000, 5000) for step in (0, 1000, 2000, 3000, 5000, 9999)]
    assert factors == [1.0, 1.0, 0.75, 0.5, 0.0, 0.0]
    assert linear_decay(2500, 0, 5000) == 0.5


def test_albedo_loss_ignores_the_prior_scale_and_invalid_pixels():
    target = torch.tensor([[0.2, 0.4, 0.6], [0.4, 0.2, 0.1], [0.9, 0.9, 0.9]])
    pred = target * torch.tensor([0.5, 0.7, 0.9])  # a per-channel light-scale mismatch
    pred[2] = 0.0  # the last pixel disagrees but is invalid
    valid = torch.tensor([[1.0], [1.0], [0.0]])
    assert gain_aligned_l1_loss(pred, target, valid).item() < 1e-6
    assert gain_aligned_l1_loss(pred, target, torch.zeros(3, 1)).item() == 0.0

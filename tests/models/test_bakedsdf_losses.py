"""BakedSDF builds its own loss dict, but must still apply the surface model's foreground-mask and prior losses."""

from __future__ import annotations

import math

import pytest
import torch

from sdfstudio.cameras.rays import RayBundle
from sdfstudio.data.scene_box import SceneBox
from sdfstudio.field_components.field_heads import FieldHeadNames
from sdfstudio.models.bakedsdf import BakedSDFFactoModel, BakedSDFModelConfig

NUM_SAMPLES = 48


def _model(monkeypatch, sdf_density: float, **config_kwargs) -> BakedSDFFactoModel:
    """bakedsdf with a background MLP, its fields stubbed: a unit sphere of SDF_DENSITY whose normals face the
    camera, and an opaque background."""
    config = BakedSDFModelConfig(background_model="mlp", **config_kwargs)
    scene_box = SceneBox(aabb=torch.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]))
    model = BakedSDFFactoModel(config=config, scene_box=scene_box, num_train_data=1, device="cpu")
    model.train()

    def proposal_sampler(ray_bundle, density_fns):
        # uniform bins through the unit sphere: samples in front of, inside and behind it
        spacing = torch.linspace(0.0, 1.0, NUM_SAMPLES + 1)[None, :, None]
        bins = 6.0 * spacing
        ray_samples = ray_bundle.get_ray_samples(
            bin_starts=bins[:, :-1],
            bin_ends=bins[:, 1:],
            spacing_starts=spacing[:, :-1],
            spacing_ends=spacing[:, 1:],
        )
        return ray_samples, [], []

    def sdf_field(ray_samples):
        shape = ray_samples.frustums.starts.shape[:-1]
        normals = torch.zeros(*shape, 3)
        normals[..., 2] = -1.0
        return {
            FieldHeadNames.DENSITY: torch.full((*shape, 1), sdf_density),
            FieldHeadNames.RGB: torch.zeros(*shape, 3),
            FieldHeadNames.NORMAL: normals,
            FieldHeadNames.GRADIENT: -normals,
            "points_norm": ray_samples.frustums.get_start_positions().norm(dim=-1, keepdim=True),
        }

    def background_field(ray_samples):
        shape = ray_samples.frustums.starts.shape[:-1]
        return {
            FieldHeadNames.DENSITY: torch.full((*shape, 1), 1e3),
            FieldHeadNames.RGB: torch.ones(*shape, 3),
        }

    monkeypatch.setattr(model.proposal_sampler, "forward", proposal_sampler)
    monkeypatch.setattr(model.field, "forward", sdf_field)
    monkeypatch.setattr(model.field_background, "forward", background_field)
    return model


def _ray_through_unit_sphere() -> RayBundle:
    return RayBundle(
        origins=torch.tensor([[0.0, 0.0, -3.0]]),
        directions=torch.tensor([[0.0, 0.0, 1.0]]),
        pixel_area=torch.ones(1, 1),
        directions_norm=torch.ones(1, 1),
        camera_indices=torch.zeros(1, 1, dtype=torch.long),
    )


@pytest.mark.parametrize(
    ("fg_mask", "expected_bce"),
    [
        (1.0, -math.log(1e-3)),  # object pixel over a hole: maximal penalty, background opacity does not count
        (0.0, -math.log(1.0 - 1e-3)),  # background pixel: the opaque background field is not penalised
    ],
)
def test_bakedsdf_applies_fg_mask_loss(monkeypatch, fg_mask, expected_bce):
    model = _model(monkeypatch, sdf_density=0.0, fg_mask_loss_mult=1.0)
    outputs = model.get_outputs(_ray_through_unit_sphere())
    batch = {"image": torch.ones(1, 3), "fg_mask": torch.full((1, 1), fg_mask)}

    loss_dict = model.get_loss_dict(outputs, batch)

    assert loss_dict["fg_mask_loss"].item() == pytest.approx(expected_bce, rel=1e-3)
    assert {"rgb_loss", "eikonal_loss", "interlevel_loss"} <= loss_dict.keys()


@pytest.mark.parametrize(
    ("prior_z", "expected_loss"),
    [
        (-1.0, 0.0),  # the prior agrees with the rendered normal
        (1.0, 4.0),  # opposite prior: L1 of 2 on z, plus 1 - cos = 2
    ],
)
def test_bakedsdf_applies_mono_normal_loss(monkeypatch, prior_z, expected_loss):
    model = _model(monkeypatch, sdf_density=1e3, mono_normal_loss_mult=1.0)
    outputs = model.get_outputs(_ray_through_unit_sphere())
    batch = {"image": torch.ones(1, 3), "normal": torch.tensor([[0.0, 0.0, prior_z]])}

    loss_dict = model.get_loss_dict(outputs, batch)

    assert loss_dict["normal_loss"].item() == pytest.approx(expected_loss, abs=1e-3)

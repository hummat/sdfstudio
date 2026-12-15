"""The foreground mask supervises the object's opacity, not the background field merged into the same samples."""

from __future__ import annotations

import math

import pytest
import torch

from sdfstudio.cameras.rays import RayBundle
from sdfstudio.data.scene_box import SceneBox
from sdfstudio.field_components.field_heads import FieldHeadNames
from sdfstudio.models.neus_facto import NeuSFactoModel, NeuSFactoModelConfig

NUM_SAMPLES = 48
FG_MASK_LOSS_MULT = 1.0


@pytest.fixture(name="model")
def fixture_model(monkeypatch):
    """neus-facto with a background MLP, its fields stubbed: the SDF has a hole on the ray, the background is opaque."""
    config = NeuSFactoModelConfig(background_model="mlp", fg_mask_loss_mult=FG_MASK_LOSS_MULT)
    scene_box = SceneBox(aabb=torch.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]))
    model = NeuSFactoModel(config=config, scene_box=scene_box, num_train_data=1, device="cpu")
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

    def sdf_field(ray_samples, return_alphas=False):
        shape = ray_samples.frustums.starts.shape[:-1]
        normals = torch.zeros(*shape, 3)
        normals[..., 2] = -1.0
        return {
            FieldHeadNames.SDF: torch.ones(*shape, 1),
            FieldHeadNames.ALPHA: torch.zeros(*shape, 1),  # no surface anywhere on the ray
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
def test_fg_mask_loss_ignores_background_opacity(model, fg_mask, expected_bce):
    outputs = model.get_outputs(_ray_through_unit_sphere())
    batch = {"image": torch.ones(1, 3), "fg_mask": torch.full((1, 1), fg_mask)}

    loss_dict = model.get_loss_dict(outputs, batch)

    assert outputs["accumulation"].item() == pytest.approx(1.0, abs=1e-3)  # the background makes the ray opaque
    assert loss_dict["fg_mask_loss"].item() == pytest.approx(expected_bce * FG_MASK_LOSS_MULT, rel=1e-3)
    assert outputs["fg_accumulation"].item() == pytest.approx(0.0, abs=1e-6)

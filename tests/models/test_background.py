"""`background`: photo backgrounds show the background field behind the object's box and train without the mask
loss; masked photos keep the background colour and the mask loss."""

from __future__ import annotations

import pytest
import torch

from sdfstudio.cameras.rays import RayBundle
from sdfstudio.data.scene_box import SceneBox
from sdfstudio.field_components.field_heads import FieldHeadNames
from sdfstudio.models.base_surface_model import SurfaceModelConfig
from sdfstudio.models.neus_facto import NeuSFactoModel, NeuSFactoModelConfig

NUM_SAMPLES = 16
OBJECT_RGB = 0.25


def _model(monkeypatch, background: str, sdf_alpha: float, bg_density: float = 1e3) -> NeuSFactoModel:
    """neus-facto under a 0.5-half-extent box, fields stubbed: the SDF has alpha SDF_ALPHA at every sample and colour
    OBJECT_RGB, the background field is white with density BG_DENSITY."""
    scene_box = SceneBox(
        aabb=torch.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]),
        collider_type="object",
        object_rotation=torch.eye(3),
        object_half_extents=torch.tensor([0.5, 0.5, 0.5]),
    )
    config = NeuSFactoModelConfig(background_model="mlp", background=background)
    model = NeuSFactoModel(config=config, scene_box=scene_box, num_train_data=1, device="cpu")
    model.train()

    def proposal_sampler(ray_bundle, density_fns):
        spacing = torch.linspace(0.0, 1.0, NUM_SAMPLES + 1)[None, :, None]
        bins = ray_bundle.nears[:, None] + (ray_bundle.fars - ray_bundle.nears)[:, None] * spacing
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
            FieldHeadNames.ALPHA: torch.full((*shape, 1), sdf_alpha),
            FieldHeadNames.RGB: torch.full((*shape, 3), OBJECT_RGB),
            FieldHeadNames.NORMAL: normals,
            FieldHeadNames.GRADIENT: -normals,
            "points_norm": ray_samples.frustums.get_start_positions().norm(dim=-1, keepdim=True),
        }

    def background_field(ray_samples):
        shape = ray_samples.frustums.starts.shape[:-1]
        return {
            FieldHeadNames.DENSITY: torch.full((*shape, 1), bg_density),
            FieldHeadNames.RGB: torch.ones(*shape, 3),
        }

    monkeypatch.setattr(model.proposal_sampler, "forward", proposal_sampler)
    monkeypatch.setattr(model.field, "forward", sdf_field)
    monkeypatch.setattr(model.field_background, "forward", background_field)
    return model


@pytest.mark.parametrize(
    ("background", "sdf_alpha", "bg_density", "expected_rgb"),
    [
        pytest.param("photo", 0.0, 1e3, 1.0, id="empty-box-shows-background"),
        # else the SDF has to paint the backdrop, on walls around the object
        pytest.param("photo", 0.0, 0.0, 1.0, id="background-without-density-still-shows"),
        pytest.param("photo", 1.0, 1e3, OBJECT_RGB, id="object-hides-background"),
        pytest.param("masked", 0.0, 1e3, 0.0, id="masked-keeps-background-colour"),
    ],
)
def test_background_shows_behind_the_object_box(monkeypatch, background, sdf_alpha, bg_density, expected_rgb):
    model = _model(monkeypatch, background, sdf_alpha, bg_density)
    rays = RayBundle(
        origins=torch.tensor([[0.0, 0.0, -3.0]]),
        directions=torch.tensor([[0.0, 0.0, 1.0]]),
        pixel_area=torch.ones(1, 1),
        directions_norm=torch.ones(1, 1),
        camera_indices=torch.zeros(1, 1, dtype=torch.long),
    )

    outputs = model(rays)  # the collider bounds the ray to the box, z in [-0.5, 0.5]

    assert outputs["rgb"] == pytest.approx(torch.full((1, 3), expected_rgb), abs=1e-3)


@pytest.mark.parametrize(
    ("background", "fg_mask_loss_mult", "expected"),
    [("masked", None, 0.01), ("photo", None, 0.0), ("photo", 0.5, 0.5), ("masked", 0.0, 0.0)],
)
def test_the_mask_loss_follows_the_background_unless_set(background, fg_mask_loss_mult, expected):
    config = SurfaceModelConfig(background=background, fg_mask_loss_mult=fg_mask_loss_mult)
    assert config.get_fg_mask_loss_mult() == expected

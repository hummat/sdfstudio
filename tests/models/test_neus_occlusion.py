"""Occlusion-aware PBR shading on the NeuS model, as the grid recipe uses it: object bound, background MLP."""

from __future__ import annotations

import pytest
import torch

from sdfstudio.cameras.rays import RayBundle
from sdfstudio.data.scene_box import SceneBox
from sdfstudio.fields.sdf_field import SDFFieldConfig
from sdfstudio.models.neus import NeuSModel, NeuSModelConfig

NUM_RAYS = 32


@pytest.fixture(name="model")
def fixture_model():
    torch.manual_seed(0)
    field = SDFFieldConfig(
        color_model="pbr",
        use_grid_feature=True,
        num_layers=2,
        hidden_dim=16,
        num_layers_color=2,
        hidden_dim_color=16,
        geo_feat_dim=8,
        num_levels=2,
        log2_hashmap_size=8,
        bias=0.3,
    )
    config = NeuSModelConfig(
        sdf_field=field,
        background_model="mlp",
        pbr_occlusion=True,
        num_samples=8,
        num_samples_importance=8,
        num_up_sample_steps=2,
        num_samples_outside=4,
    )
    scene_box = SceneBox(
        aabb=torch.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]),
        collider_type="object",
        object_rotation=torch.eye(3),
        object_half_extents=torch.tensor([0.4, 0.4, 0.6]),
    )
    return NeuSModel(config=config, scene_box=scene_box, num_train_data=2, device="cpu")


def _rays_at_the_object() -> RayBundle:
    origins = torch.tensor([[0.0, -3.0, 0.0]]).expand(NUM_RAYS, 3)
    targets = torch.rand(NUM_RAYS, 3) * 0.6 - 0.3
    directions = torch.nn.functional.normalize(targets - origins, dim=-1)
    return RayBundle(
        origins=origins,
        directions=directions,
        pixel_area=torch.full((NUM_RAYS, 1), 1e-6),
        directions_norm=torch.ones(NUM_RAYS, 1),
        camera_indices=torch.randint(0, 2, (NUM_RAYS, 1)),
    )


def test_occlusion_shading_trains_on_neus_without_nans(model):
    model.train()
    ray_bundle = model.collider(_rays_at_the_object())
    outputs = model.get_outputs(ray_bundle)
    batch = {"image": torch.rand(NUM_RAYS, 3)}

    loss = sum(model.get_loss_dict(outputs, batch).values())
    loss.backward()

    assert torch.isfinite(outputs["rgb"]).all()
    assert torch.isfinite(loss)
    indirect = [p for p in model.get_param_groups()["fields"] if p in set(model.indirect_light.parameters())]
    assert indirect, "the indirect light trains with the fields"
    for group in model.get_param_groups().values():
        for param in group:
            assert param.grad is None or torch.isfinite(param.grad).all()


def test_traced_rays_end_where_the_object_bound_ends(model):
    # inside the unit sphere but beside the box: the field is never fitted there, so it cannot occlude
    points = torch.tensor([[0.0, 0.0, 0.5], [0.7, 0.0, 0.0]])
    assert model._inside_traced_region(points).tolist() == [True, False]

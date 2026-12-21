from __future__ import annotations

import torch

from sdfstudio.field_components.pbr import (
    IRRADIANCE_KAPPA_INV,
    IntegratedDirEncoding,
    cosine_hemisphere_directions,
    sphere_trace_occlusion,
    split_sum_shading,
)
from sdfstudio.fields.sdf_field import SDFFieldConfig

AABB = torch.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]])


def _inside_unit_sphere(points: torch.Tensor) -> torch.Tensor:
    return points.norm(dim=-1) < 1.0


def _white_furnace(base: float, metallic: float) -> torch.Tensor:
    """Reflected radiance under a constant white environment over a grid of roughness and view angles."""
    roughness, n_dot_v = torch.meshgrid(torch.linspace(0, 1, 21), torch.linspace(0, 1, 21), indexing="ij")
    roughness, n_dot_v = roughness.reshape(-1, 1), n_dot_v.reshape(-1, 1)
    ones = torch.ones(roughness.shape[0], 3)
    diffuse, specular = split_sum_shading(
        ones * base, torch.full_like(roughness, metallic), roughness, n_dot_v, ones, ones
    )
    return diffuse + specular


def test_split_sum_white_furnace_conserves_energy():
    assert torch.allclose(_white_furnace(base=1.0, metallic=1.0), torch.ones(1), atol=1e-5)
    for base in (0.0, 0.5, 1.0):
        for metallic in (0.0, 0.5):
            assert _white_furnace(base, metallic).max() <= 1.0 + 1e-6


def test_hemisphere_rays_leaving_a_plane_are_visible_and_rays_into_it_occluded():
    # Ground plane z = 0, solid below; a point just above it with the plane's normal.
    def plane_sdf(points: torch.Tensor) -> torch.Tensor:
        return points[:, 2]

    normals = torch.tensor([[0.0, 0.0, 1.0]])
    directions = cosine_hemisphere_directions(normals, num_directions=8)[0]
    origins = torch.tensor([[0.1, -0.2, 0.02]]).expand_as(directions)
    kwargs = {"num_steps": 64, "hit_eps": 1e-3, "min_step": 1e-3, "inside": _inside_unit_sphere}

    assert not sphere_trace_occlusion(plane_sdf, origins, directions, **kwargs).any()
    assert sphere_trace_occlusion(plane_sdf, origins, -directions, **kwargs).all()


def test_sphere_blocks_rays_towards_it():
    def sphere_sdf(points: torch.Tensor) -> torch.Tensor:
        return points.norm(dim=-1) - 0.5

    origins = torch.tensor([[0.0, 0.0, 0.8], [0.0, 0.0, 0.8]])
    directions = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]])
    occluded = sphere_trace_occlusion(
        sphere_sdf, origins, directions, num_steps=32, hit_eps=1e-3, min_step=1e-3, inside=_inside_unit_sphere
    )
    assert occluded.tolist() == [True, False]


def test_rays_stop_at_the_region_edge_before_a_surface_beyond_it():
    # A wall at z = 0.6 that the field was never fitted at: outside the region, so it does not occlude.
    def wall_sdf(points: torch.Tensor) -> torch.Tensor:
        return 0.6 - points[:, 2]

    origins = torch.zeros(1, 3)
    directions = torch.tensor([[0.0, 0.0, 1.0]])
    kwargs = {"num_steps": 32, "hit_eps": 1e-3, "min_step": 1e-3}

    assert sphere_trace_occlusion(wall_sdf, origins, directions, inside=_inside_unit_sphere, **kwargs).all()
    assert not sphere_trace_occlusion(
        wall_sdf, origins, directions, inside=lambda points: points[:, 2].abs() < 0.5, **kwargs
    ).any()


def test_degree_16_encoding_survives_float16_autocast():
    """Regression: degree 16's Legendre coefficients (up to 9e4) overflow float16, so under mixed precision
    every feature of env_light_deg_view=5 was inf or NaN from the first step."""
    ide = IntegratedDirEncoding(deg_view=5)
    directions = torch.nn.functional.normalize(torch.randn(256, 3), dim=-1)
    kappa_inv = torch.full((256, 1), IRRADIANCE_KAPPA_INV)
    reference = ide(directions, kappa_inv)
    with torch.autocast("cpu", dtype=torch.float16):
        features = ide(directions, kappa_inv)
    assert torch.allclose(features.float(), reference, atol=1e-5)


def test_reflective_colour_sees_geometry_features_only_through_base_colour_and_roughness():
    config = SDFFieldConfig(
        appearance="reflective", num_layers=2, hidden_dim=16, geo_feat_dim=8, num_levels=2, log2_hashmap_size=8
    )
    field = config.setup(aabb=AABB, num_images=2)
    for head in (field.diffuse_color_pred, field.roughness_pred):
        torch.nn.init.zeros_(head.weight)
    num_samples = 64
    directions = torch.nn.functional.normalize(torch.randn(num_samples, 3), dim=-1)
    gradients = torch.randn(num_samples, 3)
    camera_indices = torch.zeros(num_samples, dtype=torch.long)

    first = field.get_reflective_outputs(directions, gradients, torch.randn(num_samples, 8), camera_indices)
    second = field.get_reflective_outputs(directions, gradients, torch.randn(num_samples, 8), camera_indices)
    for key in ("rgb", "diffuse", "specular", "roughness"):
        assert torch.equal(first[key], second[key]), key


def test_pbr_field_starts_as_mid_grey():
    config = SDFFieldConfig(
        appearance="pbr", num_layers=2, hidden_dim=16, geo_feat_dim=8, num_levels=2, log2_hashmap_size=8
    )
    field = config.setup(aabb=AABB, num_images=2)
    num_samples = 64
    directions = torch.nn.functional.normalize(torch.randn(num_samples, 3), dim=-1)
    outputs = field.get_pbr_outputs(
        directions, -directions, 0.1 * torch.randn(num_samples, 8), torch.zeros(num_samples, dtype=torch.long)
    )
    assert ((outputs["rgb"] > 0.45) & (outputs["rgb"] < 0.65)).all()
    assert (outputs["metallic"] < 0.1).all()

"""`hull_init`: the visual hull carved from masks, and the SDF field fitted to it, lie where the object is."""

from __future__ import annotations

import pytest
import torch

from sdfstudio.cameras.camera_utils import viewmatrix
from sdfstudio.cameras.cameras import Cameras
from sdfstudio.fields.sdf_field import SDFFieldConfig
from sdfstudio.model_components.visual_hull import fit_sdf, visual_hull_sdf

# Two balls of different size off every axis: with a flipped axis or the wrong scale they land in empty space.
CENTRES = torch.tensor([[0.4, -0.3, 0.2], [-0.15, 0.35, -0.45]])
RADII = torch.tensor([0.2, 0.12])
SIZE = 96


def _cameras() -> Cameras:
    """Two rings of cameras around the origin, 3 away. The last one is so close that the big ball leaves its frame."""
    angles = torch.arange(8) * torch.pi / 4
    heights = torch.where(torch.arange(8) % 2 == 0, 0.3, 0.8)
    origins = 3 * torch.stack([angles.cos() * heights.cos(), angles.sin() * heights.cos(), heights.sin()], dim=-1)
    origins[-1] *= 0.4
    poses = torch.stack([viewmatrix(o, torch.tensor([0.0, 0.0, 1.0]), o)[:3] for o in origins])
    return Cameras(camera_to_worlds=poses, fx=130.0, fy=120.0, cx=50.0, cy=44.0, width=SIZE, height=SIZE)


def _masks(cameras: Cameras) -> list[torch.Tensor]:
    """The balls seen along the rays the training would cast."""
    masks = []
    for i in range(len(cameras)):
        rays = cameras.generate_rays(i)
        to_centre = CENTRES - rays.origins[..., None, :]
        along = (to_centre * rays.directions[..., None, :]).sum(dim=-1, keepdim=True)
        distance = (to_centre - along * rays.directions[..., None, :]).norm(dim=-1)
        masks.append((distance < RADII).any(dim=-1))
    return masks


@pytest.mark.parametrize("bad_mask", [False, True])
def test_the_fitted_sdf_is_negative_inside_the_object_and_nowhere_else(bad_mask):
    cameras = _cameras()
    masks = _masks(cameras)
    assert masks[-1][0].any() or masks[-1][-1].any() or masks[-1][:, 0].any() or masks[-1][:, -1].any()
    if bad_mask:
        masks[0] = torch.zeros_like(masks[0])
        masks[0][:5, 40:50] = True

    hull = visual_hull_sdf(masks, cameras, resolution=64)
    torch.manual_seed(0)
    config = SDFFieldConfig(
        use_grid_feature=True,
        log2_hashmap_size=12,
        num_layers=2,
        hidden_dim=64,
        geo_feat_dim=8,
        bias=0.1,
        inside_outside=False,
    )
    field = config.setup(aabb=torch.tensor([[-1.0] * 3, [1.0] * 3]), num_images=1)
    fit_sdf(field, hull, steps=150, num_points=4096)

    directions = torch.nn.functional.normalize(torch.randn(500, 3), dim=-1)
    with torch.no_grad():
        for sdf in (hull.sample, lambda points: field.forward_geonetwork(points)[:, :1]):
            # the true surface lies in the hull (up to the fit's error), and the hull is not much fatter
            for centre, radius in zip(CENTRES, RADII, strict=True):
                assert sdf(centre + directions * radius).max() < 0.01
                assert sdf(centre + directions * (radius + 0.25)).min() > 0.0
            assert sdf(-CENTRES).min() > 0.05
        assert hull.sample(CENTRES)[:, 0] == pytest.approx(-RADII, abs=0.1)

"""Texture bake: RGB comes from directions the training cameras saw."""

import math

import torch
from torch import nn

from sdfstudio.cameras.rays import RayBundle
from sdfstudio.exporter.texture_utils_v2 import query_nerf_textures
from sdfstudio.pipelines.base_pipeline import Pipeline

SEEN, UNSEEN = 0.4, 0.05


class OrbitColourModel(nn.Module):
    """A colour network trained on an orbit above the object: right for rays looking down at the surface,
    arbitrary (dark) for directions no camera covered."""

    device = torch.device("cpu")

    def get_outputs_for_camera_ray_bundle(self, ray_bundle: RayBundle, progress: bool = False, keys=None) -> dict:
        looks_down = ray_bundle.directions[..., 2:] < -0.2
        rgb = torch.where(looks_down, torch.tensor(SEEN), torch.tensor(UNSEEN)).expand(-1, -1, 3)
        return {"rgb": rgb, "normal": -ray_bundle.directions}


class ModelOnlyPipeline(Pipeline):
    def __init__(self, model: nn.Module) -> None:
        nn.Module.__init__(self)
        self.wrapped = model

    @property
    def model(self):
        return self.wrapped


def test_bake_colours_texels_from_camera_directions_orbit_above():
    # Eight cameras on a ring 30 deg above the object. Texel 0 sits on a vertical side facing +x, which
    # no camera sees head-on; texel 1 faces straight down, which no camera sees at all.
    ring = [2 * math.pi * i / 8 for i in range(8)]
    up = math.radians(30)
    centres = torch.tensor(
        [[3 * math.cos(a) * math.cos(up), 3 * math.sin(a) * math.cos(up), 3 * math.sin(up)] for a in ring]
    )
    origins = torch.zeros(1, 2, 3)
    normals = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]])

    textures = query_nerf_textures(
        ModelOnlyPipeline(OrbitColourModel()), origins, normals, torch.ones(1, 2, dtype=torch.bool), centres
    )

    rgb = textures["rgb"][0]
    assert torch.allclose(rgb[0], torch.full((3,), SEEN)), "a side the cameras saw from above bakes what they saw"
    assert torch.allclose(rgb[1], torch.full((3,), UNSEEN)), "a texel no camera faces keeps the query along the normal"
    assert torch.allclose(textures["normal"][0], normals[0]), "the normal map comes from the query along the normal"

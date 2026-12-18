"""
Test samplers
"""

import pytest
import torch

from sdfstudio.cameras.rays import RayBundle
from sdfstudio.model_components.ray_samplers import (
    LinearDisparitySampler,
    LogSampler,
    PDFSampler,
    SqrtSampler,
    UniformLinDispPiecewiseSampler,
    UniformSampler,
)
from sdfstudio.model_components.scene_colliders import NearFarCollider


@pytest.mark.parametrize("sampler_class", [UniformSampler, LinearDisparitySampler, UniformLinDispPiecewiseSampler])
def test_spaced_samplers_never_step_backwards(sampler_class):
    """Empty intervals (ObjectCollider's misses) give zero deltas and nearly empty ones non-negative deltas. A
    negative delta gives a negative proposal weight, which the proposal sampler's fractional anneal power turns
    into NaN."""
    torch.manual_seed(0)
    nears = torch.rand(512, 1) * 5.0 + 0.01
    fars = torch.cat([nears[:256], nears[256:] + 1e-6])
    ray_bundle = RayBundle(
        origins=torch.zeros(512, 3),
        directions=torch.ones(512, 3),
        pixel_area=torch.ones(512, 1),
        nears=nears,
        fars=fars,
    )
    deltas = sampler_class(num_samples=64, single_jitter=True)(ray_bundle).deltas

    assert (deltas[:256] == 0).all(), "an empty interval must give zero-length samples"
    assert (deltas >= 0).all(), "samples must never step backwards along the ray"


def test_uniform_sampler():
    """Test uniform sampler"""
    num_samples = 15
    sampler = UniformSampler(num_samples=num_samples)

    origins = torch.zeros((10, 3))
    directions = torch.ones_like(origins)
    radius = torch.ones((10, 1))
    ray_bundle = RayBundle(origins=origins, directions=directions, pixel_area=radius)
    collider = NearFarCollider(near_plane=2, far_plane=4)
    ray_bundle = collider(ray_bundle)

    ray_samples = sampler(ray_bundle)

    assert ray_samples.frustums.get_positions().shape[-2] == num_samples

    # TODO Tancik: Add more precise tests


def test_lin_disp_sampler():
    """Test linear in disparity sampler"""
    num_samples = 15
    sampler = LinearDisparitySampler(num_samples=num_samples)

    origins = torch.zeros((10, 3))
    directions = torch.ones_like(origins)
    radius = torch.ones((10, 1))
    ray_bundle = RayBundle(origins=origins, directions=directions, pixel_area=radius)
    collider = NearFarCollider(near_plane=2, far_plane=4)
    ray_bundle = collider(ray_bundle)

    ray_samples = sampler(ray_bundle)

    assert ray_samples.frustums.get_positions().shape[-2] == num_samples


def test_sqrt_sampler():
    """Test square root sampler"""
    num_samples = 15
    sampler = SqrtSampler(num_samples=num_samples)

    origins = torch.zeros((10, 3))
    directions = torch.ones_like(origins)
    radius = torch.ones((10, 1))
    ray_bundle = RayBundle(origins=origins, directions=directions, pixel_area=radius)
    collider = NearFarCollider(near_plane=2, far_plane=4)
    ray_bundle = collider(ray_bundle)

    ray_samples = sampler(ray_bundle)

    assert ray_samples.frustums.get_positions().shape[-2] == num_samples


def test_log_sampler():
    """Test log sampler"""
    num_samples = 15
    sampler = LogSampler(num_samples=num_samples)

    origins = torch.zeros((10, 3))
    directions = torch.ones_like(origins)
    radius = torch.ones((10, 1))
    ray_bundle = RayBundle(origins=origins, directions=directions, pixel_area=radius)
    collider = NearFarCollider(near_plane=2, far_plane=4)
    ray_bundle = collider(ray_bundle)

    ray_samples = sampler(ray_bundle)

    assert ray_samples.frustums.get_positions().shape[-2] == num_samples


def test_pdf_sampler():
    """Test pdf sampler"""
    num_samples = 15

    origins = torch.zeros((10, 3))
    directions = torch.ones_like(origins)
    radius = torch.ones((10, 1))
    ray_bundle = RayBundle(origins=origins, directions=directions, pixel_area=radius)
    collider = NearFarCollider(near_plane=2, far_plane=4)
    ray_bundle = collider(ray_bundle)

    uniform_sampler = UniformSampler(num_samples=num_samples)
    coarse_ray_samples = uniform_sampler(ray_bundle)

    weights = torch.ones((10, num_samples, 1))

    # Just check that it doesn't crash. Need to add some actual tests.
    pdf_sampler = PDFSampler(num_samples)
    pdf_sampler(ray_bundle, coarse_ray_samples, weights, num_samples)

    # TODO Tancik: Add more precise tests


if __name__ == "__main__":
    test_uniform_sampler()
    test_pdf_sampler()

"""Foreground-weighted ray sampling of ``PixelSampler``."""

from __future__ import annotations

import pytest
import torch

from sdfstudio.data.pixel_samplers import PixelSampler

HEIGHT, WIDTH, SIDE = 60, 80, 6  # each image's foreground is one SIDE x SIDE square, 0.75% of the image


def _batch(corner: tuple[int, int], mask_device: str = "cpu") -> dict[str, torch.Tensor]:
    """Four images whose foreground square has its top-left corner at CORNER. CacheDataloader keeps the image on
    the CPU and moves the other keys to its device."""
    y, x = corner
    fg_mask = torch.zeros(4, HEIGHT, WIDTH, 1)
    fg_mask[:, y : y + SIDE, x : x + SIDE] = 1.0
    return {
        "image": torch.rand(4, HEIGHT, WIDTH, 3),
        "fg_mask": fg_mask.to(mask_device),
        "image_idx": torch.tensor([5, 6, 7, 8], device=mask_device),
    }


def _share_in_band(pixel_batch: dict, corner: tuple[int, int], radius: int) -> float:
    """Share of the sampled pixels within RADIUS of the square at CORNER."""
    y, x = pixel_batch["indices"][:, 1], pixel_batch["indices"][:, 2]
    y0, x0 = corner
    inside = (y >= y0 - radius) & (y < y0 + SIDE + radius) & (x >= x0 - radius) & (x < x0 + SIDE + radius)
    return inside.float().mean().item()


@pytest.mark.parametrize(
    "mask_device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))],
)
def test_weighted_sampling_follows_the_current_foreground(mask_device: str) -> None:
    torch.manual_seed(0)
    radius = 4  # fg_band 0.05 of the longer side, 80 px
    band_share = (SIDE + 2 * radius) ** 2 / (HEIGHT * WIDTH)  # 4% of each image
    sampler = PixelSampler(4000, fg_fraction=0.75, fg_band=0.05)

    first = sampler.sample(_batch((10, 10), mask_device))
    expected = 0.75 + 0.25 * band_share
    assert abs(_share_in_band(first, (10, 10), radius) - expected) < 0.03, "3 in 4 rays on the foreground band"

    # the dataloader resampled its images: a new batch whose foreground sits elsewhere
    second = sampler.sample(_batch((40, 60), mask_device))
    assert abs(_share_in_band(second, (40, 60), radius) - expected) < 0.03, "foreground recomputed for the new batch"
    assert _share_in_band(second, (10, 10), radius) < 0.1, "no rays drawn from the previous batch's foreground"

    uniform = PixelSampler(4000).sample(_batch((10, 10)))
    assert abs(_share_in_band(uniform, (10, 10), radius) - band_share) < 0.02, "fg_fraction 0 stays uniform"

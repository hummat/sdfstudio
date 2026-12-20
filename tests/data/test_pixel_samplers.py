"""Foreground- and error-weighted ray sampling of ``PixelSampler``."""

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


def test_error_sampling_follows_the_recorded_error() -> None:
    torch.manual_seed(0)
    # no band, all rays by error: the square at (5, 5) spans the four 8x8 cells at the top left of each image
    sampler = PixelSampler(4000, fg_fraction=1.0, fg_band=0.0, error_fraction=1.0)
    batch = _batch((5, 5))

    first = sampler.sample(batch)
    image, y, x = first["indices"].unbind(-1)
    assert bool((y < 16).all() and (x < 16).all()), "rays stay in the foreground's cells"
    assert len(torch.unique(image * 4 + y // 8 * 2 + x // 8)) == 16, "unmeasured cells are all drawn"

    hot = (image == 5) & (y < 8) & (x < 8)  # one cell of the first image fits badly
    sampler.record_error(torch.where(hot, 1.0, 0.01))
    image, y, x = sampler.sample(batch)["indices"].unbind(-1)
    share = ((image == 5) & (y < 8) & (x < 8)).float().mean().item()
    assert abs(share - 1 / (1 + 15 * 0.01)) < 0.03, "rays follow the measured error, 100:1 for the bad cell"

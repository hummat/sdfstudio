from __future__ import annotations

# Copyright 2022 The Nerfstudio Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Code for sampling pixels.
"""

import random

import torch
import torch.nn.functional as F

from sdfstudio.utils.images import BasicImages


def collate_image_dataset_batch(
    batch: dict, num_rays_per_batch: int, keep_full_image: bool = False, indices: torch.Tensor | None = None
):
    """
    Operates on a batch of images and samples pixels to use for generating rays.
    Returns a collated batch which is input to the Graph.
    It will sample only within the valid 'mask' if it's specified.

    Args:
        batch: batch of images to sample from
        num_rays_per_batch: number of rays to sample per batch
        keep_full_image: whether or not to include a reference to the full image in returned batch
        indices: (image, y, x) of the pixels to take, already chosen; None samples them here
    """
    device = batch["image"].device
    num_images, image_height, image_width, _ = batch["image"].shape

    if indices is None:
        # only sample within the mask, if the mask is in the batch
        if "mask" in batch:
            nonzero_indices = torch.nonzero(batch["mask"][..., 0].to(device), as_tuple=False)
            chosen_indices = random.sample(range(len(nonzero_indices)), k=num_rays_per_batch)
            indices = nonzero_indices[chosen_indices]
        else:
            indices = torch.floor(
                torch.rand((num_rays_per_batch, 3), device=device)
                * torch.tensor([num_images, image_height, image_width], device=device)
            ).long()

    c, y, x = (i.flatten() for i in torch.split(indices, 1, dim=-1))

    collated_batch = {
        key: value[c, y, x]
        for key, value in batch.items()
        if key not in ("image_idx", "src_imgs", "src_idxs", "sparse_sfm_points") and value is not None
    }

    assert collated_batch["image"].shape == (num_rays_per_batch, 3), collated_batch["image"].shape

    if "sparse_sfm_points" in batch:
        collated_batch["sparse_sfm_points"] = batch["sparse_sfm_points"].images[c[0]]

    # Needed to correct the random indices to their actual camera idx locations.
    indices[:, 0] = batch["image_idx"][c]
    collated_batch["indices"] = indices  # with the abs camera indices

    if keep_full_image:
        collated_batch["full_image"] = batch["image"]

    return collated_batch


def collate_image_dataset_batch_list(batch: dict, num_rays_per_batch: int, keep_full_image: bool = False):
    """
    Does the same as collate_image_dataset_batch, except it will operate over a list of images / masks inside
    a list.

    We will use this with the intent of DEPRECIATING it as soon as we find a viable alternative.
    The intention will be to replace this with a more efficient implementation that doesn't require a for loop, but
    since pytorch's ragged tensors are still in beta (this would allow for some vectorization), this will do

    Args:
        batch: batch of images to sample from
        num_rays_per_batch: number of rays to sample per batch
        keep_full_image: whether or not to include a reference to the full image in returned batch
    """

    device = batch["image"][0].device
    num_images = len(batch["image"])

    # only sample within the mask, if the mask is in the batch
    all_indices = []
    all_images = []
    all_fg_masks = []

    if "mask" in batch:
        num_rays_in_batch = num_rays_per_batch // num_images
        for i in range(num_images):
            if i == num_images - 1:
                num_rays_in_batch = num_rays_per_batch - (num_images - 1) * num_rays_in_batch
            # nonzero_indices = torch.nonzero(batch["mask"][i][..., 0], as_tuple=False)
            nonzero_indices = batch["mask"][i]

            chosen_indices = random.sample(range(len(nonzero_indices)), k=num_rays_in_batch)
            indices = nonzero_indices[chosen_indices]
            indices = torch.cat([torch.full((num_rays_in_batch, 1), i, device=device), indices], dim=-1)
            all_indices.append(indices)
            all_images.append(batch["image"][i][indices[:, 1], indices[:, 2]])
            if "fg_mask" in batch:
                all_fg_masks.append(batch["fg_mask"][i][indices[:, 1], indices[:, 2]])

    else:
        num_rays_in_batch = num_rays_per_batch // num_images
        for i in range(num_images):
            image_height, image_width, _ = batch["image"][i].shape
            if i == num_images - 1:
                num_rays_in_batch = num_rays_per_batch - (num_images - 1) * num_rays_in_batch
            indices = torch.floor(
                torch.rand((num_rays_in_batch, 3), device=device)
                * torch.tensor([1, image_height, image_width], device=device)
            ).long()
            indices[:, 0] = i
            all_indices.append(indices)
            all_images.append(batch["image"][i][indices[:, 1], indices[:, 2]])
            if "fg_mask" in batch:
                all_fg_masks.append(batch["fg_mask"][i][indices[:, 1], indices[:, 2]])

    indices = torch.cat(all_indices, dim=0)

    c, y, x = (i.flatten() for i in torch.split(indices, 1, dim=-1))
    collated_batch = {
        key: value[c, y, x]
        for key, value in batch.items()
        if key != "image_idx"
        and key != "image"
        and key != "mask"
        and key != "fg_mask"
        and key != "sparse_pts"
        and value is not None
    }

    collated_batch["image"] = torch.cat(all_images, dim=0)
    if len(all_fg_masks) > 0:
        collated_batch["fg_mask"] = torch.cat(all_fg_masks, dim=0)

    if "sparse_pts" in batch:
        rand_idx = random.randint(0, num_images - 1)
        collated_batch["sparse_pts"] = batch["sparse_pts"][rand_idx]

    assert collated_batch["image"].shape == (num_rays_per_batch, 3), collated_batch["image"].shape

    # Needed to correct the random indices to their actual camera idx locations.
    indices[:, 0] = batch["image_idx"][c]
    collated_batch["indices"] = indices  # with the abs camera indices

    if keep_full_image:
        collated_batch["full_image"] = batch["image"]

    return collated_batch


class PixelSampler:  # pylint: disable=too-few-public-methods
    """Samples 'pixel_batch's from 'image_batch's.

    Args:
        num_rays_per_batch: number of rays to sample per batch
        keep_full_image: whether or not to include a reference to the full image in returned batch
        fg_fraction: share of each batch drawn from the foreground ('fg_mask') and a band around it; the rest
            is uniform over the images, so the mask loss still sees empty space. 0 samples uniformly.
        fg_band: width of that band as a share of the image's longer side; the silhouette lives there.
    """

    def __init__(
        self, num_rays_per_batch: int, keep_full_image: bool = False, fg_fraction: float = 0.0, fg_band: float = 0.0
    ) -> None:
        self.num_rays_per_batch = num_rays_per_batch
        self.keep_full_image = keep_full_image
        self.fg_fraction = fg_fraction
        self.fg_band = fg_band
        self._fg_source: torch.Tensor | None = None  # the fg_mask the cached pixels were computed from
        self._fg_pixels: torch.Tensor | None = None

    def _foreground_pixels(self, fg_mask: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Flat (image * H * W + y * W + x) indices on DEVICE of the pixels within fg_band of the foreground
        of FG_MASK (N, H, W, 1), computed once per image batch (a new batch arrives when the dataloader
        resamples its images)."""
        if self._fg_source is not fg_mask:
            num_images, height, width, _ = fg_mask.shape
            assert num_images * height * width < 2**31, "flat pixel indices are int32"
            radius = round(self.fg_band * max(height, width))
            pixels = []
            for i in range(num_images):  # one image at a time keeps the float copy small
                band = (fg_mask[i, ..., 0] > 0.5).float()[None, None]
                if radius > 0:  # separable square dilation
                    band = F.max_pool2d(band, (2 * radius + 1, 1), stride=1, padding=(radius, 0))
                    band = F.max_pool2d(band, (1, 2 * radius + 1), stride=1, padding=(0, radius))
                pixels.append(torch.nonzero(band.flatten()).flatten().int() + i * height * width)
            self._fg_pixels = torch.cat(pixels).to(device)
            self._fg_source = fg_mask
        assert self._fg_pixels is not None
        return self._fg_pixels

    def _weighted_indices(self, batch: dict) -> torch.Tensor:
        """(image, y, x) of num_rays_per_batch pixels, fg_fraction of them from the foreground band and the
        rest uniform over the images."""
        if "fg_mask" not in batch or "mask" in batch:
            raise ValueError("Foreground-weighted sampling needs 'fg_mask' and no 'mask' in the image batch.")
        num_images, height, width, _ = batch["image"].shape
        # the indices index every key, so they live with the image, which the dataloader may keep on the CPU
        # while it moves the masks to the GPU
        device = batch["image"].device
        foreground = self._foreground_pixels(batch["fg_mask"], device)
        num_fg = round(self.fg_fraction * self.num_rays_per_batch)
        flat = torch.cat(
            [
                foreground[torch.randint(len(foreground), (num_fg,), device=device)].long(),
                torch.randint(num_images * height * width, (self.num_rays_per_batch - num_fg,), device=device),
            ]
        )
        return torch.stack([flat // (height * width), flat % (height * width) // width, flat % width], dim=-1)

    def set_num_rays_per_batch(self, num_rays_per_batch: int):
        """Set the number of rays to sample per batch.

        Args:
            num_rays_per_batch: number of rays to sample per batch
        """
        self.num_rays_per_batch = num_rays_per_batch

    def sample(self, image_batch: dict):
        """Sample an image batch and return a pixel batch.

        Args:
            image_batch: batch of images to sample from
        """
        if self.fg_fraction > 0 and not isinstance(image_batch["image"], torch.Tensor):
            raise NotImplementedError("Foreground-weighted sampling needs images of one size (a tensor batch).")
        if isinstance(image_batch["image"], list):
            image_batch = dict(image_batch.items())  # copy the dictioary so we don't modify the original
            pixel_batch = collate_image_dataset_batch_list(
                image_batch,
                self.num_rays_per_batch,
                keep_full_image=self.keep_full_image,
            )
        elif isinstance(image_batch["image"], BasicImages):
            image_batch = dict(image_batch.items())  # copy the dictioary so we don't modify the original
            image_batch["image"] = image_batch["image"].images
            if "mask" in image_batch:
                image_batch["mask"] = image_batch["mask"].images
            # TODO clean up
            if "fg_mask" in image_batch:
                image_batch["fg_mask"] = image_batch["fg_mask"].images
            if "sparse_pts" in image_batch:
                image_batch["sparse_pts"] = image_batch["sparse_pts"].images
            pixel_batch = collate_image_dataset_batch_list(
                image_batch,
                self.num_rays_per_batch,
                keep_full_image=self.keep_full_image,
            )
        elif isinstance(image_batch["image"], torch.Tensor):
            pixel_batch = collate_image_dataset_batch(
                image_batch,
                self.num_rays_per_batch,
                keep_full_image=self.keep_full_image,
                indices=self._weighted_indices(image_batch) if self.fg_fraction > 0 else None,
            )
        else:
            raise ValueError("image_batch['image'] must be a list or torch.Tensor")
        return pixel_batch


def collate_image_dataset_batch_equirectangular(batch: dict, num_rays_per_batch: int, keep_full_image: bool = False):
    """
    Operates on a batch of equirectangular images and samples pixels to use for
    generating rays. Rays will be generated uniformly on the sphere.
    Returns a collated batch which is input to the Graph.
    It will sample only within the valid 'mask' if it's specified.

    Args:
        batch: batch of images to sample from
        num_rays_per_batch: number of rays to sample per batch
        keep_full_image: whether or not to include a reference to the full image in returned batch
    """
    # TODO(kevinddchen): make more DRY
    device = batch["image"].device
    num_images, image_height, image_width, _ = batch["image"].shape

    # only sample within the mask, if the mask is in the batch
    if "mask" in batch:
        # TODO(kevinddchen): implement this
        raise NotImplementedError("Masking not implemented for equirectangular images.")

    # We sample theta uniformly in [0, 2*pi]
    # We sample phi in [0, pi] according to the PDF f(phi) = sin(phi) / 2.
    # This is done by inverse transform sampling.
    # http://corysimon.github.io/articles/uniformdistn-on-sphere/
    num_images_rand = torch.rand(num_rays_per_batch, device=device)
    phi_rand = torch.acos(1 - 2 * torch.rand(num_rays_per_batch, device=device)) / torch.pi
    theta_rand = torch.rand(num_rays_per_batch, device=device)
    indices = torch.floor(
        torch.stack((num_images_rand, phi_rand, theta_rand), dim=-1)
        * torch.tensor([num_images, image_height, image_width], device=device)
    ).long()

    c, y, x = (i.flatten() for i in torch.split(indices, 1, dim=-1))
    collated_batch = {key: value[c, y, x] for key, value in batch.items() if key != "image_idx" and value is not None}

    assert collated_batch["image"].shape == (num_rays_per_batch, 3), collated_batch["image"].shape

    # Needed to correct the random indices to their actual camera idx locations.
    indices[:, 0] = batch["image_idx"][c]
    collated_batch["indices"] = indices  # with the abs camera indices

    if keep_full_image:
        collated_batch["full_image"] = batch["image"]

    return collated_batch


class EquirectangularPixelSampler(PixelSampler):  # pylint: disable=too-few-public-methods
    """Samples 'pixel_batch's from 'image_batch's. Assumes images are
    equirectangular and the sampling is done uniformly on the sphere.

    Args:
        num_rays_per_batch: number of rays to sample per batch
        keep_full_image: whether or not to include a reference to the full image in returned batch
    """

    # overrides base method
    def sample(self, image_batch: dict):
        if self.fg_fraction > 0:
            raise NotImplementedError("Foreground-weighted sampling is not implemented for equirectangular images.")
        pixel_batch = collate_image_dataset_batch_equirectangular(
            image_batch, self.num_rays_per_batch, keep_full_image=self.keep_full_image
        )
        return pixel_batch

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
Implementation of patch warping for multi-view consistency loss.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from sdfstudio.cameras.cameras import Cameras
from sdfstudio.cameras.rays import RaySamples


def get_intersection_points(
    ray_samples: RaySamples,
    sdf: torch.Tensor,
    normal: torch.Tensor,
    in_image_mask: torch.Tensor,
):
    """compute intersection points

    Args:
        ray_samples (RaySamples): _description_
        sdf (torch.Tensor): _description_
        normal (torch.Tensor): _description_
        in_image_mask (torch.Tensor): we only use the rays in the range of [half_patch:h-half_path, half_patch:w-half_path]
    Returns:
        _type_: _description_
    """
    # TODO we should support different ways to compute intersections

    # Calculate if sign change occurred and concat 1 (no sign change) in
    # last dimension
    n_rays, n_samples = ray_samples.shape
    starts = ray_samples.frustums.starts
    sign_matrix = torch.cat(
        [
            torch.sign(sdf[:, :-1, 0] * sdf[:, 1:, 0]),
            torch.ones(n_rays, 1).to(sdf.device),
        ],
        dim=-1,
    )
    cost_matrix = sign_matrix * torch.arange(n_samples, 0, -1).float().to(sdf.device)

    # Get first sign change and mask for values where a.) a sign changed
    # occurred and b.) no a neg to pos sign change occurred (meaning from
    # inside surface to outside)
    values, indices = torch.min(cost_matrix, -1)
    mask_sign_change = values < 0
    mask_pos_to_neg = sdf[torch.arange(n_rays), indices, 0] > 0

    # Define mask where a valid depth value is found
    mask = mask_sign_change & mask_pos_to_neg & in_image_mask

    # Get depth values and function values for the interval
    d_low = starts[torch.arange(n_rays), indices, 0][mask]
    v_low = sdf[torch.arange(n_rays), indices, 0][mask]
    n_low = normal[torch.arange(n_rays), indices, :][mask]

    indices = torch.clamp(indices + 1, max=n_samples - 1)
    d_high = starts[torch.arange(n_rays), indices, 0][mask]
    v_high = sdf[torch.arange(n_rays), indices, 0][mask]
    n_high = normal[torch.arange(n_rays), indices, :][mask]

    # linear-interpolations or run secant method to refine depth
    z = (v_low * d_high - v_high * d_low) / (v_low - v_high)

    # make this simpler
    origins = ray_samples.frustums.origins[torch.arange(n_rays), indices, :][mask]
    directions = ray_samples.frustums.directions[torch.arange(n_rays), indices, :][mask]

    intersection_points = origins + directions * z[..., None]

    # interpolate normal for simplicity so we don't need to call the model again
    points_normal = (v_low[..., None] * n_high - v_high[..., None] * n_low) / (v_low[..., None] - v_high[..., None])

    points_normal = torch.nn.functional.normalize(points_normal, dim=-1, p=2)

    # filter normals that are perpendicular to view directions
    valid = (points_normal * directions).sum(dim=-1).abs() > 0.1
    intersection_points = intersection_points[valid]
    points_normal = points_normal[valid]
    new_mask = mask.clone()
    new_mask[mask] &= valid

    return intersection_points, points_normal, new_mask


def opencv_world_to_camera(c2w: Tensor) -> tuple[Tensor, Tensor]:
    """Rotations [..., 3, 3] and translations [..., 3] that take world points into the OpenCV camera frame
    (x right, y down, z forward) of nerfstudio camera-to-world poses C2W [..., 3, 4] (OpenGL: y up, z back)."""
    rotation = (c2w[..., :3, :3] * c2w.new_tensor([1.0, -1.0, -1.0])).transpose(-1, -2)
    translation = -(rotation @ c2w[..., :3, 3:]).squeeze(-1)
    return rotation, translation


def plane_homographies(
    points: Tensor,
    normals: Tensor,
    ref_rotation: Tensor,
    ref_translation: Tensor,
    ref_K: Tensor,
    src_rotation: Tensor,
    src_translation: Tensor,
    src_K: Tensor,
) -> Tensor:
    """Homographies [R, S, 3, 3] that map homogeneous reference pixels (in K's frame) to source pixels through
    the planes tangent to the surface at POINTS [R, 3] with NORMALS [R, 3] (world). The reference camera of
    each point is REF_* ([R, 3, 3], [R, 3], [R, 3, 3]), its S source cameras SRC_* ([R, S, 3, 3], [R, S, 3],
    [R, S, 3, 3]), world-to-camera in OpenCV convention as `opencv_world_to_camera` gives them."""
    p_ref = (ref_rotation @ points[..., None]).squeeze(-1) + ref_translation  # [R, 3]
    n_ref = (ref_rotation @ normals[..., None]).squeeze(-1)  # [R, 3]
    # x_src = R_rel x_ref + t_rel, and n_ref . x_ref = d on the plane
    rotation_rel = src_rotation @ ref_rotation.transpose(-1, -2)[:, None]  # [R, S, 3, 3]
    translation_rel = src_translation - (rotation_rel @ ref_translation[:, None, :, None]).squeeze(-1)  # [R, S, 3]
    plane = n_ref / (n_ref * p_ref).sum(dim=-1, keepdim=True)  # n / d, [R, 3]
    H = rotation_rel + translation_rel[..., None] @ plane[:, None, None, :]
    return src_K @ H @ torch.linalg.inv(ref_K)[:, None]


def source_visibility(
    points: Tensor,
    normals: Tensor,
    src_centres: Tensor,
    src_rotation: Tensor,
    src_translation: Tensor,
    valid_angle_thres: float,
) -> Tensor:
    """[R, S] mask of the source cameras (centres [R, S, 3], OpenCV world-to-camera [R, S, 3, 3] and [R, S, 3])
    that see each surface point [R, 3] from its front side, the cosine between the normal and the direction to the
    camera above VALID_ANGLE_THRES, with the point in front of the camera."""
    to_camera = torch.nn.functional.normalize(src_centres - points[:, None], dim=-1)
    facing = (to_camera * normals[:, None]).sum(dim=-1) > valid_angle_thres
    depth = (src_rotation[..., 2, :] * points[:, None]).sum(dim=-1) + src_translation[..., 2]
    return facing & (depth > 0.01)


def get_homography(
    intersection_points: torch.Tensor,
    normal: torch.Tensor,
    cameras: Cameras,
    valid_angle_thres: float = 0.3,
):
    """Homographies [n_cameras, n_pts, 3, 3] from camera 0 of CAMERAS to each camera through the tangent planes at
    INTERSECTION_POINTS with NORMAL, and the [n_cameras, n_pts] mask of `source_visibility`."""
    device = intersection_points.device
    n_pts = intersection_points.shape[0]
    c2w = cameras.camera_to_worlds.to(device)
    K = cameras.get_intrinsics_matrices().to(device)
    rotation, translation = opencv_world_to_camera(c2w)

    def per_point(x: Tensor) -> Tensor:
        return x[None].expand(n_pts, *x.shape)

    H = plane_homographies(
        intersection_points,
        normal,
        per_point(rotation[0]),
        per_point(translation[0]),
        per_point(K[0]),
        per_point(rotation),
        per_point(translation),
        per_point(K),
    )
    valid = source_visibility(
        intersection_points,
        normal,
        per_point(c2w[:, :3, 3]),
        per_point(rotation),
        per_point(translation),
        valid_angle_thres,
    )
    return H.transpose(0, 1), valid.transpose(0, 1)


class PatchWarping(nn.Module):
    """Standard patch warping."""

    def __init__(
        self,
        patch_size: int = 31,
        pixel_offset: float = 0.5,
        valid_angle_thres: float = 0.3,
    ):
        super().__init__()

        self.patch_size = patch_size
        half_size = patch_size // 2
        self.valid_angle_thres = valid_angle_thres

        # generate pattern
        patch_coords = torch.meshgrid(
            torch.arange(-half_size, half_size + 1),
            torch.arange(-half_size, half_size + 1),
            indexing="xy",
        )

        patch_coords = torch.stack(patch_coords, dim=-1) + pixel_offset  # stored as (y, x) coordinates
        self.patch_coords = torch.cat([patch_coords, torch.zeros_like(patch_coords[..., :1])], dim=-1)

    def forward(
        self,
        ray_samples: RaySamples,
        sdf: torch.Tensor,
        normal: torch.Tensor,
        cameras: Cameras,
        images: torch.Tensor,
        pix_indices: torch.Tensor,
    ):
        device = sdf.device

        cameras = cameras.to(device)

        # filter out the patches that are outside the boarder of image
        in_image_mask = (
            (pix_indices[:, 0] > self.patch_size // 2)
            & (pix_indices[:, 1] > self.patch_size // 2)
            & (pix_indices[:, 0] < (cameras.image_height[0] - self.patch_size // 2 - 1))
            & (pix_indices[:, 1] < (cameras.image_width[0] - self.patch_size // 2 - 1))
        )
        # [n_imgs, n_rays_valid, patch_h*patch_w]

        # find intersection points and normals
        intersection_points, normal, mask = get_intersection_points(ray_samples, sdf, normal, in_image_mask)

        # Attention: we construct homography with OPENCV coordinate system
        H, H_valid_mask = get_homography(intersection_points, normal, cameras, self.valid_angle_thres)

        # Attention uv is (y, x) and we should change to (x, y) for homography
        pix_indices = torch.flip(pix_indices, dims=[-1])[mask].float()
        pix_indices = torch.cat([pix_indices, torch.ones(pix_indices.shape[0], 1).to(device)], dim=-1)  # [n_pts, 3]

        pix_indices = pix_indices[:, None, None, :] + self.patch_coords[None].to(device)  # [n_pts, patch_h, patch_w, 3]
        pix_indices = pix_indices.permute(0, 3, 1, 2).reshape(
            1, -1, 3, self.patch_size**2
        )  # [1, n_pts, 3, patch_h*patch_w]

        warped_indices = H @ pix_indices

        # patches after warping should have positive depth
        positive_depth_mask = warped_indices[:, :, 2, :] >= 0.2
        warped_indices[:, :, 2, :] *= positive_depth_mask
        warped_indices = warped_indices[:, :, :2, :] / (warped_indices[:, :, 2:, :] + 1e-6)

        pix_coords = warped_indices.permute(0, 1, 3, 2).contiguous()  # [..., :2]
        pix_coords[..., 0:1] /= cameras.image_width[:, None, None].to(device) - 1
        pix_coords[..., 1:2] /= cameras.image_height[:, None, None].to(device) - 1
        pix_coords = (pix_coords - 0.5) * 2

        # valid
        valid = (
            (pix_coords[..., 0] > -1.0)
            & (pix_coords[..., 0] < 1.0)
            & (pix_coords[..., 1] > -1.0)
            & (pix_coords[..., 1] < 1.0)
        )  # [n_imgs, n_rays_valid, patch_h*patch_w]

        # combine valid with H
        valid = valid & H_valid_mask[..., None] & positive_depth_mask

        rgb = torch.nn.functional.grid_sample(
            images.permute(0, 3, 1, 2).to(sdf.device),
            pix_coords,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )

        rgb = rgb.permute(0, 2, 3, 1)  # [n_imgs, n_rays_valid, patch_h*patch_w, 3]

        # save as visualization
        if False:
            import cv2

            vis_patch_num = 60
            image = (
                rgb[:, :vis_patch_num, :, :]
                .reshape(-1, vis_patch_num, self.patch_size, self.patch_size, 3)
                .permute(1, 2, 0, 3, 4)
                .reshape(vis_patch_num * self.patch_size, -1, 3)
            )

            cv2.imwrite(
                "vis.png",
                (image.detach().cpu().numpy() * 255).astype(np.uint8)[..., ::-1],
            )
        return rgb, valid


def select_source_views(
    c2w: Tensor,
    K: Tensor,
    width: Tensor,
    height: Tensor,
    num_sources: int,
    min_angle: float = 3.0,
    max_angle: float = 60.0,
) -> Tensor:
    """[N, NUM_SOURCES] source views of each of N cameras (nerfstudio C2W [N, 3, 4], intrinsics K [N, 3, 3], image
    WIDTH and HEIGHT [N]) for patch warping, nearest first.

    The rule: views circle a common focus, the point closest to every optical axis in the least-squares sense.
    A camera's candidates are the other cameras whose direction from the focus lies between MIN_ANGLE (a smaller
    baseline constrains depth too little) and MAX_ANGLE degrees from its own, and whose image shows the focus
    (the views overlap there); it takes the NUM_SOURCES with the smallest angles.
    """
    centres = c2w[:, :3, 3]
    axes = -c2w[:, :3, 2]  # OpenGL cameras look down -z
    off_axis = torch.eye(3, dtype=c2w.dtype, device=c2w.device) - axes[:, :, None] * axes[:, None, :]
    focus = torch.linalg.solve(off_axis.sum(dim=0), (off_axis @ centres[..., None]).sum(dim=0)).squeeze(-1)

    directions = torch.nn.functional.normalize(centres - focus, dim=-1)
    angles = torch.rad2deg(torch.arccos((directions @ directions.T).clamp(-1.0, 1.0)))

    rotation, translation = opencv_world_to_camera(c2w)
    focus_camera = (rotation @ focus) + translation  # [N, 3]
    pixel = (K @ focus_camera[..., None]).squeeze(-1)
    u, v = pixel[:, 0] / pixel[:, 2], pixel[:, 1] / pixel[:, 2]
    shows_focus = (focus_camera[:, 2] > 0) & (u >= 0) & (u <= width) & (v >= 0) & (v <= height)

    eligible = (angles >= min_angle) & (angles <= max_angle) & shows_focus[None, :]
    eligible.fill_diagonal_(False)
    too_few = eligible.sum(dim=1) < num_sources
    if too_few.any():
        raise ValueError(
            f"Cameras {too_few.nonzero().flatten().tolist()} have fewer than {num_sources} source views within "
            f"{min_angle}-{max_angle} degrees that show the scene's focus."
        )
    score = torch.where(eligible, angles, torch.full_like(angles, math.inf))
    return score.argsort(dim=1)[:, :num_sources]


@dataclass
class PatchWarpViews:
    """The training views that random-ray patch warping samples, on the training device."""

    images: Tensor
    """Grayscale images [N, H, W] in [0, 1]."""
    centres: Tensor
    """Camera centres [N, 3]."""
    rotation: Tensor
    """OpenCV world-to-camera rotations [N, 3, 3]."""
    translation: Tensor
    """OpenCV world-to-camera translations [N, 3]."""
    K: Tensor
    """Intrinsics [N, 3, 3]; pixel (row y, column x) has its centre at (x + 0.5, y + 0.5) in their frame."""
    sources: Tensor
    """Source views of each view [N, S], from `select_source_views`."""

    @classmethod
    def from_cameras(cls, cameras: Cameras, images: Tensor, num_sources: int) -> PatchWarpViews:
        """Views of pinhole CAMERAS (distortion ignored) with grayscale IMAGES [N, H, W]."""
        c2w = cameras.camera_to_worlds.float()
        K = cameras.get_intrinsics_matrices().to(c2w.device)
        rotation, translation = opencv_world_to_camera(c2w)
        sources = select_source_views(
            c2w, K, cameras.width.squeeze(-1).float(), cameras.height.squeeze(-1).float(), num_sources
        )
        device = images.device
        return cls(
            images=images,
            centres=c2w[:, :3, 3].to(device),
            rotation=rotation.to(device),
            translation=translation.to(device),
            K=K.to(device),
            sources=sources.to(device),
        )


def sample_bilinear(images: Tensor, image_idx: Tensor, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    """Bilinear samples of IMAGES [N, H, W] at column X and row Y (pixel centres at integers) of image IMAGE_IDX
    (all three of one shape), differentiable in X and Y, and the mask of the positions inside the image."""
    _, height, width = images.shape
    inside = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    x = x.clamp(0, width - 1)
    y = y.clamp(0, height - 1)
    x0 = x.detach().floor().clamp(max=width - 2)
    y0 = y.detach().floor().clamp(max=height - 2)
    wx = x - x0
    wy = y - y0
    flat = images.reshape(-1)
    corner = (image_idx * height + y0.long()) * width + x0.long()
    top = flat[corner] * (1 - wx) + flat[corner + 1] * wx
    bottom = flat[corner + width] * (1 - wx) + flat[corner + width + 1] * wx
    return top * (1 - wy) + bottom * wy, inside


class RayPatchWarping(nn.Module):
    """Patch warping for batches of rays from many images: each ray's patch around its pixel in its own image,
    warped into that image's source views through the plane tangent to the surface where the ray hits it."""

    def __init__(self, patch_size: int = 11, valid_angle_thres: float = 0.3):
        super().__init__()
        self.patch_size = patch_size
        self.valid_angle_thres = valid_angle_thres
        half_size = patch_size // 2
        dy, dx = torch.meshgrid(
            torch.arange(-half_size, half_size + 1), torch.arange(-half_size, half_size + 1), indexing="ij"
        )
        self.offsets = torch.stack([dx.flatten(), dy.flatten()], dim=-1)  # (x, y) [P*P, 2]

    def patch_inside(self, pixels: Tensor, views: PatchWarpViews) -> Tensor:
        """Mask of the (image, y, x) PIXELS [R, 3] whose patch lies inside their image."""
        _, height, width = views.images.shape
        half = self.patch_size // 2
        y, x = pixels[:, 1], pixels[:, 2]
        return (x >= half) & (x <= width - 1 - half) & (y >= half) & (y <= height - 1 - half)

    def forward(self, points: Tensor, normals: Tensor, pixels: Tensor, views: PatchWarpViews) -> tuple[Tensor, Tensor]:
        """Patches [1 + S, R, P*P, 1] and their validity [1 + S, R, P*P] for R rays with (image, y, x) PIXELS [R, 3]
        whose patches lie inside their image, hitting the surface at POINTS [R, 3] with NORMALS [R, 3]. Index 0 is
        the reference patch, then one per source view; source patches that leave the image, lie behind the
        camera or see the surface from behind or at a grazing angle are invalid, as in `PatchWarping`."""
        ref = pixels[:, 0]
        src = views.sources[ref]  # [R, S]
        offsets = self.offsets.to(pixels.device)
        x = pixels[:, 2:3] + offsets[:, 0]  # [R, P*P]
        y = pixels[:, 1:2] + offsets[:, 1]
        ref_patches = views.images[ref[:, None], y, x]

        H = plane_homographies(
            points,
            normals,
            views.rotation[ref],
            views.translation[ref],
            views.K[ref],
            views.rotation[src],
            views.translation[src],
            views.K[src],
        )
        homogeneous = torch.stack([x + 0.5, y + 0.5, torch.ones_like(x)], dim=-1).float()  # [R, P*P, 3]
        warped = torch.einsum("rsij,rpj->rspi", H, homogeneous)  # [R, S, P*P, 3]
        # a plane behind the source camera folds its pixels through the horizon
        in_front = warped[..., 2] > 0.2
        depth = torch.where(in_front, warped[..., 2], torch.ones_like(warped[..., 2]))
        src_patches, inside = sample_bilinear(
            views.images,
            src[..., None].expand(in_front.shape),
            warped[..., 0] / depth - 0.5,
            warped[..., 1] / depth - 0.5,
        )
        visible = source_visibility(
            points, normals, views.centres[src], views.rotation[src], views.translation[src], self.valid_angle_thres
        )
        src_valid = inside & in_front & visible[..., None]

        patches = torch.cat([ref_patches[None], src_patches.permute(1, 0, 2)], dim=0)[..., None]
        valid = torch.cat([torch.ones_like(ref_patches, dtype=torch.bool)[None], src_valid.permute(1, 0, 2)], dim=0)
        return patches, valid

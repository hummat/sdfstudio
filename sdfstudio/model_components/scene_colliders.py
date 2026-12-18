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
Scene Colliders
"""

from __future__ import annotations

import torch
from torch import Tensor as TensorType
from torch import nn

from sdfstudio.cameras.rays import RayBundle
from sdfstudio.data.scene_box import SceneBox


class SceneCollider(nn.Module):
    """Module for setting near and far values for rays."""

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        super().__init__()

    def set_nears_and_fars(self, ray_bundle) -> RayBundle:
        """To be implemented."""
        raise NotImplementedError

    def forward(self, ray_bundle: RayBundle) -> RayBundle:
        """Sets the nears and fars if they are not set already."""
        if ray_bundle.nears is not None and ray_bundle.fars is not None:
            return ray_bundle
        return self.set_nears_and_fars(ray_bundle)


class AABBBoxCollider(SceneCollider):
    """Module for colliding rays with the scene box to compute near and far values.

    Args:
        scene_box: scene box to apply to dataset
    """

    def __init__(self, scene_box: SceneBox, near_plane: float = 0.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.scene_box = scene_box
        self.near_plane = near_plane

    def _intersect_with_aabb(self, rays_o: TensorType, rays_d: TensorType, aabb: TensorType):
        """Returns collection of valid rays within a specified near/far bounding box along with a mask
        specifying which rays are valid

        Args:
            rays_o: (num_rays, 3) ray origins
            rays_d: (num_rays, 3) ray directions
            aabb: (2, 3) This is [min point (x,y,z), max point (x,y,z)]
        """
        # avoid divide by zero
        dir_fraction = 1.0 / (rays_d + 1e-6)

        # x
        t1 = (aabb[0, 0] - rays_o[:, 0:1]) * dir_fraction[:, 0:1]
        t2 = (aabb[1, 0] - rays_o[:, 0:1]) * dir_fraction[:, 0:1]
        # y
        t3 = (aabb[0, 1] - rays_o[:, 1:2]) * dir_fraction[:, 1:2]
        t4 = (aabb[1, 1] - rays_o[:, 1:2]) * dir_fraction[:, 1:2]
        # z
        t5 = (aabb[0, 2] - rays_o[:, 2:3]) * dir_fraction[:, 2:3]
        t6 = (aabb[1, 2] - rays_o[:, 2:3]) * dir_fraction[:, 2:3]

        nears = torch.max(
            torch.cat(
                [torch.minimum(t1, t2), torch.minimum(t3, t4), torch.minimum(t5, t6)],
                dim=1,
            ),
            dim=1,
        ).values
        fars = torch.min(
            torch.cat(
                [torch.maximum(t1, t2), torch.maximum(t3, t4), torch.maximum(t5, t6)],
                dim=1,
            ),
            dim=1,
        ).values

        # clamp to near plane
        near_plane = self.near_plane if self.training else 0
        nears = torch.clamp(nears, min=near_plane)
        fars = torch.maximum(fars, nears + 1e-6)

        return nears, fars

    def set_nears_and_fars(self, ray_bundle: RayBundle) -> RayBundle:
        """Intersects the rays with the scene box and updates the near and far values.
        Populates nears and fars fields and returns the ray_bundle.

        Args:
            ray_bundle: specified ray bundle to operate on
        """
        aabb = self.scene_box.aabb
        nears, fars = self._intersect_with_aabb(ray_bundle.origins, ray_bundle.directions, aabb)
        ray_bundle.nears = nears[..., None]
        ray_bundle.fars = fars[..., None]
        return ray_bundle


class NearFarCollider(SceneCollider):
    """Sets the nears and fars with fixed values.

    Args:
        near_plane: distance to near plane
        far_plane: distance to far plane
    """

    def __init__(self, near_plane: float, far_plane: float, **kwargs) -> None:
        self.near_plane = near_plane
        self.far_plane = far_plane
        super().__init__(**kwargs)

    def set_nears_and_fars(self, ray_bundle: RayBundle) -> RayBundle:
        ones = torch.ones_like(ray_bundle.origins[..., 0:1])
        near_plane = self.near_plane if self.training else self.near_plane  # 0
        ray_bundle.nears = ones * near_plane
        ray_bundle.fars = ones * self.far_plane
        return ray_bundle


class ObjectCollider(SceneCollider):
    """Bounds each ray by an object's box intersected with the sphere around the origin, the SDF's foreground
    region (base_surface_model's get_foreground_mask). A ray that misses that region gets a zero-length
    interval outside the sphere, where it renders transparent: there the background field's alpha is exactly 0
    and an SDF positive outside the object gives an alpha near 0.

    Args:
        rotation: (3, 3), columns are the box's axes
        half_extents: (3,) box half sizes along those axes; the box is centred at the origin
        radius: sphere radius
        near_plane: smallest distance from the ray origin
    """

    def __init__(
        self,
        rotation: TensorType,
        half_extents: TensorType,
        radius: float = 1.0,
        near_plane: float = 0.01,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.register_buffer("rotation", rotation.float())
        self.register_buffer("half_extents", half_extents.float())
        self.radius = radius
        self.near_plane = near_plane

    def set_nears_and_fars(self, ray_bundle: RayBundle) -> RayBundle:
        origins, directions = ray_bundle.origins, ray_bundle.directions
        # slabs in the box's frame; a direction parallel to a slab gets huge t of the right signs. Elementwise
        # products, not matmuls, so autocast keeps them in float32.
        box_origins = (origins[..., None] * self.rotation).sum(dim=-2)
        box_directions = (directions[..., None] * self.rotation).sum(dim=-2)
        box_directions = torch.where(box_directions.abs() < 1e-9, torch.full_like(box_directions, 1e-9), box_directions)
        t1 = (-self.half_extents - box_origins) / box_directions
        t2 = (self.half_extents - box_origins) / box_directions
        box_near = torch.minimum(t1, t2).amax(dim=-1, keepdim=True)
        box_far = torch.maximum(t1, t2).amin(dim=-1, keepdim=True)

        a = (directions * directions).sum(dim=-1, keepdim=True)
        b = (origins * directions).sum(dim=-1, keepdim=True)
        c = (origins * origins).sum(dim=-1, keepdim=True) - self.radius**2
        discriminant = b * b - a * c
        root = discriminant.clamp_min(0.0).sqrt()
        sphere_near, sphere_far = (-b - root) / a, (-b + root) / a

        nears = torch.maximum(torch.maximum(box_near, sphere_near), torch.full_like(box_near, self.near_plane))
        fars = torch.minimum(box_far, sphere_far)
        miss = (discriminant <= 0) | (fars <= nears)
        # just past the sphere's exit, or the near plane for a ray that never enters it
        outside = torch.where(discriminant > 0, sphere_far + 1e-3, torch.zeros_like(sphere_far)).clamp_min(
            self.near_plane
        )
        ray_bundle.nears = torch.where(miss, outside, nears)
        ray_bundle.fars = torch.where(miss, outside, fars)
        return ray_bundle

    def signed_distance(self, positions: TensorType) -> TensorType:
        """Signed distance to the box intersected with the sphere, negative inside; outside it is a lower bound,
        which is all marching cubes needs. No ray samples the field outside this region."""
        local = (positions[..., None] * self.rotation).sum(dim=-2)
        q = local.abs() - self.half_extents
        box = q.clamp_min(0.0).norm(dim=-1) + q.amax(dim=-1).clamp_max(0.0)
        return torch.maximum(box, positions.norm(dim=-1) - self.radius)


class SphereCollider(SceneCollider):
    """Sets the nears and fars with intersection with sphere.

    Args:
        radius: radius of sphere
        soft_intersection: default False, we clamp the value if not intersection found
        if set to True, the distance between near and far is always  2*radius,
    """

    def __init__(self, radius: float = 1.0, soft_intersection=False, **kwargs) -> None:
        self.radius = radius
        self.soft_intersection = soft_intersection
        super().__init__(**kwargs)

    def forward(self, ray_bundle: RayBundle) -> RayBundle:
        ray_cam_dot = (ray_bundle.directions * ray_bundle.origins).sum(dim=-1, keepdims=True)
        under_sqrt = ray_cam_dot**2 - (ray_bundle.origins.norm(p=2, dim=-1, keepdim=True) ** 2 - self.radius**2)

        # sanity check
        under_sqrt = under_sqrt.clamp_min(0.01)

        if self.soft_intersection:
            under_sqrt = torch.ones_like(under_sqrt) * self.radius

        sphere_intersections = (
            torch.sqrt(under_sqrt) * torch.Tensor([-1, 1]).float().to(under_sqrt.device) - ray_cam_dot
        )
        sphere_intersections = sphere_intersections.clamp_min(0.01)

        ray_bundle.nears = sphere_intersections[:, 0:1]
        ray_bundle.fars = sphere_intersections[:, 1:2]
        return ray_bundle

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
Start of an SDF field from the object's visual hull: carve the hull from the masks, turn it into signed distances
and fit the field to them.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from torch import Tensor as TensorType

from sdfstudio.cameras.cameras import Cameras, CameraType
from sdfstudio.fields.sdf_field import SDFField

MIN_VOTES = 3
"""Views that must judge a node before it can belong to the hull (all of them, if there are fewer)."""
DISTANCE_FLOOR = 0.01
"""Distance added to the target's when the fit weighs errors by it, which bounds the weight at the surface."""


@dataclass
class SDFGrid:
    """Signed distances (negative inside) at the nodes of a cubic grid over [-1, 1]^3."""

    values: TensorType
    """(N, N, N), indexed [x, y, z]."""

    def __post_init__(self) -> None:
        near = (self.values.abs() < 2 * self.spacing).nonzero()
        self.surface_nodes = near * self.spacing - 1.0

    @property
    def spacing(self) -> float:
        """Distance between neighbouring nodes."""
        return 2.0 / (len(self.values) - 1)

    def sample(self, points: TensorType) -> TensorType:
        """Trilinear signed distance (N, 1) at points (N, 3)."""
        # grid_sample's coordinates run from the last axis to the first
        grid = points.flip(-1).view(1, 1, 1, -1, 3)
        return F.grid_sample(self.values[None, None], grid, align_corners=True, padding_mode="border").view(-1, 1)


def project(points: TensorType, camera: Cameras) -> tuple[TensorType, TensorType]:
    """Pixel coordinates (N, 2) and depths (N,) of world points (N, 3) in a single perspective camera."""
    local = (points - camera.camera_to_worlds[:3, 3]) @ camera.camera_to_worlds[:3, :3]
    depth = -local[:, 2]  # the camera looks down -z, y up
    x, y = local[:, 0] / depth, -local[:, 1] / depth
    if camera.distortion_params is not None and camera.distortion_params.any():
        k1, k2, k3, k4, p1, p2 = camera.distortion_params
        r = x * x + y * y
        radial = 1 + r * (k1 + r * (k2 + r * (k3 + r * k4)))
        x, y = (
            x * radial + 2 * p1 * x * y + p2 * (r + 2 * x * x),
            y * radial + 2 * p2 * x * y + p1 * (r + 2 * y * y),
        )
    return torch.stack([x * camera.fx + camera.cx, y * camera.fy + camera.cy], dim=-1), depth


def visual_hull_sdf(
    masks: list[TensorType],
    cameras: Cameras,
    tolerance: float = 0.1,
    resolution: int = 256,
    region: Callable[[TensorType], TensorType] | None = None,
) -> SDFGrid:
    """Signed distance to the visual hull of the MASKS, (H, W) bool each, on the cameras' device.

    A node leaves the hull when more than TOLERANCE of the views that judge it miss the mask, so a few bad masks
    don't cut the object; one view may always miss, unless TOLERANCE is 0. A view judges what it has in frame, and
    also what it hasn't unless its mask runs into the image border: then the object goes on outside the photo and the
    view can't tell. Empty masks don't count. Each node stands for the ball around its grid cell, which keeps parts
    thinner than a cell and errs on the fat side.

    REGION maps points (N, 3) to bool: the part of the unit ball the rays can reach. The hull is closed there.
    """
    if (cameras.camera_type != CameraType.PERSPECTIVE.value).any():
        raise NotImplementedError("the visual hull needs perspective cameras")
    views = [i for i, mask in enumerate(masks) if mask.any()]
    device = cameras.device
    axis = torch.linspace(-1.0, 1.0, resolution, device=device)
    points = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).view(-1, 3)
    spacing = 2.0 / (resolution - 1)
    keep = points.norm(dim=-1) < 1.0 - spacing
    if region is not None:
        keep &= region(points)
    nodes = keep.nonzero()[:, 0]
    points = points[nodes]
    votes = torch.zeros(len(nodes), dtype=torch.int32, device=device)
    misses = torch.zeros_like(votes)
    always_allowed = 1 if tolerance > 0 else 0

    for i in views:
        mask, camera = masks[i].cpu().numpy(), cameras[i]
        height, width = mask.shape
        cut = mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
        pixels_to_mask = torch.from_numpy(distance_transform_edt(~mask)).to(device, torch.float32)
        uv, depth = project(points, camera)
        in_frame = (depth > 0) & (uv >= 0).all(dim=-1) & (uv[:, 0] < width) & (uv[:, 1] < height)
        column, row = torch.where(in_frame[:, None], uv, 0.0).long().unbind(dim=-1)
        # a point and a mask pixel d pixels apart, centre to centre, may be up to one pixel closer
        reach = float(max(camera.fx, camera.fy)) * spacing * math.sqrt(3) / 2
        hit = in_frame & ((pixels_to_mask[row, column] - 1.0) * depth <= reach)
        votes += in_frame if cut else 1
        misses += (in_frame & ~hit) if cut else ~hit
        alive = misses <= max(tolerance * len(views), always_allowed)
        nodes, points, votes, misses = nodes[alive], points[alive], votes[alive], misses[alive]

    hull = (votes >= min(MIN_VOTES, len(views))) & (misses <= (tolerance * votes).clamp_min(always_allowed))
    if not views or not hull.any():
        raise ValueError(f"The visual hull is empty: {len(views)} of {len(masks)} masks show the object.")
    inside = torch.zeros(resolution**3, dtype=torch.bool, device=device)
    inside[nodes[hull]] = True
    inside = inside.view(resolution, resolution, resolution).cpu().numpy()
    # the surface lies halfway between an inside node and its outside neighbour
    sdf = distance_transform_edt(~inside) - distance_transform_edt(inside)
    sdf[inside] += 0.5
    sdf[~inside] -= 0.5
    return SDFGrid(torch.from_numpy(sdf).to(device, torch.float32) * spacing)


def sdf_grid_loss(
    field: SDFField, target: SDFGrid, num_points: int, generator: torch.Generator | None = None
) -> TensorType:
    """Mean relative error of the field's SDF against TARGET, half of the points near its surface, half anywhere."""
    device = target.values.device
    nodes = target.surface_nodes
    picks = torch.randint(len(nodes), (num_points // 2,), device=device, generator=generator)
    offsets = torch.rand(num_points // 2, 3, device=device, generator=generator) * 2 - 1
    anywhere = torch.rand(num_points - num_points // 2, 3, device=device, generator=generator) * 2 - 1
    points = torch.cat([nodes[picks] + offsets * target.spacing, anywhere])
    distance = target.sample(points)
    error = (field.forward_geonetwork(points)[:, :1] - distance).abs()
    return (error / (distance.abs() + DISTANCE_FLOOR)).mean()


def fit_sdf(field: SDFField, target: SDFGrid, steps: int = 1000, num_points: int = 1 << 16) -> float:
    """Fit the field's SDF to TARGET and return the last loss.

    Only hash levels with cells no finer than the target's take part. The finer ones keep their initial values and
    zero input weights, so they add no noise and are free to learn detail from the photos."""
    device = target.values.device
    generator = torch.Generator(device).manual_seed(0)  # leaves the training's random numbers alone
    mlp = [p for name, p in field.named_parameters() if name.startswith("glin")]
    optimizer = torch.optim.Adam(
        [{"params": mlp, "lr": 1e-3}, {"params": list(field.encoding.parameters()), "lr": 1e-2}], eps=1e-15
    )
    uses_levels = field.use_grid_feature and field.config.encoding_type == "hash"
    if uses_levels:
        trained_mask = field.hash_encoding_mask.clone()
        # the encoding spans [-2, 2]: level l has cells of 4 / (base_res * growth_factor^l)
        finest = math.log(4.0 / (target.spacing * field.base_res)) / math.log(field.growth_factor)
        field.update_mask(max(1, min(field.num_levels, math.floor(finest) + 1)))
    loss = torch.zeros(())
    for _ in range(steps):
        optimizer.zero_grad()
        loss = sdf_grid_loss(field, target, num_points, generator)
        loss.backward()
        optimizer.step()
    optimizer.zero_grad()
    if uses_levels:
        field.hash_encoding_mask[:] = trained_mask
    return float(loss)

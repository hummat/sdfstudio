# Copyright 2022-2026 The Nerfstudio Team. All rights reserved.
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

"""The surface of the field that is being trained, as a coarse coloured mesh for mini-mesh's browser viewer.

The SDF is evaluated on a small grid, from which surface nets make a mesh on the GPU: one vertex per cell that the
surface crosses, at the mean of the crossings on its edges, and one quad per grid edge that it crosses. One more query
of the field moves the vertices onto the surface and gives their colours. The grid itself also tells the preview's
pictures where along a ray to sample (live_picture.py)."""

from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from sdfstudio.cameras.rays import Frustums, RaySamples
from sdfstudio.field_components.field_heads import FieldHeadNames
from sdfstudio.model_components.scene_colliders import ObjectCollider
from sdfstudio.models.base_surface_model import SurfaceModel

POINTS = 1 << 18  # evaluated at once
REACH = 4.0  # cells that a vertex may have moved since the last mesh; farther, something new appeared
# What the field calls each channel of the protocol that a point on the surface has.
FIELD_OUTPUTS: dict[str, Any] = {
    "rgb": FieldHeadNames.RGB,
    "normal": FieldHeadNames.NORMAL,
    "base_color": "diffuse",
    "roughness": "roughness",
    "metallic": "metallic",
}
CORNERS = torch.tensor([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
EDGES = torch.tensor([(a, b) for a in range(8) for b in range(8) if (a ^ b) in (1, 2, 4) and a < b])


@dataclass
class Grid:
    """SDF values with cubic cells: `sdf` [X, Y, Z], the position `origin` [3] of the first and their `spacing`."""

    sdf: Tensor
    origin: Tensor
    spacing: float

    def at(self, points: Tensor) -> Tensor:
        """The SDF at POINTS [N, S, 3], interpolated; outside the grid the nearest value."""
        size = torch.tensor(self.sdf.shape, device=points.device) - 1
        where = 2 * (points - self.origin) / (self.spacing * size) - 1
        # grid_sample wants the last axis of the volume first
        values = F.grid_sample(
            self.sdf[None, None], where.flip(-1)[None, None], align_corners=True, padding_mode="border"
        )
        return values[0, 0, 0]

    def normals(self, points: Tensor) -> Tensor:
        """The direction [N, 3] in which the SDF rises at POINTS [N, 3]."""
        steps = 0.5 * self.spacing * torch.eye(3, device=points.device)[:, None]
        return F.normalize((self.at(points + steps) - self.at(points - steps)).T.contiguous(), dim=-1)


@torch.no_grad()
def evaluate(model: SurfaceModel, resolution: int) -> Grid:
    """The SDF with RESOLUTION values along the longest side of the object's box or, without one, of the space that
    export covers. As in scripts/extract_mesh.py, space outside the object's box is empty: no ray samples the field
    there."""
    collider, device = model.collider, model.device
    half = torch.ones(3, device=device)
    if isinstance(collider, ObjectCollider):
        half = (collider.rotation.abs() @ collider.half_extents).clamp_max(collider.radius)
    spacing = 2 * float(half.max()) / (resolution - 3)
    half = half + spacing  # a value outside on each side closes the mesh
    counts = (torch.ceil(2 * half / spacing).long() + 1).tolist()
    axes = [torch.arange(n, device=device) * spacing - h for n, h in zip(counts, half)]
    sdf = torch.empty(counts, device=device)
    layers = max(1, POINTS // (counts[1] * counts[2]))
    for first in range(0, counts[0], layers):
        points = torch.stack(torch.meshgrid(axes[0][first : first + layers], *axes[1:], indexing="ij"), dim=-1)
        flat = points.view(-1, 3)
        distance = model.field.forward_geonetwork(flat)[:, 0].float()
        if isinstance(collider, ObjectCollider):
            distance = torch.maximum(distance, collider.signed_distance(flat))
        sdf[first : first + layers] = distance.view(points.shape[:-1])
    return Grid(sdf, -half, spacing)


def surface_nets(grid: Grid) -> tuple[Tensor, Tensor]:
    """The zero level of GRID: vertices [V, 3] and quads [Q, 4], counter-clockwise seen from outside."""
    sdf, device = grid.sdf, grid.sdf.device
    inside = sdf < 0
    count = F.avg_pool3d(inside[None, None].float(), 2, stride=1, divisor_override=1)[0, 0]
    cells = ((count > 0) & (count < 8)).nonzero()  # [V, 3]
    corners, edges = CORNERS.to(device), EDGES.to(device)
    around = cells[:, None] + corners  # [V, 8, 3]
    values = sdf[around.unbind(-1)]
    a, b = values[:, edges[:, 0]], values[:, edges[:, 1]]  # [V, 12]
    crossed = (a < 0) != (b < 0)
    along = torch.where(crossed, a / torch.where(crossed, a - b, 1.0), 0.0)[..., None]
    start, end = corners[edges[:, 0]].float(), corners[edges[:, 1]].float()
    points = (crossed[..., None] * torch.lerp(start, end, along)).sum(1) / crossed.sum(1, keepdim=True)
    vertices = (grid.origin + grid.spacing * (cells + points)).contiguous()

    index = torch.full([n - 1 for n in sdf.shape], -1, dtype=torch.int32, device=device)
    index[cells.unbind(-1)] = torch.arange(len(cells), dtype=torch.int32, device=device)
    quads = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        low, high = inside.narrow(axis, 0, sdf.shape[axis] - 1), inside.narrow(axis, 1, sdf.shape[axis] - 1)
        at = (low != high).nonzero()
        at = at[(at[:, u] > 0) & (at[:, v] > 0)]
        back = [torch.tensor([-du * (k == u) - dv * (k == v) for k in range(3)], device=device) for du, dv in _RING]
        quad = torch.stack([index[(at + offset).unbind(-1)] for offset in back], dim=-1)
        leaves = low[at.unbind(-1)]  # the surface faces along the axis
        quads.append(torch.where(leaves[:, None], quad, quad.flip(-1)))
    return vertices, torch.cat(quads)


_RING = ((1, 1), (0, 1), (0, 0), (1, 0))  # the four cells around a grid edge, counter-clockwise


@dataclass
class Mesh:
    """`vertices` [V, 3], where each lay on the surface `before` [V, 3], `quads` [Q, 4], and `values` in 0..1 by
    channel, each [V, 1 or 3]. `moved` is how far the surface went since then, on average."""

    vertices: Tensor
    before: Tensor
    quads: Tensor
    values: dict[str, Tensor]
    moved: float = 0.0

    def pack(self) -> tuple[dict[str, Any], Callable[[], tuple[dict[str, Any], bytes]]]:
        """The fields of the message that describe the mesh, and what packs its data: see FieldShape in mini-mesh."""
        places = torch.cat([self.vertices, self.before])
        low = places.amin(0)
        size = float((places.amax(0) - low).max().clamp_min(1e-9))
        places = ((places - low) / size * 65535).round().to(torch.int32)
        colours = (255 * torch.cat(list(self.values.values()), dim=-1).clamp(0, 1)).round().to(torch.uint8)
        parts = [
            self.quads.cpu().numpy().astype("<u4"),
            places.cpu().numpy().astype("<u2"),
            colours.cpu().numpy(),
        ]

        def deflate() -> tuple[dict[str, Any], bytes]:
            packer = zlib.compressobj(level=1, wbits=-15)
            return {}, b"".join(packer.compress(part.tobytes()) for part in parts) + packer.flush()

        counts = {"vertices": len(self.vertices), "quads": len(self.quads)}
        return {
            **counts,
            "origin": low.tolist(),
            "size": size,
            "channels": list(self.values),
            "moved": self.moved,
        }, deflate


@torch.no_grad()
def surface(model: SurfaceModel, grid: Grid, eye: Tensor, last: Grid | None = None) -> Mesh | None:
    """The surface in GRID with its colours as seen from EYE [3], and where it was in the grid LAST; None where there
    is none."""
    vertices, quads = surface_nets(grid)
    if not len(quads):
        return None
    normals = grid.normals(vertices)
    view = F.normalize(vertices - eye, dim=-1)
    # The far side is not seen from EYE, but soon when the view turns: as if from a mirrored place.
    view = view - 2 * (view * normals).sum(-1, keepdim=True).clamp_min(0) * normals
    outputs = [
        _query(model, vertices[first : first + POINTS], view[first : first + POINTS])
        for first in range(0, len(vertices), POINTS)
    ]
    found = {name: torch.cat([o[name].float() for o in outputs]) for name in outputs[0]}
    gradient = found[FieldHeadNames.GRADIENT]
    move = -found[FieldHeadNames.SDF] * gradient / gradient.square().sum(-1, keepdim=True).clamp_min(1e-6)
    if isinstance(model.collider, ObjectCollider):  # where the box cuts the object, the field knows of no surface
        move[model.collider.signed_distance(vertices) > -grid.spacing] = 0
    limit = grid.spacing / 2
    vertices = vertices + move.clamp(-limit, limit)
    before, moved = vertices, 0.0
    if last is not None:
        away = (last.at(vertices[None]) - grid.at(vertices[None]))[0, :, None]
        moved = float(away.abs().mean())
        before = vertices - away.clamp(-REACH * grid.spacing, REACH * grid.spacing) * last.normals(vertices)
    return Mesh(vertices, before, quads, values_of(found), moved)


def channels(model: SurfaceModel) -> list[str]:
    """The channels that MODEL's surface has."""
    point = torch.zeros(1, 3, device=model.device)
    return list(values_of(_query(model, point, F.normalize(point + 1, dim=-1))))


def values_of(outputs: dict[Any, Tensor]) -> dict[str, Tensor]:
    """The field's OUTPUTS by channel, in 0..1."""
    values = {channel: outputs[name] for channel, name in FIELD_OUTPUTS.items() if name in outputs}
    return {**values, "normal": (values["normal"] + 1) / 2}


def _query(model: SurfaceModel, points: Tensor, directions: Tensor) -> dict[Any, Tensor]:
    """The field at POINTS [N, 3] seen along DIRECTIONS."""
    zeros = torch.zeros(len(points), 1, 1, device=points.device)
    frustums = Frustums(points[:, None], directions[:, None], starts=zeros, ends=zeros, pixel_area=zeros)
    samples = RaySamples(frustums=frustums, camera_indices=zeros.long(), deltas=zeros)
    return {name: value[:, 0] for name, value in model.field(samples).items() if isinstance(value, Tensor)}

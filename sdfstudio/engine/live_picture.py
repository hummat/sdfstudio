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

"""Pictures of the object alone, with opacity, from the field that is being trained: for mini-mesh's browser viewer.

They show what the model's own renderer shows, at a fraction of its cost: the SDF grid behind the preview's mesh
(live_shape.py) tells which rays can meet the object and where along them, so that a few samples do. The field and the
way its samples are weighed are the model's own."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from sdfstudio.cameras.rays import RayBundle
from sdfstudio.engine.live_shape import Grid, values_of
from sdfstudio.field_components.field_heads import FieldHeadNames
from sdfstudio.model_components.scene_colliders import ObjectCollider
from sdfstudio.models.base_surface_model import SurfaceModel
from sdfstudio.models.neus import NeuSModel

GLANCES = 48  # looks at the grid along every ray, to leave out the ones that miss the object
MARCHES = 256  # looks along those that may meet it: less than a cell apart, for a sword is no thicker than two
STEEPEST = 8.0  # opacity at the grid's surface rises no faster than this per cell
TAIL = 1e-3  # share of the opacity along a ray that is left out at either end
FAINT = 1 / 512  # opacity in the grid below which a ray misses the object


def sharpness(model: SurfaceModel) -> Tensor:
    """How fast opacity rises where the SDF falls, per unit of length."""
    if isinstance(model, NeuSModel):
        return model.field.deviation_network.get_variance()
    return 1 / model.field.laplace_density.get_beta()


def _span(model: SurfaceModel, grid: Grid, rays: RayBundle) -> tuple[Tensor, Tensor]:
    """Where RAYS [N] enter and leave the space of the object, each [N, 1]."""
    if isinstance(model.collider, ObjectCollider):
        rays = model.collider(rays)
        assert rays.nears is not None and rays.fars is not None
        return rays.nears, rays.fars
    size = grid.spacing * (torch.tensor(grid.sdf.shape, device=grid.sdf.device) - 1)
    slope = torch.where(rays.directions.abs() < 1e-9, 1e-9, rays.directions)
    a, b = (grid.origin - rays.origins) / slope, (grid.origin + size - rays.origins) / slope
    near = torch.minimum(a, b).amax(-1, keepdim=True).clamp_min(0.01)
    return near, torch.maximum(torch.maximum(a, b).amin(-1, keepdim=True), near)


@torch.no_grad()
def aim(model: SurfaceModel, grid: Grid, rays: RayBundle, samples: int) -> tuple[Tensor, Tensor]:
    """Which RAYS [N] can meet the object, as indices [M], and where to look along each [M, SAMPLES, 2]: the middle and
    the length of pieces that matter equally."""
    near, far = _span(model, grid, rays)
    steps = torch.linspace(0, 1, GLANCES + 1, device=near.device)
    glances = grid.at(rays.origins[:, None] + rays.directions[:, None] * (near + (far - near) * steps)[..., None])
    # Between two glances the SDF falls by no more than half the way between them.
    close = glances.amin(-1) < 0.5 * (far - near)[:, 0] / GLANCES + 2 * grid.spacing
    maybe = (close & (far > near)[:, 0]).nonzero()[:, 0]
    rays, near, far = rays[maybe], near[maybe], far[maybe]
    steps = torch.linspace(0, 1, MARCHES + 1, device=near.device)
    edges = near + (far - near) * steps  # [N, MARCHES + 1]
    sdf = grid.at(rays.origins[:, None] + rays.directions[:, None] * edges[..., None])
    # The grid knows the surface to a part of a cell: spread the samples at least that far.
    seen = torch.sigmoid(sdf * sharpness(model).clamp_max(STEEPEST / grid.spacing))
    alpha = ((seen[:, :-1] - seen[:, 1:]) / seen[:, :-1].clamp_min(1e-6)).clamp(0, 1)
    through = torch.cumprod(1 - alpha, dim=-1)
    hit = (through[:, -1] < 1 - FAINT).nonzero()[:, 0]
    # Opacity along the ray, evenly from 0 to 1: every piece holds the same share of it.
    done = torch.cat([torch.zeros_like(through[hit, :1]), 1 - through[hit]], dim=-1)
    done = done + 1e-4 * steps  # strictly rising
    done = done / done[:, -1:]
    # What little lies before the first and behind the last share would only stretch these two.
    wanted = TAIL + (1 - 2 * TAIL) * steps.new_tensor(range(samples + 1)).expand(len(hit), -1).contiguous() / samples
    after = torch.searchsorted(done.contiguous(), wanted).clamp(1, MARCHES)
    low, high = done.gather(-1, after - 1), done.gather(-1, after)
    share = ((wanted - low) / (high - low)).clamp(0, 1)
    where = edges[hit]
    edges = torch.lerp(where.gather(-1, after - 1), where.gather(-1, after), share)
    starts, ends = edges[:, :-1], edges[:, 1:]
    # NeuS takes the SDF for a straight line along a piece. Along a ray that only brushes the object it is not, and a
    # long piece would become solid.
    return maybe[hit], torch.stack([(starts + ends) / 2, (ends - starts).clamp_max(grid.spacing)], dim=-1)


@torch.no_grad()
def render(model: SurfaceModel, rays: RayBundle, places: Tensor) -> dict[str, Tensor]:
    """What RAYS [M] see of the object when sampled at PLACES [M, S, 2], as `aim` gives them: every channel [M, 1 or 3] times its
    opacity, `accumulation` [M, 1] and `depth` [M, 1], the distance along the ray times opacity."""
    centres, widths = places.split(1, dim=-1)
    # Models evaluate a sample at its start and weigh it by what lies around that point.
    samples = rays.get_ray_samples(bin_starts=centres, bin_ends=centres + widths)
    neus = isinstance(model, NeuSModel)
    outputs: dict[Any, Any] = model.field(samples, return_alphas=neus)
    if neus:
        weights = samples.get_weights_from_alphas(outputs[FieldHeadNames.ALPHA])
    else:
        weights = samples.get_weights(outputs[FieldHeadNames.DENSITY])
    seen = {channel: (weights * values).sum(-2) for channel, values in values_of(outputs).items()}
    seen["rgb"] = model.shade_surface(seen["rgb"], outputs, weights, samples, rays)
    seen["accumulation"], seen["depth"] = weights.sum(-2), (weights * centres).sum(-2)
    return {channel: value.float() for channel, value in seen.items()}

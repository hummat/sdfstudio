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
Texture utils v2 - Improved texture export with its own UV rasterizer and multi-view support.

Path A: UV rasterization in PyTorch + fast mesh I/O (trimesh) + RGB from training-camera directions
Path B: Render-and-reproject using synthetic NeRF views
"""

# pylint: disable=no-member

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import torch
import trimesh  # type: ignore
from rich.console import Console
from torch import Tensor, nn

from sdfstudio.cameras.rays import RayBundle, RaySamples
from sdfstudio.exporter.exporter_utils import Mesh
from sdfstudio.exporter.uv_unwrap import unwrap
from sdfstudio.field_components.field_heads import FieldHeadNames
from sdfstudio.model_components.ray_samplers import (
    NeuSSampler,
    ProposalNetworkSampler,
    Sampler,
    UniformSampler,
)
from sdfstudio.pipelines.base_pipeline import Pipeline

CONSOLE = Console(width=120)


# =============================================================================
# Path A: UV Rasterization + Fast I/O + Multi-direction Averaging
# =============================================================================


SUBPIXELS = 16
"""Positions per texel side that the coverage test snaps the UV vertices to, as graphics hardware does."""

RASTER_BATCH = 1 << 21
"""Texels tested or filled at once, which bounds the memory the rasterizer takes beside its result."""


def rasterize_uv(uv_coords: Tensor, faces: Tensor, texture_size: int) -> tuple[Tensor, Tensor]:
    """Which triangle covers each texel's centre in the UV atlas, and where in it.

    Texel (row, column) has its centre at UV ((column + 0.5) / size, (row + 0.5) / size). A triangle covers it when
    the centre lies inside the triangle with its vertices snapped to 1/SUBPIXELS of a texel. A centre on an edge
    belongs to the triangle that this is a top or left edge of, so of two triangles that share an edge exactly one
    takes it. Where triangles overlap, the lowest face index wins.

    Args:
        uv_coords: UV coordinates per vertex (num_verts, 2) in [0, 1]
        faces: Face indices (num_faces, 3)
        texture_size: Output texture resolution (square)

    Returns:
        triangle_ids: (H, W) tensor of triangle indices (-1 for empty texels)
        bary_coords: (H, W, 3) barycentric weights of the face's vertices at the texel centre, from the unsnapped
            vertices and clamped to the triangle; zero for empty texels
    """
    size, num_faces = texture_size, faces.shape[0]
    corners = uv_coords[faces].double() * size  # (F, 3, 2) in texels
    snapped = torch.round(corners * SUBPIXELS).long()
    first_edge, second_edge = snapped[:, 1] - snapped[:, 0], snapped[:, 2] - snapped[:, 0]
    area = first_edge[:, 0] * second_edge[:, 1] - first_edge[:, 1] * second_edge[:, 0]
    # counter-clockwise for the test, whatever a chart's winding
    snapped = torch.where((area < 0)[:, None, None], snapped[:, [0, 2, 1]], snapped)
    edges = snapped.roll(-1, dims=1) - snapped  # (F, 3, 2)
    top_left = (edges[..., 1] < 0) | ((edges[..., 1] == 0) & (edges[..., 0] < 0))
    least = (~top_left).long()  # the edge function a centre needs: 0 on a top or left edge, else 1

    # the texels whose centres lie in each triangle's bounding box
    half = SUBPIXELS // 2
    low = ((snapped.amin(dim=1) + half - 1) // SUBPIXELS).clamp(0, size)
    high = ((snapped.amax(dim=1) - half) // SUBPIXELS).clamp(-1, size - 1)
    width = (high - low + 1).clamp_min(0)
    counts = width[:, 0] * width[:, 1] * (area != 0)
    ends = counts.cumsum(0)

    ids = torch.full((size * size,), num_faces, dtype=torch.long, device=faces.device)
    start = 0
    while start < num_faces:
        done = int(ends[start - 1]) if start else 0
        # as many whole triangles as the batch holds, at least one
        stop = max(start + 1, int(torch.searchsorted(ends, done + RASTER_BATCH, right=True)))
        batch = counts[start:stop]
        face = torch.arange(start, stop, device=faces.device).repeat_interleave(batch)
        index = torch.arange(face.shape[0], device=faces.device)
        index -= (ends[start:stop] - batch - done).repeat_interleave(batch)
        column = low[face, 0] + index % width[face, 0]
        row = low[face, 1] + index // width[face, 0]
        offset = torch.stack([column, row], dim=-1)[:, None] * SUBPIXELS + half - snapped[face]
        edge = edges[face]
        inside = (edge[..., 0] * offset[..., 1] - edge[..., 1] * offset[..., 0] >= least[face]).all(dim=-1)
        ids.scatter_reduce_(0, (row * size + column)[inside], face[inside], reduce="amin")
        start = stop

    covered = (ids < num_faces).nonzero().squeeze(1)
    ids[ids == num_faces] = -1
    bary = torch.zeros((size * size, 3), dtype=torch.float32, device=faces.device)
    for texels in covered.split(RASTER_BATCH):
        centre = torch.stack([texels % size, texels // size], dim=-1).double() + 0.5
        to_corner = corners[ids[texels]] - centre[:, None]  # (N, 3, 2)
        following, last = to_corner.roll(-1, dims=1), to_corner.roll(-2, dims=1)
        weights = following[..., 0] * last[..., 1] - following[..., 1] * last[..., 0]
        total = weights.sum(dim=-1, keepdim=True)
        weights = (weights / torch.where(total == 0, torch.ones_like(total), total))[:, :2].clamp(0, 1)
        weights /= weights.sum(dim=-1, keepdim=True).clamp_min(1)
        bary[texels] = torch.cat([weights, 1 - weights.sum(dim=-1, keepdim=True)], dim=-1).float()

    return ids.view(size, size), bary.view(size, size, 3)


def interpolate_uv(values: Tensor, faces: Tensor, triangle_ids: Tensor, bary_coords: Tensor) -> Tensor:
    """The vertex VALUES (V, C) at every texel, interpolated over its triangle; zero where there is none."""
    out = values.new_zeros((triangle_ids.numel(), values.shape[1]))
    ids = triangle_ids.flatten()
    weights = bary_coords.reshape(-1, 3)
    for texels in (ids >= 0).nonzero().squeeze(1).split(RASTER_BATCH):
        out[texels] = (values[faces[ids[texels]]] * weights[texels, :, None]).sum(dim=1)
    return out.view(*triangle_ids.shape, values.shape[1])


def pad_textures_nearest(
    textures: dict[str, Tensor],
    valid_mask: Tensor,
    pad_px: int = 32,
) -> dict[str, Tensor]:
    """Pad texture charts by propagating colors outward from valid pixels.

    This avoids black seams from rasterization gaps and prevents mipmap/bilinear
    bleeding from undefined atlas regions, without querying the NeRF outside the
    rasterized triangles.

    Note:
      - This is seam dilation, not atlas-background filling. Large empty regions
        are expected for typical unwraps, and should remain uncolored.
    """
    if pad_px <= 0:
        return textures

    if valid_mask.dtype != torch.bool:
        valid_mask = valid_mask.bool()

    # Nothing to do if already full coverage
    if bool(valid_mask.all()):
        return textures

    def shift_hw(x: Tensor, dy: int, dx: int) -> Tensor:
        h, w = x.shape[:2]
        out = torch.zeros_like(x)

        src_y0 = max(0, -dy)
        src_y1 = h - max(0, dy)
        src_x0 = max(0, -dx)
        src_x1 = w - max(0, dx)

        dst_y0 = max(0, dy)
        dst_y1 = h - max(0, -dy)
        dst_x0 = max(0, dx)
        dst_x1 = w - max(0, -dx)

        out[dst_y0:dst_y1, dst_x0:dst_x1] = x[src_y0:src_y1, src_x0:src_x1]
        return out

    neighbors = (
        (0, 1),
        (0, -1),
        (1, 0),
        (-1, 0),
        (1, 1),
        (1, -1),
        (-1, 1),
        (-1, -1),
    )

    padded: dict[str, Tensor] = {}
    for name, tex in textures.items():
        padded[name] = tex

    valid = valid_mask.clone()
    for _ in range(pad_px):
        if bool(valid.all()):
            break

        filled_any = False
        inv = ~valid

        for dy, dx in neighbors:
            neigh_valid = shift_hw(valid, dy, dx)
            fill = inv & neigh_valid
            if not bool(fill.any()):
                continue

            for name, tex in padded.items():
                if tex.ndim != 3:
                    continue
                neigh_tex = shift_hw(tex, dy, dx)
                padded[name] = torch.where(fill.unsqueeze(-1), neigh_tex, tex)

            valid = valid | fill
            filled_any = True
            inv = ~valid

        if not filled_any:
            break

    return padded


def select_camera_directions(
    points: Tensor, normals: Tensor, camera_centres: Tensor, num_cameras: int, chunk: int = 65536
) -> tuple[Tensor, Tensor]:
    """Viewing directions of the NUM_CAMERAS cameras that face each surface point most directly.

    Returns unit directions from each chosen camera toward its point (N, K, 3) and the cosine between the
    point's normal and the direction back to that camera (N, K); a cosine <= 0 means the camera does not
    see the point's front side. Points go in chunks to bound the (chunk, cameras, 3) buffer.
    """
    k = min(num_cameras, camera_centres.shape[0])
    directions, cosines = [], []
    for start in range(0, points.shape[0], chunk):
        to_camera = torch.nn.functional.normalize(camera_centres[None] - points[start : start + chunk, None], dim=-1)
        cosine, index = (to_camera * normals[start : start + chunk, None]).sum(-1).topk(k, dim=1)
        directions.append(-torch.gather(to_camera, 1, index[..., None].expand(-1, -1, 3)))
        cosines.append(cosine)
    return torch.cat(directions), torch.cat(cosines)


def unwrap_mesh_with_xatlas_v2(
    vertices: Tensor,
    faces: Tensor,
    vertex_normals: Tensor,
    texture_size: int = 1024,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Unwrap mesh using xatlas and rasterize to get per-pixel 3D positions/normals.

    Args:
        vertices: Mesh vertices (V, 3)
        faces: Mesh faces (F, 3)
        vertex_normals: Vertex normals (V, 3)
        texture_size: Texture resolution

    Returns:
        uv_coords: UV coordinates per UV vertex; UV vertices are the mesh's, split at chart seams (V_uv, 2)
        uv_faces: Faces indexing the UV vertices (F, 3)
        vertex_of_uv: The mesh vertex each UV vertex comes from (V_uv,)
        origins: Per-pixel 3D positions (H, W, 3)
        normals: Per-pixel normals (H, W, 3)
        tangents: Per-pixel tangent vectors (H, W, 3)
        tangent_sign: Per-pixel handedness sign (H, W, 1), where bitangent = sign * cross(normal, tangent)
        valid_mask: Per-pixel validity mask (H, W)
    """
    device = vertices.device

    # Run xatlas UV unwrapping
    CONSOLE.print("Running xatlas UV unwrapping...")
    vertices_np = vertices.cpu().numpy()
    faces_np = faces.cpu().numpy()
    normals_np = vertex_normals.cpu().numpy()

    vmapping, indices, uvs = unwrap(vertices_np, faces_np, normals_np, texture_size)

    # uvs: (num_new_verts, 2), indices: (F, 3) indexing into uvs
    uv_coords = torch.from_numpy(uvs.astype(np.float32)).to(device)
    uv_faces = torch.from_numpy(indices.astype(np.int64)).to(device)

    # Map UV vertices back to the original mesh vertex indices.
    #
    # xatlas creates seam-split UV vertices and can reorder triangle corners. Since we
    # rasterize in UV space, barycentric weights are with respect to that UV-corner
    # order. Using vmapping keeps UV rasterization -> 3D interpolation aligned, which
    # avoids corner swaps / wrong surface points.
    vmapping_t = torch.from_numpy(vmapping.astype(np.int64)).to(device)  # (num_new_verts,)

    CONSOLE.print(f"[green]UV unwrapping complete: {len(uvs)} UV vertices")

    # Rasterize UV space
    CONSOLE.print(f"Rasterizing UV space ({texture_size}x{texture_size})...")

    triangle_ids, bary_coords = rasterize_uv(uv_coords, uv_faces, texture_size)

    # Valid mask: pixels that belong to a triangle (atlas background stays invalid)
    valid_mask = triangle_ids >= 0

    def safe_normalize(x: Tensor, eps: float = 1e-8) -> Tensor:
        return x / (x.norm(dim=-1, keepdim=True) + eps)

    def fallback_tangent_from_normal(n: Tensor) -> Tensor:
        up = torch.tensor([0.0, 0.0, 1.0], device=n.device, dtype=n.dtype)
        alt = torch.tensor([0.0, 1.0, 0.0], device=n.device, dtype=n.dtype)
        parallel_mask = torch.abs(n[..., 2]) > 0.99
        a = torch.where(parallel_mask.unsqueeze(-1), alt, up)
        t = torch.cross(a.expand_as(n), n, dim=-1)
        return safe_normalize(t)

    def compute_face_tangent_bitangent(pos_f: Tensor, uv_f: Tensor) -> tuple[Tensor, Tensor]:
        p0, p1, p2 = pos_f[:, 0], pos_f[:, 1], pos_f[:, 2]
        w0, w1, w2 = uv_f[:, 0], uv_f[:, 1], uv_f[:, 2]
        dp1 = p1 - p0
        dp2 = p2 - p0
        duv1 = w1 - w0
        duv2 = w2 - w0
        denom = duv1[:, 0] * duv2[:, 1] - duv1[:, 1] * duv2[:, 0]
        r = torch.where(denom.abs() > 1e-12, 1.0 / denom, torch.zeros_like(denom))
        r = r.unsqueeze(-1)
        t = (dp1 * duv2[:, 1:2] - dp2 * duv1[:, 1:2]) * r
        b = (-dp1 * duv2[:, 0:1] + dp2 * duv1[:, 0:1]) * r
        return t, b

    pos_uv = vertices[vmapping_t]  # (V_uv, 3)
    nrm_uv = vertex_normals[vmapping_t]  # (V_uv, 3)

    origins = interpolate_uv(pos_uv, uv_faces, triangle_ids, bary_coords)
    normals = torch.nn.functional.normalize(interpolate_uv(nrm_uv, uv_faces, triangle_ids, bary_coords), dim=-1)

    # Tangent frame on the UV vertex domain, then interpolate to pixels.
    face_t, face_b = compute_face_tangent_bitangent(pos_uv[uv_faces], uv_coords[uv_faces])

    V_uv = uv_coords.shape[0]
    idx_flat = uv_faces.reshape(-1)
    t_sum = torch.zeros((V_uv, 3), device=device, dtype=pos_uv.dtype)
    b_sum = torch.zeros((V_uv, 3), device=device, dtype=pos_uv.dtype)
    t_sum.index_add_(0, idx_flat, face_t.repeat_interleave(3, dim=0))
    b_sum.index_add_(0, idx_flat, face_b.repeat_interleave(3, dim=0))

    # Orthonormalize tangents against UV-domain normals.
    t_ortho = t_sum - nrm_uv * (t_sum * nrm_uv).sum(dim=-1, keepdim=True)
    t_fallback = fallback_tangent_from_normal(nrm_uv)
    use_fallback = t_ortho.norm(dim=-1, keepdim=True) < 1e-6
    t_ortho = torch.where(use_fallback, t_fallback, t_ortho)
    t_ortho = safe_normalize(t_ortho)

    # Handedness sign so that bitangent = sign * cross(n, t).
    c = torch.cross(nrm_uv, t_ortho, dim=-1)
    s = torch.sign((c * b_sum).sum(dim=-1, keepdim=True))
    s = torch.where(s == 0, torch.ones_like(s), s)

    tangents = interpolate_uv(t_ortho, uv_faces, triangle_ids, bary_coords)
    tangents = tangents - normals * (tangents * normals).sum(dim=-1, keepdim=True)
    tangents = safe_normalize(tangents)
    tangent_sign = torch.sign(interpolate_uv(s, uv_faces, triangle_ids, bary_coords))
    tangent_sign = torch.where(tangent_sign == 0, torch.ones_like(tangent_sign), tangent_sign)

    CONSOLE.print("[green]Rasterization complete")

    return uv_coords, uv_faces, vmapping_t, origins, normals, tangents, tangent_sign, valid_mask


BAKE_SAMPLES = 32
"""Samples on each of the bake's rays. On a real scan at 5,000 steps, the softest surfaces the bake meets, maps from
32 samples differ from the camera rays' sampling by 0.3 to 0.7 of 255 on average; 16 samples differ by up to 1.6."""

MIN_OPACITY = 0.1
"""Least opacity a bake ray gathers for its colour and material to be taken as the surface's. Below it the ray all but
misses, and the texel keeps the render with the background behind it."""


class _EvenSampler(Sampler):
    """Stands in for a surface model's ray sampler during the bake: evenly spaced samples, without the SDF or
    proposal network passes that look for the surface."""

    def __init__(self, proposal: bool) -> None:
        super().__init__(num_samples=BAKE_SAMPLES)
        self.uniform = UniformSampler(train_stratified=False)
        self.proposal = proposal

    def generate_ray_samples(self, ray_bundle: Optional[RayBundle] = None, **_):
        samples = self.uniform(ray_bundle, num_samples=self.num_samples)
        # a proposal sampler also returns its networks' weights and samples, of which there are none here
        return (samples, [], []) if self.proposal else samples


@contextmanager
def _short_ray_sampling(model) -> Iterator[None]:
    """Sample the bake's rays evenly in the NeuS and proposal-network models; other models keep their sampler.

    A camera ray has to find the surface somewhere in the scene. A bake ray is a short segment across it, so
    BAKE_SAMPLES even samples resolve it. The chunk grows by the samples saved, which keeps the memory a chunk
    takes. The collider is off meanwhile: the rays bring their own ends, which a sphere collider would replace.
    """
    # neus-facto is a NeuS model too and keeps the NeuS sampler unused, so its proposal sampler comes first
    if isinstance(getattr(model, "proposal_sampler", None), ProposalNetworkSampler):
        name, camera_samples = "proposal_sampler", model.config.num_neus_samples_per_ray
    elif isinstance(getattr(model, "sampler", None), NeuSSampler):
        name, camera_samples = "sampler", model.config.num_samples + model.config.num_samples_importance
    else:
        yield
        return
    sampler, collider, chunk = getattr(model, name), model.collider, model.config.eval_num_rays_per_chunk
    setattr(model, name, _EvenSampler(proposal=name == "proposal_sampler"))
    model.collider = None
    model.config.eval_num_rays_per_chunk = chunk * max(1, camera_samples // BAKE_SAMPLES)
    try:
        yield
    finally:
        setattr(model, name, sampler)
        model.collider = collider
        model.config.eval_num_rays_per_chunk = chunk


class _EmptyField(nn.Module):
    """Stands in for a surface model's background network during the bake: nothing anywhere. A model that merges
    its background into the object's samples then still leaves those outside the foreground sphere empty, as in
    training, where the SDF's opacity and colour never counted there."""

    def forward(self, ray_samples: RaySamples) -> dict:
        empty = torch.zeros_like(ray_samples.frustums.starts)
        return {FieldHeadNames.DENSITY: empty, FieldHeadNames.RGB: empty.expand(*empty.shape[:-1], 3)}


@contextmanager
def _surface_only(model) -> Iterator[None]:
    """A surface model renders its object alone: an empty field behind it and no background colour, so a ray's
    colour and material are the sums over the surface's samples, which divided by the ray's opacity are the
    surface's own. It also saves the background network's passes."""
    # without a background model the attribute is a dummy parameter, not a module
    background = getattr(model, "field_background", None)
    renderer = getattr(model, "renderer_rgb", None)
    if isinstance(background, nn.Module):
        model.field_background = _EmptyField()
    if renderer is not None:
        colour, renderer.background_color = renderer.background_color, torch.zeros(3)
    try:
        yield
    finally:
        if isinstance(background, nn.Module):
            model.field_background = background
        if renderer is not None:
            renderer.background_color = colour


def query_nerf_textures(
    pipeline: Pipeline,
    origins: Tensor,
    normals: Tensor,
    valid_mask: Tensor,
    camera_centres: Tensor,
    num_cameras: int = 3,
    ray_length: float = 0.1,
    camera_index: int = 0,
    normal_fd_step: Optional[float] = None,
) -> dict[str, Tensor]:
    """Query NeRF to extract all texture maps (RGB, normals, PBR).

    RGB is the radiance seen from the training cameras: the cosine-weighted mean over the NUM_CAMERAS cameras
    that face each texel most directly. The colour network only learned the directions the cameras covered;
    an orbit above the object never sees its vertical sides head-on, so the radiance along the surface normal
    is arbitrary there, often near black. Texels no camera faces, and all texels when NUM_CAMERAS is 0, keep
    the radiance along the normal.
    Normals and material properties (diffuse, specular, roughness, metallic) come from that single query
    along the normal.
    With NORMAL_FD_STEP the normal comes from a second query along the normal in which the SDF
    gradient is a central difference over that step (field units) instead of the analytic gradient, which
    follows the hash grid's high-frequency bumps; the colour network takes the gradient as input, so the
    colours keep the analytic query.

    Args:
        pipeline: NeRF pipeline
        origins: Surface positions (H, W, 3)
        normals: Surface normals (H, W, 3)
        valid_mask: Valid pixel mask (H, W)
        camera_centres: Training camera centres in the mesh frame (C, 3)
        num_cameras: Cameras averaged per texel for RGB
        ray_length: Length of rays to cast
        camera_index: Camera index used for appearance embeddings, if the model uses them.
        normal_fd_step: Finite-difference step for the normal map in field units; None keeps the analytic gradient.

    Returns:
        Dict with texture maps. Always contains "rgb". May also contain
        "normal", "diffuse", "specular", "roughness", "metallic" if available.
        All tensors are (H, W, 3) or (H, W, 1) depending on channels.
    """
    device = pipeline.device
    H, W = origins.shape[:2]

    # Work only on valid texels to avoid allocating (H*W*num_cameras) buffers.
    if valid_mask.dtype != torch.bool:
        valid_mask = valid_mask.bool()
    flat_surface_origins = origins[valid_mask].reshape(-1, 3).to(device)  # (N, 3)
    flat_surface_normals = normals[valid_mask].reshape(-1, 3).to(device)  # (N, 3)

    N = flat_surface_origins.shape[0]
    if N == 0:
        return {"rgb": torch.zeros(H, W, 3, device=device)}

    material_keys = ("normal", "diffuse", "specular", "roughness", "metallic")

    def trace(origins: Tensor, directions: Tensor, keys: tuple[str, ...]) -> dict[str, Tensor]:
        # Rays start half a ray length outside the surface; a (1, M) "image" the model chunks internally.
        count = len(origins)
        ray_bundle = RayBundle(
            origins=(origins - 0.5 * ray_length * directions).unsqueeze(0),
            directions=directions.unsqueeze(0),
            pixel_area=torch.ones(1, count, 1, device=device),
            camera_indices=torch.full((1, count, 1), int(camera_index), device=device, dtype=torch.long),
            directions_norm=torch.ones(1, count, 1, device=device),
            nears=torch.zeros(1, count, 1, device=device),
            fars=torch.full((1, count, 1), ray_length, device=device),
        )
        outputs = pipeline.model.get_outputs_for_camera_ray_bundle(ray_bundle, progress=True, keys=keys)
        return {key: value.reshape(count, -1).to(device) for key, value in outputs.items()}

    def render(directions: Tensor, keys: tuple[str, ...]) -> dict[str, Tensor]:
        """The surface's own colour and material along the rays; normals as the model composites them."""
        divided = tuple(key for key in keys if key != "normal")
        with _surface_only(pipeline.model):
            outputs = trace(flat_surface_origins, directions, (*keys, "accumulation") if divided else keys)
        if not divided:
            return outputs
        # A soft surface lets part of the ray through, which would darken the sums by the opacity it lacks.
        opacity = outputs.pop("accumulation")
        for key in divided:
            if key in outputs:
                outputs[key] = outputs[key] / opacity.clamp_min(MIN_OPACITY)
        thin = opacity[:, 0] < MIN_OPACITY
        CONSOLE.print(
            f"Opacity of the rays: mean {opacity.mean():.3f}, below 0.98 for "
            f"{(opacity < 0.98).float().mean():.1%}, below {MIN_OPACITY} for {int(thin.sum())}"
        )
        if thin.any():
            behind = trace(flat_surface_origins[thin], directions[thin], divided)
            for key in divided:
                if key in outputs:
                    outputs[key][thin] = behind[key]
        return outputs

    with torch.no_grad(), _short_ray_sampling(pipeline.model):
        CONSOLE.print(f"Querying NeRF along the normal: {N} valid texels")
        outputs = render(-flat_surface_normals, ("rgb", *material_keys))
        rgb = outputs["rgb"]
        other_outputs = {key: outputs[key] for key in material_keys if key in outputs}
        if normal_fd_step is not None and "normal" in other_outputs:
            field = pipeline.model.field
            analytic, delta = field.config.use_numerical_gradients, field.numerical_gradients_delta
            field.config.use_numerical_gradients = True
            field.set_numerical_gradients_delta(normal_fd_step)
            CONSOLE.print(f"Querying finite-difference normals along the normal, step {normal_fd_step:.5f}")
            other_outputs["normal"] = render(-flat_surface_normals, ("normal",))["normal"]
            field.config.use_numerical_gradients = analytic
            field.set_numerical_gradients_delta(delta)
        if "normal" in other_outputs:
            # a ray wholly outside the foreground sphere gathers no normal at all: the mesh's own then
            normal = other_outputs["normal"]
            other_outputs["normal"] = torch.where(normal.norm(dim=-1, keepdim=True) == 0, flat_surface_normals, normal)

        if num_cameras > 0:
            directions, cosines = select_camera_directions(
                flat_surface_origins, flat_surface_normals, camera_centres.to(device), num_cameras
            )
            weights = cosines.clamp_min(0.0)
            weighted_rgb = torch.zeros_like(rgb)
            for k in range(directions.shape[1]):
                CONSOLE.print(f"[cyan]Rendering from the camera ranked {k + 1}/{directions.shape[1]} per texel")
                seen_rgb = render(directions[:, k], ("rgb",))["rgb"]
                weighted_rgb += weights[:, k : k + 1] * seen_rgb
            total_weight = weights.sum(dim=1, keepdim=True)
            seen = total_weight[:, 0] > 0
            rgb[seen] = weighted_rgb[seen] / total_weight[seen]
            CONSOLE.print(f"RGB from cameras for {int(seen.sum())}/{N} texels, along the normal for the rest")

    result = {"rgb": torch.zeros(H, W, 3, device=device)}
    result["rgb"][valid_mask] = rgb
    for key, value in other_outputs.items():
        tex = torch.zeros(H, W, value.shape[-1], device=device)
        tex[valid_mask] = value.to(device)
        result[key] = tex

    return result


def write_textured_mesh_fast(
    vertices: Tensor,
    faces: Tensor,
    vertex_normals: Tensor,
    uvs: Tensor,
    texture_image: np.ndarray,
    normal_image: Optional[np.ndarray],
    orm_image: Optional[np.ndarray],
    output_dir: Path,
    mesh_name: str = "mesh",
    *,
    flip_v: bool = True,
) -> None:
    """Write textured mesh (OBJ+MTL + GLB).

    Args:
        vertices: Mesh vertices, split at the UV seams (V, 3)
        faces: Mesh faces (F, 3)
        vertex_normals: Vertex normals (V, 3)
        uvs: UV coordinates per vertex (V, 2)
        texture_image: Texture image (H, W, 3) as numpy array [0, 1]
        normal_image: Optional tangent-space normal map image (H, W, 3) as numpy array [0, 1].
        orm_image: Optional ORM texture image (H, W, 3) as numpy array [0, 1].

            Convention for glTF metal-rough workflows:
            - Occlusion (R), Roughness (G), Metallic (B)
            The factors are 1 so the texture values apply as stored; models without a metallic output
            write B = 0 (dielectric).
        output_dir: Output directory
        mesh_name: Base name for output files
        flip_v: Whether to flip V when exporting OBJ/GLB.

            This is intentionally explicit because different UV sources used by
            this file have different V conventions relative to how viewers sample
            textures:
            - xatlas unwrap + image-space textures: typically needs V flip for OBJ.
            - Open3D uvatlas + project_images_to_albedo: already correct for OBJ;
              flipping V breaks mapping (islands land on wrong parts).
    """
    import PIL.Image

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    verts_np = vertices.cpu().numpy()
    faces_np = faces.cpu().numpy()
    normals_np = vertex_normals.cpu().numpy()
    uvs_np = uvs.cpu().numpy().copy()

    if flip_v:
        # OBJ importers usually interpret V as increasing upward; when the texture
        # was generated in image space, we flip to keep sampling consistent.
        uvs_np[:, 1] = 1.0 - uvs_np[:, 1]

    # Export OBJ + MTL ourselves.
    #
    # Trimesh's OBJ exporter tends to emit an extra `material_0.png` next to the OBJ,
    # duplicating `texture.png` and confusing downstream tooling. We want a single
    # canonical filename: `texture.png`.
    obj_path = output_dir / f"{mesh_name}.obj"
    mtl_path = output_dir / f"{mesh_name}.mtl"

    # MTL assumes texture.png already exists in output_dir.
    mtl_lines = [
        "newmtl material_0",
        "Ka 0 0 0",
        "Kd 1 1 1",
        "Ks 0 0 0",
        "d 1.0",
        "illum 1",
        "map_Kd texture.png",
    ]
    if normal_image is not None:
        # Best-effort normal map hint for DCC tools; MTL support varies.
        mtl_lines.append("map_Bump normal.png")
    mtl_lines.append("")
    mtl_path.write_text("\n".join(mtl_lines) + "\n")

    with obj_path.open("w") as f:
        f.write(f"mtllib {mtl_path.name}\no {mesh_name}\n")
        np.savetxt(f, verts_np, fmt="v %.6f %.6f %.6f")
        np.savetxt(f, uvs_np, fmt="vt %.6f %.6f")
        np.savetxt(f, normals_np, fmt="vn %.6f %.6f %.6f")
        f.write("usemtl material_0\n")
        # One index, counted from 1, serves v, vt and vn.
        np.savetxt(f, np.repeat(faces_np + 1, 3, axis=1), fmt="f %d/%d/%d %d/%d/%d %d/%d/%d")

    # Also export GLB for convenience
    texture_uint8 = (np.clip(texture_image, 0, 1) * 255).astype(np.uint8)
    texture_pil = PIL.Image.fromarray(texture_uint8)
    normal_pil = None
    if normal_image is not None:
        normal_uint8 = (np.clip(normal_image, 0, 1) * 255).astype(np.uint8)
        normal_pil = PIL.Image.fromarray(normal_uint8)
    material = None
    pbr_material_cls = getattr(trimesh.visual.material, "PBRMaterial", None)  # type: ignore[attr-defined]
    if pbr_material_cls is not None:
        try:
            material = pbr_material_cls()  # type: ignore[call-arg]
            # Best-effort attribute wiring; trimesh versions differ in API surface.
            if hasattr(material, "baseColorTexture"):
                material.baseColorTexture = texture_pil
            if hasattr(material, "baseColorFactor"):
                material.baseColorFactor = [1.0, 1.0, 1.0, 1.0]
            if normal_pil is not None and hasattr(material, "normalTexture"):
                material.normalTexture = normal_pil
            if orm_image is not None:
                orm_uint8 = (np.clip(orm_image, 0, 1) * 255).astype(np.uint8)
                orm_pil = PIL.Image.fromarray(orm_uint8)
                if hasattr(material, "metallicRoughnessTexture"):
                    material.metallicRoughnessTexture = orm_pil
                # Standard ORM packing is often represented as a single image used for both
                # occlusionTexture (R) and metallicRoughnessTexture (G/B). If AO is not
                # available, exporters typically set occlusion=1 everywhere.
                if hasattr(material, "occlusionTexture"):
                    material.occlusionTexture = orm_pil
                # The texture carries metallic (B) and roughness (G); unit factors apply them as stored.
                if hasattr(material, "metallicFactor"):
                    material.metallicFactor = 1.0
                if hasattr(material, "roughnessFactor"):
                    material.roughnessFactor = 1.0
        except Exception:  # pylint: disable=broad-exception-caught
            material = None

    # Set dielectric defaults when no ORM texture is provided. PBRMaterial defaults
    # metallicFactor to 1.0 which makes non-PBR exports look wrong in viewers.
    if material is not None and orm_image is None:
        if hasattr(material, "metallicFactor"):
            material.metallicFactor = 0.0
        if hasattr(material, "roughnessFactor"):
            material.roughnessFactor = 1.0

    if material is None:
        material = trimesh.visual.material.SimpleMaterial(  # type: ignore
            image=texture_pil,
            diffuse=[255, 255, 255, 255],
        )
    visuals = trimesh.visual.TextureVisuals(  # type: ignore
        uv=uvs_np,
        material=material,
    )
    mesh_tm = trimesh.Trimesh(
        vertices=verts_np,
        faces=faces_np,
        vertex_normals=normals_np,
        visual=visuals,
        process=False,  # Don't merge vertices
    )
    glb_path = output_dir / f"{mesh_name}.glb"
    mesh_tm.export(glb_path, file_type="glb")


def export_textured_mesh_v2(
    mesh: Mesh,
    pipeline: Pipeline,
    output_dir: Path,
    texture_size: int = 2048,
    num_cameras: int = 3,
    pad_px: int = 32,
    camera_index: int = 0,
    normal_map_convention: Literal["opengl", "directx"] = "opengl",
    normal_fd_step: Optional[float] = None,
) -> None:
    """Export textured mesh using improved pipeline.

    Args:
        mesh: Input mesh
        pipeline: Trained NeRF/SDF pipeline
        output_dir: Output directory
        texture_size: Texture resolution
        num_cameras: Training cameras averaged per texel for RGB; unused for `appearance == "pbr"` fields,
            whose base colour is the field's "diffuse" output, so their rgb.png is the shaded colour along the normal.
        pad_px: Number of pixels to dilate charts outward to avoid seam bleeding
        camera_index: Camera index used for appearance embeddings, if the model uses them.
        normal_fd_step: Bake the normal map from central differences of the SDF over this fraction of the mesh's
            bounding-box diagonal instead of its analytic gradient; None keeps the analytic gradient. A mesh whose
            edges are on average shorter than two steps gets no normal map.
    """
    device = pipeline.device
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Remove legacy duplicate artifacts if present (from older exporters / trimesh OBJ export).
    for legacy_name in ("material_0.png", "material_0.mtl"):
        legacy_path = output_dir / legacy_name
        if legacy_path.exists():
            legacy_path.unlink()

    vertices = mesh.vertices.to(device)
    faces = mesh.faces.to(device)
    vertex_normals = mesh.normals.to(device)

    CONSOLE.print(f"[bold]Texturing mesh: {len(vertices)} vertices, {len(faces)} faces")

    # Step 1: UV unwrap and rasterize
    uv_coords, uv_faces, vertex_of_uv, origins, normals, tangents, tangent_sign, valid_mask = (
        unwrap_mesh_with_xatlas_v2(
            vertices,
            faces,
            vertex_normals,
            texture_size=texture_size,
        )
    )
    # Helpful debug signal: many unwraps have low coverage because the atlas is
    # sparse by design. This is not the same thing as rasterization "gaps".
    coverage = float(valid_mask.float().mean().item() * 100.0)
    CONSOLE.print(f"UV atlas coverage: {coverage:.1f}%")

    # Step 2: Compute ray length from mesh scale. It must cross the whole soft surface, however fine the triangles are:
    # rays of 0.2% of the diagonal gathered a third of a real scan's opacity, which baked its colours three times too
    # dark. 1.25% is what a mesh of 50,000 faces gives.
    face_verts = vertices[vertex_of_uv[uv_faces]]
    edge_lengths = torch.norm(face_verts[:, 1] - face_verts[:, 0], dim=-1)
    edge_length = edge_lengths.mean().item()
    diagonal = torch.linalg.norm(vertices.max(dim=0).values - vertices.min(dim=0).values).item()
    ray_length = max(2.0 * edge_length, 0.0125 * diagonal)
    CONSOLE.print(f"Ray length: {ray_length:.4f}")
    # A PBR colour head separates base colour from lighting; the camera-direction RGB bake would only feed the
    # rgb.png debug map, so skip its extra renders.
    if getattr(pipeline.model.field.config, "appearance", "radiance") == "pbr":
        CONSOLE.print("PBR appearance: base colour from the field's diffuse output, metallic into ORM blue")
        num_cameras = 0
    if normal_fd_step is not None:
        normal_fd_step *= diagonal
    # Central differences span two steps. Where that is longer than an edge, they are blurrier than the mesh's own
    # normals, and a map of them would hide relief the mesh has.
    normal_map = normal_fd_step is None or 2 * normal_fd_step < edge_length
    if not normal_map:
        CONSOLE.print("No normal map: the triangles are finer than its step, so the mesh carries the detail itself")
        (output_dir / "normal.png").unlink(missing_ok=True)

    # Step 3: Query NeRF: RGB from the training cameras' directions, normals/PBR from one query along the normal
    camera_centres = pipeline.datamanager.train_dataset.cameras.camera_to_worlds[:, :3, 3]
    textures = query_nerf_textures(
        pipeline,
        origins,
        normals,
        valid_mask,
        camera_centres,
        num_cameras=num_cameras,
        ray_length=ray_length,
        camera_index=camera_index,
        normal_fd_step=normal_fd_step,
    )

    # Step 3.5: Seam dilation to avoid seam bleeding / raster gaps without querying outside triangles.
    textures = pad_textures_nearest(textures, valid_mask, pad_px=pad_px)

    # Pad the geometric basis too so derived maps don't show atlas-edge seams.
    basis = pad_textures_nearest(
        {"normal_geom": normals, "tangent": tangents, "tangent_sign": tangent_sign},
        valid_mask,
        pad_px=pad_px,
    )
    normals_padded = basis["normal_geom"]
    tangents_padded = basis["tangent"]
    tangent_sign_padded = basis["tangent_sign"]

    # Step 4: Save all texture maps (canonical names for DCC tools)
    import mediapy as media  # type: ignore

    saved_textures: list[Path] = []

    def srgb_to_linear(x: np.ndarray) -> np.ndarray:
        x = np.clip(x, 0.0, 1.0).astype(np.float32)
        a = 0.055
        return np.where(x <= 0.04045, x / 12.92, ((x + a) / (1.0 + a)) ** 2.4)

    # Prefer diffuse (view-independent) as basecolor when available; otherwise fall back to rgb.
    basecolor = textures["diffuse"] if "diffuse" in textures else textures["rgb"]
    basecolor_img = basecolor.cpu().numpy().clip(0.0, 1.0)
    media.write_image(str(output_dir / "basecolor.png"), basecolor_img)
    # Keep `texture.png` as the canonical filename used by OBJ/MTL wiring.
    media.write_image(str(output_dir / "texture.png"), basecolor_img)
    saved_textures.extend([output_dir / "basecolor.png", output_dir / "texture.png"])
    # Optional linearized basecolor for downstream fitting/refinement.
    basecolor_linear = srgb_to_linear(basecolor_img)
    np.save(output_dir / "basecolor_linear.npy", basecolor_linear)
    saved_textures.append(output_dir / "basecolor_linear.npy")

    # Save raw model rgb if we used diffuse as basecolor (useful for debugging view-dependent bake-in).
    if "diffuse" in textures:
        rgb_img = textures["rgb"].cpu().numpy().clip(0.0, 1.0)
        media.write_image(str(output_dir / "rgb.png"), rgb_img)
        saved_textures.append(output_dir / "rgb.png")

    # PBR-proxy maps
    if "roughness" in textures:
        roughness_img = textures["roughness"].cpu().numpy().clip(0.0, 1.0)
        # mediapy/PIL can't write (H, W, 1) arrays; use (H, W) for grayscale.
        if roughness_img.ndim == 3 and roughness_img.shape[-1] == 1:
            roughness_img = roughness_img[..., 0]
        media.write_image(str(output_dir / "roughness.png"), roughness_img)
        saved_textures.append(output_dir / "roughness.png")
    if "specular" in textures:
        specular_img = textures["specular"].cpu().numpy().clip(0.0, 1.0)
        media.write_image(str(output_dir / "specular.png"), specular_img)
        saved_textures.append(output_dir / "specular.png")

    # Note: model "normal" output is not guaranteed to be tangent-space; export as object/world-style proxy.
    normal_tangent_img = None
    if "normal" in textures:
        normal_world = textures["normal"]
        normal_img = normal_world.cpu().numpy()
        normal_img = (normal_img * 0.5 + 0.5).clip(0.0, 1.0)
        media.write_image(str(output_dir / "normal_object.png"), normal_img)
        saved_textures.append(output_dir / "normal_object.png")

    if "normal" in textures and normal_map:
        # Tangent-space normal map for PBR workflows (glTF expects tangent-space normals).
        basis_valid = (normals_padded.norm(dim=-1, keepdim=True) > 1e-6) & (
            tangents_padded.norm(dim=-1, keepdim=True) > 1e-6
        )

        n = torch.where(basis_valid, normals_padded, torch.tensor([0.0, 0.0, 1.0], device=device)).to(normals_padded)
        n = torch.nn.functional.normalize(n, dim=-1)
        t = tangents_padded - n * (tangents_padded * n).sum(dim=-1, keepdim=True)
        t = torch.where(basis_valid, t, torch.tensor([1.0, 0.0, 0.0], device=device)).to(t)
        t = torch.nn.functional.normalize(t, dim=-1)
        s = torch.sign(tangent_sign_padded)
        s = torch.where(s == 0, torch.ones_like(s), s)
        # The bitangent of the UV frame follows rising v, which is down the image rows; glTF's green points up.
        b = -torch.cross(n, t, dim=-1) * s
        b = torch.nn.functional.normalize(b, dim=-1)

        nw = torch.nn.functional.normalize(normal_world, dim=-1)
        nt = torch.stack([(nw * t).sum(dim=-1), (nw * b).sum(dim=-1), (nw * n).sum(dim=-1)], dim=-1)
        nt = torch.nn.functional.normalize(nt, dim=-1)
        normal_tangent = (nt * 0.5 + 0.5).clamp(0.0, 1.0)
        # Default invalid regions to a flat +Z tangent-space normal.
        normal_tangent = torch.where(
            basis_valid.expand_as(normal_tangent),
            normal_tangent,
            torch.tensor([0.5, 0.5, 1.0], device=device).to(normal_tangent),
        )
        normal_tangent_img = normal_tangent.detach().cpu().numpy()
        if normal_map_convention == "directx":
            # Flip green channel for -Y convention.
            normal_tangent_img[..., 1] = 1.0 - normal_tangent_img[..., 1]
        media.write_image(str(output_dir / "normal.png"), normal_tangent_img)
        saved_textures.append(output_dir / "normal.png")

    # ORM texture for glTF metal-rough workflows (Occlusion=R, Roughness=G, Metallic=B).
    orm_img = None
    if "roughness" in textures:
        roughness = textures["roughness"].detach().cpu().numpy()[..., 0].clip(0.0, 1.0)
        occlusion = np.ones_like(roughness, dtype=np.float32)
        if "metallic" in textures:
            metallic = textures["metallic"].detach().cpu().numpy()[..., 0].clip(0.0, 1.0)
            media.write_image(str(output_dir / "metallic.png"), metallic)
            saved_textures.append(output_dir / "metallic.png")
        else:
            metallic = np.zeros_like(roughness, dtype=np.float32)
        orm_img = np.stack([occlusion, roughness, metallic], axis=-1)
        media.write_image(str(output_dir / "orm.png"), orm_img)
        saved_textures.append(output_dir / "orm.png")

    # Write mesh (uses texture.png for the main material)
    write_textured_mesh_fast(
        vertices[vertex_of_uv],
        uv_faces,
        vertex_normals[vertex_of_uv],
        uv_coords,
        basecolor_img,
        normal_tangent_img,
        orm_img,
        output_dir,
        mesh_name="mesh",
        flip_v=True,
    )

    # Log results
    CONSOLE.print("[bold green]Texture export complete!")
    CONSOLE.print(f"  Mesh: {output_dir / 'mesh.obj'} (+ mesh.mtl)")
    CONSOLE.print(f"  Binary: {output_dir / 'mesh.glb'}")
    CONSOLE.print("  Textures:")
    for tex_path in saved_textures:
        CONSOLE.print(f"    - {tex_path}")

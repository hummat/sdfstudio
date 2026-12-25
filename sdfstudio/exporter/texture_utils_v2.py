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
Texture utils v2 - Improved texture export with GPU rasterization and multi-view support.

Path A: GPU rasterization (nvdiffrast) + fast mesh I/O (trimesh) + RGB from training-camera directions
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
from sdfstudio.utils.rich_utils import get_progress

# Optional nvdiffrast import
try:
    import nvdiffrast.torch as dr  # type: ignore

    NVDIFFRAST_AVAILABLE = True
except ImportError:
    NVDIFFRAST_AVAILABLE = False
    dr = None  # type: ignore

CONSOLE = Console(width=120)


# =============================================================================
# Path A: GPU Rasterization + Fast I/O + Multi-direction Averaging
# =============================================================================


def rasterize_uv_gpu(
    uv_coords: Tensor,
    faces: Tensor,
    texture_size: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Rasterize UV coordinates to get per-pixel triangle IDs and barycentric coords.

    Uses nvdiffrast for GPU-accelerated rasterization.

    Args:
        uv_coords: UV coordinates per vertex (num_verts, 2) in [0, 1]
        faces: Face indices (num_faces, 3)
        texture_size: Output texture resolution (square)
        device: Torch device

    Returns:
        triangle_ids: (H, W) tensor of triangle indices (-1 for empty pixels)
        bary_coords: (H, W, 3) tensor of barycentric coordinates
        rast_out: (1, H, W, 4) raw raster output from nvdiffrast
    """
    if not NVDIFFRAST_AVAILABLE:
        raise RuntimeError("nvdiffrast not available, use rasterize_uv_cpu instead")

    # Convert UVs to clip space [-1, 1] for nvdiffrast
    # UV (0,0) is bottom-left, clip space (-1,-1) is bottom-left
    clip_coords = uv_coords * 2.0 - 1.0

    # Add z=0 and w=1 for homogeneous coordinates
    vertices_clip = (
        torch.cat(
            [
                clip_coords,
                torch.zeros_like(clip_coords[..., :1]),
                torch.ones_like(clip_coords[..., :1]),
            ],
            dim=-1,
        )
        .unsqueeze(0)
        .contiguous()
    )  # (1, V, 4)

    faces_int = faces.int().contiguous()  # nvdiffrast needs int32

    # Create rasterization context
    assert dr is not None, "nvdiffrast is required for GPU rasterization"
    glctx = dr.RasterizeCudaContext() if device.type == "cuda" else dr.RasterizeGLContext()

    # Rasterize
    rast_out, _ = dr.rasterize(glctx, vertices_clip, faces_int, resolution=[texture_size, texture_size])

    # rast_out is (1, H, W, 4): [u, v, z, triangle_id]
    # triangle_id is 1-indexed (0 means no triangle)
    triangle_ids = rast_out[0, :, :, 3].long() - 1  # Convert to 0-indexed, -1 for empty

    # Barycentric coordinates from u, v
    # nvdiffrast outputs (u, v) where w = 1 - u - v
    u = rast_out[0, :, :, 0]
    v = rast_out[0, :, :, 1]
    w = 1.0 - u - v
    bary_coords = torch.stack([w, u, v], dim=-1)  # (H, W, 3)

    return triangle_ids, bary_coords, rast_out


def rasterize_uv_cpu(
    uv_coords: Tensor,
    faces: Tensor,
    texture_size: int,
) -> tuple[Tensor, Tensor, None]:
    """CPU fallback for UV rasterization using vectorized operations.

    Args:
        uv_coords: UV coordinates per vertex (num_verts, 2) in [0, 1]
        faces: Face indices (num_faces, 3)
        texture_size: Output texture resolution (square)

    Returns:
        triangle_ids: (H, W) tensor of triangle indices (-1 for empty pixels)
        bary_coords: (H, W, 3) tensor of barycentric coordinates
        rast_out: Always None (API parity with rasterize_uv_gpu)
    """
    device = uv_coords.device
    H = W = texture_size
    num_faces = faces.shape[0]

    # Create pixel grid - pixel centers
    px_size = 1.0 / texture_size
    u_coords = torch.linspace(px_size / 2, 1 - px_size / 2, W, device=device)
    v_coords = torch.linspace(px_size / 2, 1 - px_size / 2, H, device=device)
    grid_u, grid_v = torch.meshgrid(u_coords, v_coords, indexing="xy")
    pixel_uvs = torch.stack([grid_u, grid_v], dim=-1)  # (H, W, 2)

    # Get triangle UVs
    tri_uvs = uv_coords[faces]  # (F, 3, 2)

    # Initialize outputs
    triangle_ids = torch.full((H, W), -1, dtype=torch.long, device=device)
    bary_coords = torch.zeros((H, W, 3), dtype=torch.float32, device=device)
    min_dist = torch.full((H, W), float("inf"), device=device)

    # Flatten pixel UVs for broadcasting: (1, H*W, 2)
    p = pixel_uvs.reshape(1, -1, 2)
    pixel_arange = torch.arange(H * W, device=device)

    # Process faces in chunks to avoid OOM
    # Adaptive chunk size based on texture resolution
    chunk_size = max(1, 100000 // (H * W // 1000 + 1))

    progress = get_progress("Rasterizing UVs (CPU)")
    with progress:
        for start in progress.track(range(0, num_faces, chunk_size)):
            end = min(start + chunk_size, num_faces)

            # Get UVs for this chunk: (chunk, 3, 2)
            v0 = tri_uvs[start:end, 0:1, :]  # (chunk, 1, 2)
            v1 = tri_uvs[start:end, 1:2, :]
            v2 = tri_uvs[start:end, 2:3, :]

            # Compute barycentric coordinates using the standard method:
            # Given point P and triangle (V0, V1, V2), solve:
            #   P = u*V0 + v*V1 + w*V2, where u + v + w = 1
            # Using vectors from V0:
            #   P - V0 = v*(V1-V0) + w*(V2-V0)
            v0v1 = v1 - v0  # (chunk, 1, 2)
            v0v2 = v2 - v0
            v0p = p - v0  # (chunk, H*W, 2) via broadcasting

            # Solve 2x2 system using dot products (Cramer's rule)
            d00 = (v0v1 * v0v1).sum(-1)  # (chunk, 1)
            d01 = (v0v1 * v0v2).sum(-1)
            d11 = (v0v2 * v0v2).sum(-1)
            d20 = (v0p * v0v1).sum(-1)  # (chunk, H*W)
            d21 = (v0p * v0v2).sum(-1)

            denom = d00 * d11 - d01 * d01
            # Reject degenerate UV triangles.
            #
            # If we "fix" denom by setting it to 1 for near-zero-area triangles,
            # barycentrics collapse to (1,0,0) and every pixel appears "inside"
            # that triangle. That inflates coverage to ~100% and makes the CPU
            # path query the NeRF for atlas background pixels.
            degenerate = torch.abs(denom) < 1e-12
            denom_safe = torch.where(degenerate, torch.ones_like(denom), denom)

            # bary_v is weight for V1, bary_w is weight for V2
            bary_v = (d11 * d20 - d01 * d21) / denom_safe  # (chunk, H*W)
            bary_w = (d00 * d21 - d01 * d20) / denom_safe
            bary_u = 1.0 - bary_v - bary_w  # weight for V0

            # Conservative inside test to avoid cracks between adjacent triangles.
            #
            # GPU rasterizers typically cover shared edges consistently; a strict
            # float barycentric test on CPU often misses boundary pixels, creating
            # "gaps" that later show up as seams. Use an epsilon tied to texel size
            # and allow slight overshoot above 1 due to numeric error.
            eps = max(1e-5, 2.0 / float(texture_size))
            inside = (
                (bary_u >= -eps)
                & (bary_v >= -eps)
                & (bary_w >= -eps)
                & (bary_u <= 1.0 + eps)
                & (bary_v <= 1.0 + eps)
                & (bary_w <= 1.0 + eps)
            )  # (chunk, H*W)
            inside = inside & (~degenerate)  # broadcast (chunk, 1) over pixels

            # Distance metric for tie-breaking: deviation from center (1/3, 1/3, 1/3)
            dist = torch.abs(bary_u - 1 / 3) + torch.abs(bary_v - 1 / 3) + torch.abs(bary_w - 1 / 3)
            dist = torch.where(inside, dist, torch.full_like(dist, float("inf")))

            # Find best triangle per pixel within this chunk
            best_dist_chunk, best_idx_chunk = dist.min(dim=0)  # (H*W,)

            # Reshape for 2D operations
            best_dist_chunk_2d = best_dist_chunk.reshape(H, W)
            best_idx_chunk_2d = best_idx_chunk.reshape(H, W)

            # Update where this chunk has better (closer to center) triangles
            update_mask = best_dist_chunk_2d < min_dist

            # Update minimum distance
            min_dist = torch.where(update_mask, best_dist_chunk_2d, min_dist)

            # Update triangle IDs (add chunk offset to get global face index)
            new_tri_ids = start + best_idx_chunk_2d
            triangle_ids = torch.where(update_mask, new_tri_ids, triangle_ids)

            # Gather and update barycentric coordinates
            # best_idx_chunk indexes into chunk dimension [0, chunk_size_actual)
            # pixel_arange indexes into pixel dimension [0, H*W)
            new_bary = torch.stack(
                [
                    bary_u[best_idx_chunk, pixel_arange],
                    bary_v[best_idx_chunk, pixel_arange],
                    bary_w[best_idx_chunk, pixel_arange],
                ],
                dim=-1,
            ).reshape(H, W, 3)
            bary_coords = torch.where(update_mask.unsqueeze(-1), new_bary, bary_coords)

    # Clamp/renormalize barycentrics for numeric stability on boundary pixels we
    # accepted via the conservative test above.
    valid = triangle_ids >= 0
    if bool(valid.any()):
        bc = bary_coords[valid].clamp_min(0.0)
        bc = bc / bc.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        bary_coords[valid] = bc

    return triangle_ids, bary_coords, None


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
    use_gpu: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Unwrap mesh using xatlas and rasterize to get per-pixel 3D positions/normals.

    Args:
        vertices: Mesh vertices (V, 3)
        faces: Mesh faces (F, 3)
        vertex_normals: Vertex normals (V, 3)
        texture_size: Texture resolution
        use_gpu: Whether to use GPU rasterization (requires nvdiffrast)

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
    texture_uvs = uv_coords[uv_faces]  # (F, 3, 2)

    # Map UV vertices back to the original mesh vertex indices.
    #
    # xatlas creates seam-split UV vertices and can reorder triangle corners. Since we
    # rasterize in UV space, barycentric weights are with respect to that UV-corner
    # order. Using vmapping keeps UV rasterization -> 3D interpolation aligned, which
    # avoids corner swaps / wrong surface points.
    vmapping_t = torch.from_numpy(vmapping.astype(np.int64)).to(device)  # (num_new_verts,)
    faces_uv_order = vmapping_t[uv_faces]  # (F, 3) original vertex indices per UV corner

    if not torch.equal(faces_uv_order, faces):
        CONSOLE.print("[yellow]xatlas remapped face corner order; using vmapping for geometry alignment")

    CONSOLE.print(f"[green]UV unwrapping complete: {len(uvs)} UV vertices")

    # Rasterize UV space
    CONSOLE.print(f"Rasterizing UV space ({texture_size}x{texture_size})...")

    if use_gpu and NVDIFFRAST_AVAILABLE and device.type == "cuda":
        triangle_ids, bary_coords, rast_out = rasterize_uv_gpu(uv_coords, uv_faces, texture_size, device)
    else:
        if use_gpu and not NVDIFFRAST_AVAILABLE:
            CONSOLE.print("[yellow]nvdiffrast not available, falling back to CPU rasterization")
        triangle_ids, bary_coords, rast_out = rasterize_uv_cpu(uv_coords, uv_faces, texture_size)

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

    if use_gpu and NVDIFFRAST_AVAILABLE and device.type == "cuda" and rast_out is not None:
        # Interpolate on the UV vertex domain directly using nvdiffrast.
        #
        # Why:
        # - Interpreting rasterizer barycentrics manually is easy to get subtly wrong
        #   once seam splits / corner reindexing enter the picture.
        # - dr.interpolate(...) performs interpolation in exactly the same space as
        #   rasterization, which fixed the global "grain/noise" pattern seen in the
        #   v2 GPU texture output.
        assert dr is not None, "nvdiffrast is required for GPU interpolation"
        pos_uv = vertices[vmapping_t].contiguous()  # (V_uv, 3)
        nrm_uv = vertex_normals[vmapping_t].contiguous()  # (V_uv, 3)
        uv_faces_int = uv_faces.int().contiguous()

        interp_pos, _ = dr.interpolate(pos_uv.unsqueeze(0), rast_out, uv_faces_int)  # type: ignore
        interp_nrm, _ = dr.interpolate(nrm_uv.unsqueeze(0), rast_out, uv_faces_int)  # type: ignore

        origins = interp_pos[0]
        normals = torch.nn.functional.normalize(interp_nrm[0], dim=-1)

        # Tangent frame on the UV vertex domain, then interpolate to pixels.
        uv_f = uv_coords[uv_faces]  # (F, 3, 2)
        pos_f = pos_uv[uv_faces]  # (F, 3, 3)
        face_t, face_b = compute_face_tangent_bitangent(pos_f, uv_f)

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
        b_ref = b_sum
        c = torch.cross(nrm_uv, t_ortho, dim=-1)
        s = torch.sign((c * b_ref).sum(dim=-1, keepdim=True))
        s = torch.where(s == 0, torch.ones_like(s), s)

        interp_t, _ = dr.interpolate(t_ortho.unsqueeze(0), rast_out, uv_faces_int)  # type: ignore
        interp_s, _ = dr.interpolate(s.unsqueeze(0), rast_out, uv_faces_int)  # type: ignore

        tangents = interp_t[0]
        tangent_sign = interp_s[0]
        tangents = tangents - normals * (tangents * normals).sum(dim=-1, keepdim=True)
        tangents = safe_normalize(tangents)
        tangent_sign = torch.sign(tangent_sign)
        tangent_sign = torch.where(tangent_sign == 0, torch.ones_like(tangent_sign), tangent_sign)
    else:
        # Clamp triangle IDs for gathering (invalid will be masked out anyway)
        triangle_ids_clamped = triangle_ids.clamp(min=0)

        # Get vertex indices for each pixel's triangle (aligned to UV corner order)
        pixel_faces = faces_uv_order[triangle_ids_clamped]  # (H, W, 3)

        # Gather vertex positions and normals
        pixel_verts = vertices[pixel_faces]  # (H, W, 3, 3)
        pixel_norms = vertex_normals[pixel_faces]  # (H, W, 3, 3)

        # Interpolate using barycentric coordinates
        bary = bary_coords.unsqueeze(-1)  # (H, W, 3, 1)
        origins = (pixel_verts * bary).sum(dim=2)  # (H, W, 3)
        normals = (pixel_norms * bary).sum(dim=2)  # (H, W, 3)
        normals = torch.nn.functional.normalize(normals, dim=-1)

        # Per-face tangents from (pos, uv) in UV corner order, gathered by triangle id.
        face_pos = vertices[faces_uv_order]  # (F, 3, 3)
        face_t, face_b = compute_face_tangent_bitangent(face_pos, texture_uvs)  # (F, 3)

        face_t_pix = face_t[triangle_ids_clamped]  # (H, W, 3)
        face_b_pix = face_b[triangle_ids_clamped]  # (H, W, 3)

        tangents = face_t_pix - normals * (face_t_pix * normals).sum(dim=-1, keepdim=True)
        tangents = torch.where(
            tangents.norm(dim=-1, keepdim=True) < 1e-6,
            fallback_tangent_from_normal(normals),
            tangents,
        )
        tangents = safe_normalize(tangents)

        c = torch.cross(normals, tangents, dim=-1)
        tangent_sign = torch.sign((c * face_b_pix).sum(dim=-1, keepdim=True))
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
    use_gpu_rasterization: bool = True,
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
        use_gpu_rasterization: Whether to use GPU rasterization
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
            use_gpu=use_gpu_rasterization,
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

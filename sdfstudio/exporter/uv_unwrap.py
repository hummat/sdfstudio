"""UV layout of a mesh of any size.

xatlas needs about ten times as long for four times the faces (4 s for 50k, 37 s for 200k), so a denser mesh takes its
layout from a simplified copy of itself: each face joins the chart of the copy's nearest face, and each vertex gets
the UV of the nearest point there. The texture is baked from the dense mesh's own surface afterwards.
"""

from __future__ import annotations

import numpy as np
import xatlas  # type: ignore
from rich.console import Console
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from sdfstudio.exporter.exporter_utils import _require_open3d, simplify

CONSOLE = Console(width=120)

XATLAS_FACES = 50_000
"""Largest mesh xatlas unwraps itself, and the size of a denser mesh's simplified copy."""
PADDING = 4
"""Texels between the charts of the copy: room for the dense faces that reach over a chart's edge."""


def unwrap(
    vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray, texture_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """UV vertices of the mesh as (index of the mesh vertex each one splits off, faces, UVs in [0, 1])."""
    if len(faces) <= XATLAS_FACES:
        return xatlas.parametrize(vertices, faces, normals)
    CONSOLE.print(f"UV layout from a copy with {XATLAS_FACES} faces, carried over to all {len(faces)}")
    copy_vertices, copy_faces = simplify(vertices, faces, XATLAS_FACES)
    atlas = xatlas.Atlas()
    atlas.add_mesh(copy_vertices.astype(np.float32), copy_faces.astype(np.uint32))
    options = xatlas.PackOptions()
    options.padding, options.resolution = PADDING, texture_size
    atlas.generate(xatlas.ChartOptions(), options)
    split, uv_faces, uvs = atlas[0]
    return transfer(vertices, faces, copy_vertices[split], uv_faces.astype(np.int64), uvs, PADDING / 2 / texture_size)


def transfer(
    vertices: np.ndarray,
    faces: np.ndarray,
    copy_vertices: np.ndarray,
    copy_faces: np.ndarray,
    copy_uvs: np.ndarray,
    reach: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Carry the UVs of a simplified copy, whose vertices are split at its chart seams, over to the dense mesh. A
    dense face that crosses a chart's edge continues the chart's mapping, by at most REACH in UV units."""
    o3d = _require_open3d()
    edges = copy_faces[:, [0, 1, 1, 2]].reshape(-1, 2)
    links = coo_matrix((np.ones(len(edges), bool), edges.T), shape=(len(copy_vertices),) * 2)
    charts, chart_of_vertex = connected_components(links, directed=False)
    chart_of_copy_face = chart_of_vertex[copy_faces[:, 0]].astype(np.int64)

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(copy_vertices.astype(np.float32), copy_faces.astype(np.uint32))

    def nearest(points: np.ndarray) -> np.ndarray:
        hit = scene.compute_closest_points(o3d.core.Tensor(points.astype(np.float32)))
        return hit["primitive_ids"].numpy().astype(np.int64)

    near_face = nearest(vertices[faces].mean(1))
    near_vertex = nearest(vertices)
    # One UV vertex per mesh vertex and chart it is used in.
    key = faces * charts + chart_of_copy_face[near_face][:, None]
    key, corner, uv_faces = np.unique(key, return_index=True, return_inverse=True)
    split, chart = np.divmod(key, charts)
    copy_face = near_vertex[split]
    elsewhere = chart_of_copy_face[copy_face] != chart
    copy_face[elsewhere] = near_face[corner[elsewhere] // 3]

    a, b, c = (copy_vertices[copy_faces[copy_face, k]].astype(np.float64) for k in range(3))
    e1, e2, p = b - a, c - a, vertices[split] - a
    d11, d12, d22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
    p1, p2 = (p * e1).sum(1), (p * e2).sum(1)
    det = np.maximum(d11 * d22 - d12 * d12, 1e-30)
    v, w = (d22 * p1 - d12 * p2) / det, (d11 * p2 - d12 * p1) / det
    weights = np.stack([1 - v - w, v, w], 1)
    inside = weights.clip(0, 1)
    inside /= inside.sum(1, keepdims=True)
    corners = copy_uvs[copy_faces[copy_face]]
    uvs = (inside[..., None] * corners).sum(1)
    beyond = ((weights - inside)[..., None] * corners).sum(1)
    beyond *= np.minimum(1, reach / np.maximum(np.linalg.norm(beyond, axis=1, keepdims=True), 1e-12))
    return split, uv_faces.reshape(-1, 3), (uvs + beyond).clip(0, 1).astype(np.float32)

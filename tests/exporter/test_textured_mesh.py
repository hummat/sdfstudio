"""The exported mesh: shared vertices, glTF's normal-map convention, and the UV layout of dense meshes."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import trimesh
from torch import nn

from sdfstudio.exporter.exporter_utils import Mesh
from sdfstudio.exporter.texture_utils_v2 import export_textured_mesh_v2
from sdfstudio.pipelines.base_pipeline import Pipeline

TILT = torch.nn.functional.normalize(torch.tensor([0.2, 0.5, 1.0]), dim=0)


class TiltedModel(nn.Module):
    """Grey, with one normal everywhere."""

    device = torch.device("cpu")
    field = SimpleNamespace(
        config=SimpleNamespace(use_numerical_gradients=False),
        numerical_gradients_delta=0.0,
        set_numerical_gradients_delta=lambda delta: None,
    )

    def get_outputs_for_camera_ray_bundle(self, ray_bundle, progress=False, keys=None):
        count = ray_bundle.origins.shape[1]
        return {"rgb": torch.full((1, count, 3), 0.5), "normal": TILT.expand(1, count, 3)}


class ModelOnlyPipeline(Pipeline):
    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.wrapped = TiltedModel()
        cameras = SimpleNamespace(camera_to_worlds=torch.eye(4)[None, :3] * 2)
        self.datamanager = SimpleNamespace(train_dataset=SimpleNamespace(cameras=cameras))

    @property
    def model(self):
        return self.wrapped


def grid(n: int) -> tuple[np.ndarray, np.ndarray]:
    """A flat unit square in the xy plane, facing +z, of N x N cells."""
    y, x = np.mgrid[0 : n + 1, 0 : n + 1] / n
    vertices = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], 1)
    a = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).ravel()
    return vertices, np.concatenate([np.stack([a, a + 1, a + n + 2], 1), np.stack([a, a + n + 2, a + n + 1], 1)])


def test_the_normal_map_tilts_the_way_gltf_reads_it(tmp_path):
    """glTF: red along rising u, green towards the top of the image."""
    vertices, faces = grid(2)
    up = torch.tensor([0.0, 0.0, 1.0]).expand(len(vertices), 3)
    mesh = Mesh(torch.tensor(vertices).float(), torch.tensor(faces), up)
    export_textured_mesh_v2(mesh, ModelOnlyPipeline(), tmp_path, texture_size=32, use_gpu_rasterization=False)

    out = trimesh.load(tmp_path / "mesh.glb", process=False, force="mesh")
    assert (len(out.vertices), len(out.faces)) == (len(vertices), len(faces)), "faces share their vertices"
    texel = np.asarray(out.visual.material.normalTexture)[16, 16] / 255 * 2 - 1
    p, uv = out.vertices[out.faces[0]], out.visual.uv[out.faces[0]]  # trimesh's v points up the image
    along_u, up_image = np.linalg.solve(uv[1:] - uv[0], p[1:] - p[0])
    normal = texel @ np.stack([along_u / np.linalg.norm(along_u), up_image / np.linalg.norm(up_image), [0, 0, 1]])
    np.testing.assert_allclose(normal, TILT, atol=0.02)


def test_no_normal_map_blurrier_than_the_mesh(tmp_path):
    vertices, faces = grid(8)
    up = torch.tensor([0.0, 0.0, 1.0]).expand(len(vertices), 3)
    mesh = Mesh(torch.tensor(vertices).float(), torch.tensor(faces), up)
    for step, has_map in ((0.01, True), (0.5, False)):
        export_textured_mesh_v2(
            mesh, ModelOnlyPipeline(), tmp_path, texture_size=32, use_gpu_rasterization=False, normal_fd_step=step
        )
        out = trimesh.load(tmp_path / "mesh.glb", process=False, force="mesh")
        assert (out.visual.material.normalTexture is not None) == has_map
        assert (tmp_path / "normal.png").exists() == has_map


def test_a_dense_mesh_takes_the_layout_of_its_copy():
    pytest.importorskip("open3d")
    from sdfstudio.exporter.uv_unwrap import transfer

    # Two charts that split the square at x = 0.5: the left half is laid out as it is, the right one mirrored.
    copy = np.array([[0, 0, 0], [0.5, 0, 0], [0.5, 1, 0], [0, 1, 0], [0.5, 0, 0], [1, 0, 0], [1, 1, 0], [0.5, 1, 0]])
    uvs = np.array([[0, 0], [0.3, 0], [0.3, 0.6], [0, 0.6], [0.9, 0], [0.6, 0], [0.6, 0.6], [0.9, 0.6]])
    copy_faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    vertices, faces = grid(9)  # its middle column of cells lies across the seam
    split, uv_faces, uv = transfer(vertices, faces, copy.astype(float), copy_faces, uvs, reach=0.1)

    assert (split[uv_faces] == faces).all()
    x, y = vertices[split, 0], vertices[split, 1]
    left = np.zeros(len(uv), bool)
    left[uv_faces[vertices[faces].mean(1)[:, 0] < 0.5]] = True
    np.testing.assert_allclose(uv[:, 0], np.where(left, 0.6 * x, 1.2 - 0.6 * x), atol=1e-5)
    np.testing.assert_allclose(uv[:, 1], 0.6 * y, atol=1e-5)

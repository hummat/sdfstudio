from __future__ import annotations

from pathlib import Path

import pytest
import torch
import trimesh

from scripts import extract_mesh
from sdfstudio.utils.marching_cubes import NoSurfaceError, get_surface_sliding


def test_surface_sliding_is_closed_where_crops_meet(monkeypatch: pytest.MonkeyPatch) -> None:
    """A field steeper than a distance makes the coarse levels miss parts of a surface that the fine
    level finds; the crops must still agree on the faces they share."""
    pytest.importorskip("skimage")
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)

    def sdf(x: torch.Tensor) -> torch.Tensor:
        centre = torch.tensor([0.03, 0.02, 0.01])
        rod = torch.linalg.norm((x - centre)[:, 1:], dim=-1) - 0.07
        ends = (x[:, 0] - centre[0]).abs() - 0.6
        return 12 * torch.maximum(rod, ends)

    mesh = get_surface_sliding(sdf, resolution=128, crop_size=64, return_mesh=True, coarse_mask=None)
    mesh.merge_vertices(digits_vertex=6)

    assert isinstance(mesh, trimesh.Trimesh)
    assert mesh.is_watertight


def test_a_field_without_a_surface_writes_no_mesh(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pytest.importorskip("skimage")
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    mesh = tmp_path / "mesh.ply"

    with pytest.raises(NoSurfaceError):
        get_surface_sliding(lambda x: torch.ones_like(x[:, 0]), resolution=64, crop_size=64, output_path=mesh)

    assert not mesh.exists()


def test_extract_mesh_says_in_one_sentence_that_there_is_no_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    def main(self: extract_mesh.ExtractMesh) -> None:
        raise NoSurfaceError

    monkeypatch.setattr(extract_mesh.ExtractMesh, "main", main)
    monkeypatch.setattr("sys.argv", ["sdf-extract-mesh", "--load-config", "config.yml"])

    with pytest.raises(SystemExit, match="The training found no surface"):
        extract_mesh.entrypoint()

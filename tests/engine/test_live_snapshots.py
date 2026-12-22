"""Meshes of a model that is being trained: their shape, what they cost, and what happens when one is left out."""

from __future__ import annotations

import math
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import trimesh

from sdfstudio.engine.live_preview import Budget
from sdfstudio.engine.live_snapshots import KEPT, NO_TIME, Snapshots
from sdfstudio.model_components.scene_colliders import ObjectCollider
from sdfstudio.models.base_surface_model import SurfaceModel

RADIUS = 0.3


class Ball(SurfaceModel):
    """A ball around the origin, and a wall just outside the object's box, where no ray trains the field."""

    device = torch.device("cpu")

    def __init__(self) -> None:
        torch.nn.Module.__init__(self)  # without what a Model sets up from its config
        self.field = SimpleNamespace(forward_geonetwork=self.sdf)
        self.collider = ObjectCollider(torch.eye(3), torch.tensor([0.4, 0.5, 0.35]))
        self.radius = RADIUS
        self.points = 0

    def sdf(self, points: torch.Tensor) -> torch.Tensor:
        assert not self.training and not torch.is_grad_enabled()
        self.points += len(points)
        ball = points.norm(dim=-1, keepdim=True) - self.radius
        return torch.minimum(ball, 0.51 - points[:, 1:2])


class Reports:
    def __init__(self) -> None:
        self.made: list[tuple[int, int, Path]] = []
        self.skipped: list[tuple[int, str]] = []


@pytest.fixture
def reports() -> Reports:
    return Reports()


def _snapshots(folder: Path, reports: Reports, every: int = 0) -> Snapshots:
    budget = Budget(train_share=0.9)
    made, skipped = lambda *a: reports.made.append(a), lambda *a: reports.skipped.append(a)
    return Snapshots(Ball(), folder, budget, every, 40, made, skipped)


def _train(snapshots: Snapshots, steps: range, asked: bool = False) -> None:
    """STEPS of 100 seconds each, as the budget counts them, each long enough for the mesh in the works."""
    for step in steps:
        snapshots.budget._since -= 100.0
        with snapshots.budget.spending():
            snapshots.after_step(step, asked)
        if snapshots._work:
            snapshots._work[1].wait(60)


def test_the_mesh_is_the_surface_inside_the_objects_box(tmp_path: Path, reports: Reports) -> None:
    snapshots = _snapshots(tmp_path / "meshes", reports)
    _train(snapshots, range(3))
    assert snapshots.model.points == 0, "nobody asked"
    _train(snapshots, range(3, 4), asked=True)
    snapshots.close()
    ((step, _, path),) = reports.made
    mesh = trimesh.load(path)
    assert step == 3 and mesh.is_watertight
    assert mesh.volume == pytest.approx(4 / 3 * math.pi * RADIUS**3, rel=0.02)
    assert [entry.name for entry in path.parent.iterdir()] == ["000003.ply"]


def test_only_the_newest_meshes_stay(tmp_path: Path, reports: Reports) -> None:
    snapshots = _snapshots(tmp_path, reports, every=2)
    _train(snapshots, range(2 * KEPT + 5))
    snapshots.close()
    assert [step for step, _, _ in reports.made] == list(range(2, 2 * KEPT + 5, 2))
    assert [place for _, place, _ in reports.made] == [*range(KEPT), 0, 1]
    assert sorted(path.name for path in tmp_path.iterdir()) == [f"{step:06d}.ply" for step in range(6, 26, 2)]


def test_a_snapshot_waits_for_the_budget_and_the_next_one_is_skipped(tmp_path: Path, reports: Reports) -> None:
    snapshots = _snapshots(tmp_path, reports, every=5)
    snapshots.budget.left = -20.0  # each step below pays for 2.5 seconds
    points = []
    for step in range(5, 11):
        snapshots.budget._since = time.monotonic() - 25.0
        with snapshots.budget.spending():
            snapshots.after_step(step, asked=False)
        points.append(snapshots.model.points)
    assert reports.skipped == [(10, NO_TIME)]
    assert points[4] == 0 and points[5] == 0
    _train(snapshots, range(11, 13))
    snapshots.close()
    assert [step for step, _, _ in reports.made] == [11]


def test_a_field_without_a_surface_is_reported(tmp_path: Path, reports: Reports) -> None:
    snapshots = _snapshots(tmp_path, reports)
    snapshots.model.radius = -1.0
    _train(snapshots, range(1), asked=True)
    snapshots.close()
    assert reports.made == [] and "no surface" in reports.skipped[0][1]


def test_a_folder_that_cannot_be_written_is_reported(tmp_path: Path, reports: Reports) -> None:
    (tmp_path / "file").write_text("")
    snapshots = _snapshots(tmp_path / "file" / "meshes", reports)
    _train(snapshots, range(1), asked=True)
    assert len(reports.skipped) == 1

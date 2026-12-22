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

"""Meshes of the field that is being trained for mini-mesh's browser viewer.

The training thread evaluates the SDF on a grid within the budget that it shares with the preview; a process of its
own makes the mesh from it (utils/grid_mesh.py). A snapshot that has to be left out is reported with the reason."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from sdfstudio.engine.live_preview import Budget, undisturbed
from sdfstudio.engine.live_shape import evaluate
from sdfstudio.models.base_surface_model import SurfaceModel

KEPT = 10  # meshes per attempt
NO_TIME = "the snapshot before it was still in the works"
PATIENCE = 60  # seconds that the end of a training waits for its last mesh


class Snapshots:
    """Meshes of MODEL in FOLDER: one every EVERY steps (0: only when asked for) with RESOLUTION values along the
    longest side of its box. MADE and SKIPPED are told how each one went."""

    def __init__(
        self,
        model: SurfaceModel,
        folder: Path,
        budget: Budget,
        every: int,
        resolution: int,
        made: Callable[[int, int, Path], None],
        skipped: Callable[[int, str], None],
    ) -> None:
        self.model, self.folder, self.budget = model, folder, budget
        self.every, self.resolution = every, resolution
        self.made, self.skipped = made, skipped
        self.due: int | None = None  # the step whose snapshot waits for the budget
        self._work: tuple[int, subprocess.Popen[bytes]] | None = None
        self._count = 0

    def after_step(self, step: int, asked: bool) -> None:
        """Take a snapshot when one is due or ASKED for and the budget allows it."""
        self._collect()
        if asked or (self.every and step > 0 and step % self.every == 0):
            if self.due is not None or self._work is not None:
                self.skipped(step, NO_TIME)
            else:
                self.due = step
        if self.due is not None and self.budget.left > 0:
            self.due = None
            self._take(step)
            self.budget.settle()  # before a preview asks for what is left

    def close(self) -> None:
        """Wait for the mesh that is in the works."""
        if self.due is not None:
            self.skipped(self.due, "training ended before there was time for it")
        if self._work is not None:
            try:
                self._work[1].wait(PATIENCE)
            except subprocess.TimeoutExpired:
                self._work[1].kill()
                self._work[1].wait()
            self._collect()

    def _path(self, step: int) -> Path:
        return self.folder / f"{step:06d}.ply"

    def _take(self, step: int) -> None:
        file = self.folder / f"{step:06d}.npz"
        try:
            with undisturbed(self.model):
                grid = evaluate(self.model, self.resolution)
            sdf, origin = grid.sdf.half().cpu().numpy(), grid.origin.cpu().numpy()
            if not sdf.min() < 0 < sdf.max():
                self.skipped(step, "the field has no surface yet")
                return
            self.folder.mkdir(parents=True, exist_ok=True)
            np.savez(file, sdf=sdf, origin=origin, spacing=grid.spacing)
            command = [sys.executable, "-m", "sdfstudio.utils.grid_mesh", file, self._path(step)]
            self._work = step, subprocess.Popen(command)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            self.skipped(step, "the GPU has too little memory left")
        except OSError as error:
            self.skipped(step, str(error))

    def _collect(self) -> None:
        """Report the mesh in the works if it is done, and delete the one whose place it takes."""
        if self._work is None or self._work[1].poll() is None:
            return
        (step, process), self._work = self._work, None
        if process.returncode != 0:
            self.skipped(step, "making the mesh failed; the training log has the reason")
            return
        self.made(step, self._count % KEPT, self._path(step))
        self._count += 1
        for old in sorted(self.folder.glob("*.ply"), key=lambda path: path.stat().st_mtime)[:-KEPT]:
            old.unlink()

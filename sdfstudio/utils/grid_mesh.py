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

"""Marching cubes over a small grid of SDF values in a process of its own, so that a training does not wait for it:

    python -m sdfstudio.utils.grid_mesh GRID.npz MESH.ply

GRID.npz holds `sdf` [X, Y, Z], the position `origin` [3] of its first value and the distance `spacing` between two.
It is deleted once it is read."""

import sys
from pathlib import Path

import numpy as np
import trimesh
from skimage import measure


def main(grid: Path, mesh: Path) -> None:
    with np.load(grid) as data:
        sdf, origin, spacing = data["sdf"], data["origin"], float(data["spacing"])
    grid.unlink()
    verts, faces, normals, _ = measure.marching_cubes(sdf.astype(np.float32), level=0.0, spacing=(spacing,) * 3)
    partial = mesh.with_suffix(".partial.ply")
    trimesh.Trimesh(verts + origin, faces, vertex_normals=normals, process=False).export(partial)
    partial.replace(mesh)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

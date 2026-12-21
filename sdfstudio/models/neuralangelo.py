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
Implementation of Neuralangelo model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sdfstudio.models.neus import NeuSModel, NeuSModelConfig


@dataclass
class NeuralangeloModelConfig(NeuSModelConfig):
    """Neuralangelo Model Config: NeuS with the coarse-to-fine schedules of SurfaceModelConfig on."""

    _target: type = field(default_factory=lambda: NeuralangeloModel)
    enable_progressive_hash_encoding: bool = True
    enable_numerical_gradients_schedule: bool = True
    enable_curvature_loss_schedule: bool = True
    curvature_loss_multi: float = 5e-4


class NeuralangeloModel(NeuSModel):
    """Neuralangelo model; the schedules and the curvature loss live in SurfaceModel."""

    config: NeuralangeloModelConfig
    # Neuralangelo's step is two cells, clamped at the finest level, and its curvature weight stops at that level
    delta_scale = 2.0
    delta_min_cells = 1.0
    curvature_min_cells = 1.0

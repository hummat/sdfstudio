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
Implementation of BakedAngelo model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sdfstudio.model_components.losses import distortion_loss
from sdfstudio.models.bakedsdf import BakedSDFFactoModel, BakedSDFModelConfig


@dataclass
class BakedAngeloModelConfig(BakedSDFModelConfig):
    """BakedAngelo Model Config: BakedSDF with the coarse-to-fine schedules of SurfaceModelConfig on."""

    _target: type = field(default_factory=lambda: BakedAngeloModel)
    enable_progressive_hash_encoding: bool = True
    enable_numerical_gradients_schedule: bool = True
    enable_curvature_loss_schedule: bool = True
    curvature_loss_multi: float = 5e-4


class BakedAngeloModel(BakedSDFFactoModel):
    """BakedAngelo model; the schedules and the curvature loss live in SurfaceModel."""

    config: BakedAngeloModelConfig

    def get_metrics_dict(self, outputs, batch) -> dict:
        metrics_dict = super().get_metrics_dict(outputs, batch)
        if self.training and self.config.distortion_loss_mult > 0.0:
            metrics_dict["distortion"] = distortion_loss(outputs["weights_list"], outputs["ray_samples_list"])
        return metrics_dict

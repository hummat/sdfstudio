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
Implementation of NeuS.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from sdfstudio.cameras.rays import RayBundle
from sdfstudio.engine.callbacks import (
    TrainingCallback,
    TrainingCallbackAttributes,
    TrainingCallbackLocation,
)
from sdfstudio.engine.optimizers import ParamGroups
from sdfstudio.field_components.field_heads import FieldHeadNames
from sdfstudio.fields.sdf_field import active_hash_levels
from sdfstudio.model_components.losses import nerfstudio_distortion_loss
from sdfstudio.model_components.ray_samplers import NeuSSampler
from sdfstudio.models.base_surface_model import SurfaceModel, SurfaceModelConfig


@dataclass
class NeuSModelConfig(SurfaceModelConfig):
    """NeuS Model Config"""

    _target: type = field(default_factory=lambda: NeuSModel)
    num_samples: int = 64
    """Number of uniform samples"""
    num_samples_importance: int = 64
    """Number of importance samples"""
    num_up_sample_steps: int = 4
    """number of up sample step, 1 for simple coarse-to-fine sampling"""
    base_variance: float = 64
    """fixed base variance in NeuS sampler, the inv_s will be base * 2 ** iter during upsample"""
    perturb: bool = True
    """use to use perturb for the sampled points"""
    distortion_loss_mult: float = 0.0
    """Distortion loss multiplier (Mip-NeRF 360 style, single-level)."""
    anneal_end: int = 50000
    """Number of iterations for NeuS cos-anneal schedule. Set to 0 to disable (NeuS2-style)."""
    enable_progressive_hash_encoding: bool = False
    """Coarse-to-fine hash grid (Neuralangelo): train with the first level_init levels, switch level l on at step
    (l - 1) * steps_per_level; switched-off levels feed zeros to the SDF network. Needs sdf_field.encoding_type hash."""
    level_init: int = 4
    """Hash grid levels on from the first step under enable_progressive_hash_encoding"""
    steps_per_level: int = 5000
    """Steps between two hash grid levels under enable_progressive_hash_encoding"""
    encoding_lr: Optional[float] = None
    """Learning rate of the SDF field's grid encoding; the rest of the field keeps the fields optimizer's rate and
    the fields scheduler scales both. None trains the whole field at the fields optimizer's rate."""


class NeuSModel(SurfaceModel):
    """NeuS model

    Args:
        config: NeuS configuration to instantiate model
    """

    config: NeuSModelConfig

    def populate_modules(self):
        """Set the fields and modules."""
        super().populate_modules()

        self.sampler = NeuSSampler(
            num_samples=self.config.num_samples,
            num_samples_importance=self.config.num_samples_importance,
            num_samples_outside=self.config.num_samples_outside,
            num_upsample_steps=self.config.num_up_sample_steps,
            base_variance=self.config.base_variance,
        )

        self.anneal_end = self.config.anneal_end
        if self.config.enable_progressive_hash_encoding:
            self.field.save_hash_level_mask(self.config.level_init)

    def get_param_groups(self) -> ParamGroups:
        param_groups: ParamGroups = {**super().get_param_groups()}
        if self.config.encoding_lr is not None:
            param_groups["fields"] = self.field.encoding_param_groups(self.config.encoding_lr)
        return param_groups

    def get_training_callbacks(
        self, training_callback_attributes: TrainingCallbackAttributes
    ) -> list[TrainingCallback]:
        callbacks = super().get_training_callbacks(training_callback_attributes)
        # anneal for cos in NeuS
        if self.anneal_end > 0:

            def set_anneal(step):
                anneal = min([1.0, step / self.anneal_end])
                self.field.set_cos_anneal_ratio(anneal)

            callbacks.append(
                TrainingCallback(
                    where_to_run=[TrainingCallbackLocation.BEFORE_TRAIN_ITERATION],
                    update_every_num_iters=1,
                    func=set_anneal,
                )
            )

        if self.config.enable_progressive_hash_encoding:

            def set_mask(step):
                self.field.update_mask(active_hash_levels(step, self.config.level_init, self.config.steps_per_level))

            callbacks.append(
                TrainingCallback(
                    where_to_run=[TrainingCallbackLocation.BEFORE_TRAIN_ITERATION],
                    update_every_num_iters=1,
                    func=set_mask,
                )
            )

        return callbacks

    def sample_and_forward_field(self, ray_bundle: RayBundle) -> dict:
        ray_samples = self.sampler(ray_bundle, sdf_fn=self.field.get_sdf)
        # save_points("a.ply", ray_samples.frustums.get_start_positions().reshape(-1, 3).detach().cpu().numpy())
        field_outputs = self.field(ray_samples, return_alphas=True)
        weights, transmittance = ray_samples.get_weights_and_transmittance_from_alphas(
            field_outputs[FieldHeadNames.ALPHA]
        )
        bg_transmittance = transmittance[:, -1, :]

        samples_and_field_outputs = {
            "ray_samples": ray_samples,
            "field_outputs": field_outputs,
            "weights": weights,
            "bg_transmittance": bg_transmittance,
        }
        return samples_and_field_outputs

    def get_metrics_dict(self, outputs, batch) -> dict:
        metrics_dict = super().get_metrics_dict(outputs, batch)
        if self.training:
            # training statics
            metrics_dict["s_val"] = self.field.deviation_network.get_variance().item()
            metrics_dict["inv_s"] = 1.0 / self.field.deviation_network.get_variance().item()

            if self.config.distortion_loss_mult > 0.0:
                metrics_dict["distortion"] = nerfstudio_distortion_loss(
                    outputs["ray_samples"],
                    weights=outputs["weights"],
                ).mean()

        return metrics_dict

    def get_loss_dict(self, outputs, batch, metrics_dict=None) -> dict:
        loss_dict = super().get_loss_dict(outputs, batch, metrics_dict)

        if self.training and self.config.distortion_loss_mult > 0.0:
            assert metrics_dict is not None and "distortion" in metrics_dict
            loss_dict["distortion_loss"] = self.config.distortion_loss_mult * metrics_dict["distortion"]

        return loss_dict

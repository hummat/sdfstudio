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

import math
import sys
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor as TensorType
from torch.nn import Parameter

from sdfstudio.cameras.rays import RayBundle, RaySamples
from sdfstudio.data.datasets.base_dataset import InputDataset
from sdfstudio.engine.callbacks import (
    TrainingCallback,
    TrainingCallbackAttributes,
    TrainingCallbackLocation,
)
from sdfstudio.field_components.field_heads import FieldHeadNames
from sdfstudio.field_components.pbr import (
    IRRADIANCE_KAPPA_INV,
    IndirectLight,
    cosine_hemisphere_directions,
    ggx_kappa_inv,
    linear_to_srgb,
    reflect,
    sphere_trace_occlusion,
    split_sum_shading,
    srgb_to_linear,
)
from sdfstudio.model_components.losses import nerfstudio_distortion_loss
from sdfstudio.model_components.ray_samplers import NeuSSampler
from sdfstudio.model_components.scene_colliders import ObjectCollider
from sdfstudio.model_components.visual_hull import SDFGrid, fit_sdf, sdf_grid_loss, visual_hull_sdf
from sdfstudio.models.base_surface_model import CONSOLE, SurfaceModel, SurfaceModelConfig

HULL_HOLD_LOSS_MULT = 0.1
"""Weight of the relative SDF error that holds the SDF to the hull during `hull_hold_steps`."""
SHARPNESS_STEP = 2000
"""Step at which the sharpness (`s_val`) of an object's surface tells whether the run works."""
FOG = 100.0
"""Below this the surface never forms: of 382 neus-grid and neus-facto runs, those that ended as fog were below 90."""
WEAK = 200.0
"""neus-grid only: on five DTU scans, 6 failed runs were between 139 and 177 and all 18 good ones above 300."""
SOFT_SURFACE = (
    "Usual causes are wrong camera poses or masks, too few photos, and dark or shiny surfaces. For shiny ones, "
    "monocular normal priors help most (scripts/datasets/mono_priors.py), for few photos "
    "`--pipeline.model.hull-init True`."
)
FOG_EXIT_CODE = 86
"""Exit code of a training that `stop_on_fog` ended."""
SOFT_EXIT_CODE = 87
"""Exit code of a training that `stop_on_soft` ended."""
ONE_LIGHT = (
    "This run learns PPISP without the appearance embedding (mini-mesh: train --fixed-light), which assumes one light "
    "fixed to the object: drop it for a turntable, flash, torch or a light that moved. "
)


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
    stop_on_fog: bool = False
    """End the training with exit code 86 (`FOG_EXIT_CODE`) instead of only warning when the surface is still a soft fog
    at step 2000, so that a caller can start it again with `hull_init`. Nothing is saved on the way out. Acts only where
    the warning does: hash-grid features with `anneal_end` from 1 to 5000."""
    stop_on_soft: bool = False
    """The same for every surface that the warning at step 2000 is about, fog or only softer than usual, with exit code
    87 (`SOFT_EXIT_CODE`): a caller can start it again with a monocular normal prior. It saves a checkpoint first, so
    that the caller can also go on with this training. With both options `stop_on_fog` decides about fog."""
    hull_init: bool = False
    """Start the SDF from the object's visual hull instead of the sphere: before the first step, carve the hull from
    the training images' `fg_mask` and fit the SDF to its signed distance. The hull only sets the start; no loss
    holds the surface to it afterwards (but see `hull_hold_steps`)."""
    hull_mask_tolerance: float = 0.1
    """Share of the views whose mask may miss a point of the hull, but at least one view. With 0 a single bad mask
    cuts the object."""
    hull_hold_steps: int = 0
    """Steps at the start of training, under `hull_init`, in which the photos train the colour and the background
    only, while a loss holds the SDF to the hull."""
    pbr_occlusion: bool = False
    """NeRO-style occlusion-aware lighting, needs sdf_field.appearance="pbr".

    Re-shades the composited surface point of every ray: the SDF is sphere traced along the reflection direction
    and a few cosine-weighted hemisphere directions; occluded fractions take light from an indirect-light MLP
    instead of the environment, so cavities and self-shadowing need no darker base colour."""
    pbr_occlusion_diffuse_directions: int = 4
    """Hemisphere directions traced per ray for diffuse ambient occlusion."""
    pbr_occlusion_steps: int = 16
    """Sphere-tracing steps per traced direction."""
    pbr_occlusion_offset: float = 0.02
    """Distance (scene units) along the normal at which tracing starts, to escape the surface it leaves."""
    pbr_occlusion_hit_eps: float = 0.005
    """SDF value (scene units) below which a traced ray counts as occluded; also the minimum step length."""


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

        self.hull: SDFGrid | None = None
        if self.config.hull_init and self.config.sdf_field.inside_outside:
            raise ValueError(
                "`hull_init` starts from an object seen from outside: set `sdf_field.inside_outside=False`."
            )
        if self.config.hull_hold_steps > 0 and not self.config.hull_init:
            raise ValueError("`hull_hold_steps` needs `hull_init`.")

        if self.config.pbr_occlusion:
            if self.config.sdf_field.appearance != "pbr":
                raise ValueError('`pbr_occlusion` needs `sdf_field.appearance="pbr"`.')
            self.indirect_light = IndirectLight()

    def get_param_groups(self) -> dict[str, list[Parameter]]:
        param_groups = super().get_param_groups()
        if self.config.pbr_occlusion:
            param_groups["fields"] += list(self.indirect_light.parameters())
        return param_groups

    def _foreground_weights(self, weights: TensorType, ray_samples: RaySamples) -> TensorType:
        """Rendering weights of the SDF field's samples. NeuS renders its background in a separate pass, so every
        sample belongs to the SDF; models that merge a background field into the same samples override this."""
        return weights

    def _scene_sdf(self, points: TensorType) -> TensorType:
        """SDF of the field at world points (N, 3) -> (N,)."""
        if self.field.spatial_distortion is not None:
            points = self.field.spatial_distortion(points)
        return self.field.forward_geonetwork(points)[:, 0]

    def _inside_traced_region(self, points: TensorType) -> TensorType:
        """Where a traced ray can still meet the object (N, 3) -> (N,) bool: the object bound's region when the
        collider samples only that (the SDF is never fitted outside it), else the foreground sphere of
        get_foreground_mask. A ray that leaves it sees the environment."""
        if isinstance(self.collider, ObjectCollider):
            return self.collider.signed_distance(points) < 0.0
        return points.norm(dim=-1) < 1.0

    def shade_surface(
        self, rgb: TensorType, field_outputs: dict, weights: TensorType, ray_samples: RaySamples, ray_bundle: RayBundle
    ) -> TensorType:
        """With `pbr_occlusion`, replace the foreground colour by deferred shading of the composited surface.

        Base colour, roughness, metallic, normal and position are composited along each ray; visibility comes from
        sphere tracing the SDF without gradients (NeRO stage 1). Unoccluded light comes from the field's environment
        light, occluded light from the indirect-light MLP, and the split-sum shading matches the field's.
        """
        if not self.config.pbr_occlusion:
            return rgb
        fg_weights = self._foreground_weights(weights, ray_samples)
        accumulation = fg_weights.sum(dim=-2)  # (rays, 1)
        surface_weights = fg_weights / accumulation.unsqueeze(-2).clamp_min(1e-6)  # (rays, samples, 1)

        def composite(values: TensorType) -> TensorType:
            return (surface_weights * values).sum(dim=-2)

        base = composite(srgb_to_linear(field_outputs["diffuse"]))
        roughness = composite(field_outputs["roughness"])
        metallic = composite(field_outputs["metallic"])
        normals = F.normalize(composite(field_outputs[FieldHeadNames.NORMAL]), dim=-1)
        points = composite(ray_samples.frustums.get_positions())
        view = -ray_bundle.directions
        reflected = reflect(view, normals)
        n_dot_v = (normals * view).sum(-1, keepdim=True).clamp(0.0, 1.0)

        with torch.no_grad():
            # A random spin per ray in training turns the fixed spiral into an unbiased estimate over steps.
            rotation = torch.rand_like(roughness) * (2.0 * math.pi) if self.training else None
            hemisphere = cosine_hemisphere_directions(normals, self.config.pbr_occlusion_diffuse_directions, rotation)
            directions = torch.cat([reflected.unsqueeze(1), hemisphere], dim=1)
            origins = (points + self.config.pbr_occlusion_offset * normals).unsqueeze(1).expand_as(directions)
            occluded = sphere_trace_occlusion(
                self._scene_sdf,
                origins.reshape(-1, 3),
                directions.reshape(-1, 3),
                num_steps=self.config.pbr_occlusion_steps,
                hit_eps=self.config.pbr_occlusion_hit_eps,
                min_step=self.config.pbr_occlusion_hit_eps,
                inside=self._inside_traced_region,
            ).view(*directions.shape[:-1], 1)
            specular_occlusion = occluded[:, 0].to(rgb.dtype)
            diffuse_occlusion = occluded[:, 1:].to(rgb.dtype).mean(dim=1)

        condition = None
        if self.field.config.use_appearance_embedding:
            condition = self.field.get_appearance_embedding(ray_bundle.camera_indices.squeeze(-1), roughness.shape[:-1])
        specular_kappa_inv = ggx_kappa_inv(roughness)
        diffuse_kappa_inv = torch.full_like(roughness, IRRADIANCE_KAPPA_INV)
        specular_light = torch.lerp(
            self.field.env_light(reflected, specular_kappa_inv, condition),
            self.indirect_light(points, reflected, specular_kappa_inv),
            specular_occlusion,
        )
        diffuse_light = torch.lerp(
            self.field.env_light(normals, diffuse_kappa_inv, condition),
            self.indirect_light(points, normals, diffuse_kappa_inv),
            diffuse_occlusion,
        )
        diffuse, specular = split_sum_shading(base, metallic, roughness, n_dot_v, specular_light, diffuse_light)
        shaded = linear_to_srgb(diffuse + specular).clamp(0.0, 1.0)

        # Swap the composited per-sample colour for the deferred one; the background term in `rgb` stays.
        rgb = rgb - (fg_weights * field_outputs[FieldHeadNames.RGB]).sum(dim=-2) + accumulation * shaded
        if not self.training:
            rgb = rgb.clamp(0.0, 1.0)
        return rgb

    def get_training_callbacks(
        self, training_callback_attributes: TrainingCallbackAttributes
    ) -> list[TrainingCallback]:
        callbacks = super().get_training_callbacks(training_callback_attributes)
        if self.config.hull_init:
            dataset = training_callback_attributes.pipeline.datamanager.train_dataset

            def start_from_hull(step: int) -> None:
                self.field.hold_sdf = step < self.config.hull_hold_steps
                if step == 0 or (self.field.hold_sdf and self.hull is None):
                    self.hull = self._carve_hull(dataset)
                if step == 0:
                    loss = fit_sdf(self.field, self.hull)
                    CONSOLE.log(f"SDF fitted to the visual hull, relative error {loss:.3f}")
                if not self.field.hold_sdf:
                    self.hull = None

            callbacks.append(
                TrainingCallback(
                    where_to_run=[TrainingCallbackLocation.BEFORE_TRAIN_ITERATION],
                    update_every_num_iters=1,
                    func=start_from_hull,
                )
            )

        if self.config.sdf_field.use_grid_feature and 0 < self.config.anneal_end <= 5000:  # the recipes measured
            weak = WEAK if type(self) is NeuSModel else FOG  # neus-facto's good runs reach down to 100

            def warn_if_soft(step: int) -> None:
                s_val = self.field.deviation_network.get_variance().item()
                if s_val < weak:
                    outlook = (
                        "still a soft fog, so the mesh will probably be unusable"
                        if s_val < FOG
                        else "softer than usual, so parts of the mesh may come out torn or dented"
                    )
                    one_light = self.config.use_ppisp and not self.config.sdf_field.use_appearance_embedding
                    CONSOLE.log(
                        f"[bold yellow]WARNING: at step {step} the surface is {outlook} (s_val {s_val:.0f}, "
                        f"usually above {weak:.0f}). {ONE_LIGHT if one_light else ''}{SOFT_SURFACE}"
                    )
                if s_val < FOG and self.config.stop_on_fog:
                    CONSOLE.log(f"Ending the training (stop_on_fog), exit code {FOG_EXIT_CODE}")
                    sys.exit(FOG_EXIT_CODE)
                if s_val < weak and self.config.stop_on_soft:
                    training_callback_attributes.save_checkpoint(step)
                    CONSOLE.log(f"Ending the training (stop_on_soft), exit code {SOFT_EXIT_CODE}")
                    sys.exit(SOFT_EXIT_CODE)

            callbacks.append(
                TrainingCallback(
                    where_to_run=[TrainingCallbackLocation.AFTER_TRAIN_ITERATION],
                    iters=(SHARPNESS_STEP,),
                    func=warn_if_soft,
                )
            )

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

        return callbacks

    def _carve_hull(self, dataset: InputDataset) -> SDFGrid:
        """Signed distance to the visual hull of the training images' masks, within the region the rays reach."""
        if "fg_mask" not in dataset[0]:
            raise ValueError("`hull_init` needs foreground masks (`fg_mask`) in the training data.")
        masks = [dataset[i]["fg_mask"][..., 0] > 0.5 for i in range(len(dataset))]
        return visual_hull_sdf(
            masks,
            dataset.cameras.to(self.device),
            tolerance=self.config.hull_mask_tolerance,
            region=self._inside_traced_region,
        )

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
        if self.training and self.field.hold_sdf:
            assert self.hull is not None
            loss_dict["hull_sdf_loss"] = HULL_HOLD_LOSS_MULT * sdf_grid_loss(self.field, self.hull, 1 << 14)

        return loss_dict

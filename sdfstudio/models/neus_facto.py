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
Implementation of VolSDF.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor as TensorType
from torch.nn import Parameter

from sdfstudio.cameras.rays import RayBundle, RaySamples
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
from sdfstudio.fields.density_fields import HashMLPDensityField
from sdfstudio.model_components.losses import distortion_loss, interlevel_loss_zip
from sdfstudio.model_components.ray_samplers import ProposalNetworkSampler
from sdfstudio.models.neus import NeuSModel, NeuSModelConfig
from sdfstudio.utils import colormaps


@dataclass
class NeuSFactoModelConfig(NeuSModelConfig):
    """UniSurf Model Config"""

    _target: type = field(default_factory=lambda: NeuSFactoModel)
    num_proposal_samples_per_ray: tuple[int, ...] = (256, 96)
    """Number of samples per ray for the proposal network."""
    num_neus_samples_per_ray: int = 48
    """Number of samples per ray for the nerf network."""
    proposal_update_every: int = 5
    """Sample every n steps after the warmup"""
    proposal_warmup: int = 5000
    """Scales n from 1 to proposal_update_every over this many steps"""
    num_proposal_iterations: int = 2
    """Number of proposal network iterations."""
    use_same_proposal_network: bool = False
    """Use the same proposal network. Otherwise use different ones."""
    proposal_net_args_list: list[dict] = field(
        default_factory=lambda: [
            {"hidden_dim": 16, "log2_hashmap_size": 17, "num_levels": 5, "max_res": 64},
            {
                "hidden_dim": 16,
                "log2_hashmap_size": 17,
                "num_levels": 5,
                "max_res": 256,
            },
        ]
    )
    """Arguments for the proposal density fields."""
    interlevel_loss_mult: float = 1.0
    """Proposal loss multiplier."""
    distortion_loss_mult: float = 0.0
    """Distortion loss multiplier (Mip-NeRF 360 style)."""
    use_proposal_weight_anneal: bool = True
    """Whether to use proposal weight annealing."""
    proposal_weights_anneal_slope: float = 10.0
    """Slope of the annealing function for the proposal weights."""
    proposal_weights_anneal_max_num_iters: int = 1000
    """Max num iterations for the annealing function."""
    use_single_jitter: bool = True
    """Whether use single jitter or not for the proposal networks."""
    use_anneal_beta: bool = False
    """whether to anneal beta of neus or not similar to bakedsdf"""
    beta_anneal_max_num_iters: int = 1000_000
    """max num iterations for the annealing function of beta"""
    beta_anneal_init: float = 0.05
    """initial beta for annealing function"""
    beta_anneal_end: float = 0.0002
    """final beta for annealing function"""
    # TODO move to base model config since it can be used in all models
    enable_progressive_hash_encoding: bool = False
    """whether to use progressive hash encoding"""
    enable_numerical_gradients_schedule: bool = False
    """whether to use numerical gradients delta schedule"""
    enable_curvature_loss_schedule: bool = False
    """whether to use curvature loss weight schedule"""
    curvature_loss_multi: float = 0.0
    """curvature loss weight"""
    curvature_loss_warmup_steps: int = 20_000
    """curvature loss warmup steps"""
    level_init: int = 4
    """initial level of multi-resolution hash encoding"""
    steps_per_level: int = 10_000
    """steps per level of multi-resolution hash encoding"""
    pbr_ndf_specular_loss_mult: float = 0.0
    """PBR-NeRF NDF-weighted specular loss (Wu et al., CVPR 2025), needs sdf_field.color_model="pbr".

    The paper's softmax over incident directions sums to one and its diffuse lobe does not depend on the direction,
    so the loss is exactly a penalty on the diffuse lobe; it is applied as the weight-composited mean of
    (1 - metallic) * base colour (linear). The paper's settings correspond to about 6e-4 (synthetic) and 1.2e-5
    (DTU) on this scale. Pushes highlights out of the base colour and into the specular lobe."""
    pbr_occlusion: bool = False
    """NeRO-style occlusion-aware lighting, needs sdf_field.color_model="pbr".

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
    background_past_object: bool = False
    """With the object collider, render the background field where each ray leaves the object's box, from there
    to `far_plane_bg`, with the transmittance the SDF leaves. Photo backgrounds then need no geometry inside the
    box. Off, rays end at the box and the remainder is `background_color`, which suits cut-outs."""


class NeuSFactoModel(NeuSModel):
    """NeuS facto model

    Args:
        config: NeuS configuration to instantiate model
    """

    config: NeuSFactoModelConfig

    def populate_modules(self):
        """Set the fields and modules."""
        super().populate_modules()
        model_device = str(self.kwargs.get("device") or "")

        self.density_fns = []
        if (self.config.pbr_occlusion or self.config.pbr_ndf_specular_loss_mult > 0.0) and (
            self.config.sdf_field.color_model != "pbr"
        ):
            raise ValueError("`pbr_occlusion` and `pbr_ndf_specular_loss_mult` need `sdf_field.color_model='pbr'`.")
        if self.config.pbr_occlusion:
            self.indirect_light = IndirectLight()
        if self.config.background_past_object and (
            self.scene_box.collider_type != "object" or self.config.background_model == "none"
        ):
            raise ValueError("`background_past_object` needs the object collider and a background model.")
        num_prop_nets = self.config.num_proposal_iterations
        # Build the proposal network(s)
        self.proposal_networks = torch.nn.ModuleList()
        if self.config.use_same_proposal_network:
            assert len(self.config.proposal_net_args_list) == 1, "Only one proposal network is allowed."
            prop_net_args = self.config.proposal_net_args_list[0]
            network = HashMLPDensityField(
                self.scene_box.aabb,
                spatial_distortion=self.scene_contraction,
                device=model_device,
                **prop_net_args,
            )
            self.proposal_networks.append(network)
            self.density_fns.extend([network.density_fn for _ in range(num_prop_nets)])
        else:
            for i in range(num_prop_nets):
                prop_net_args = self.config.proposal_net_args_list[min(i, len(self.config.proposal_net_args_list) - 1)]
                network = HashMLPDensityField(
                    self.scene_box.aabb,
                    spatial_distortion=self.scene_contraction,
                    device=model_device,
                    **prop_net_args,
                )
                self.proposal_networks.append(network)
            self.density_fns.extend([network.density_fn for network in self.proposal_networks])

        # update proposal network every iterations
        def update_schedule(step):
            return -1

        self.proposal_sampler = ProposalNetworkSampler(
            num_nerf_samples_per_ray=self.config.num_neus_samples_per_ray,
            num_proposal_samples_per_ray=self.config.num_proposal_samples_per_ray,
            num_proposal_network_iterations=self.config.num_proposal_iterations,
            # the object collider's segments are short and bounded: the disparity spacing for unbounded
            # scenes would crowd the samples towards the camera
            use_uniform_sampler=self.scene_box.collider_type == "object",
            single_jitter=self.config.use_single_jitter,
            update_sched=update_schedule,
        )

    def get_param_groups(self) -> dict[str, list[Parameter]]:
        param_groups = super().get_param_groups()
        param_groups["proposal_networks"] = list(self.proposal_networks.parameters())
        if self.config.pbr_occlusion:
            param_groups["fields"] += list(self.indirect_light.parameters())
        return param_groups

    def _foreground_weights(self, weights: TensorType, ray_samples: RaySamples) -> TensorType:
        """Rendering weights of the SDF field's samples, without those the background model owns."""
        if self.config.background_model == "none":
            return weights
        return weights * self.get_foreground_mask(ray_samples)

    def _scene_sdf(self, points: TensorType) -> TensorType:
        """SDF of the field at world points (N, 3) -> (N,)."""
        if self.field.spatial_distortion is not None:
            points = self.field.spatial_distortion(points)
        return self.field.forward_geonetwork(points)[:, 0]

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
                # Radius of the foreground sphere (get_foreground_mask): rays leaving it see the environment.
                max_radius=1.0,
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

        if self.config.use_proposal_weight_anneal:
            # anneal the weights of the proposal network before doing PDF sampling
            N = self.config.proposal_weights_anneal_max_num_iters

            def set_anneal(step):
                # https://arxiv.org/pdf/2111.12077.pdf eq. 18
                train_frac = np.clip(step / N, 0, 1)

                def bias(x, b):
                    return (b * x) / ((b - 1) * x + 1)

                anneal = bias(train_frac, self.config.proposal_weights_anneal_slope)
                self.proposal_sampler.set_anneal(anneal)

            callbacks.append(
                TrainingCallback(
                    where_to_run=[TrainingCallbackLocation.BEFORE_TRAIN_ITERATION],
                    update_every_num_iters=1,
                    func=set_anneal,
                )
            )
            callbacks.append(
                TrainingCallback(
                    where_to_run=[TrainingCallbackLocation.AFTER_TRAIN_ITERATION],
                    update_every_num_iters=1,
                    func=self.proposal_sampler.step_cb,
                )
            )

        if self.config.use_anneal_beta:
            # anneal the beta of volsdf before each training iterations
            M = self.config.beta_anneal_max_num_iters
            beta_init = self.config.beta_anneal_init
            beta_end = self.config.beta_anneal_end

            def set_beta(step):
                # bakedsdf's beta schedule adapted to neus
                train_frac = np.clip(step / M, 0, 1)
                beta = beta_init / (1 + (beta_init - beta_end) / beta_end * (train_frac**0.8))
                beta = np.log(1.0 / beta) / 10.0
                self.field.deviation_network.variance.data[...] = beta

            callbacks.append(
                TrainingCallback(
                    where_to_run=[TrainingCallbackLocation.BEFORE_TRAIN_ITERATION],
                    update_every_num_iters=1,
                    func=set_beta,
                )
            )

        # read the hash encoding parameters from field
        level_init = self.config.level_init
        # schedule the delta in numerical gradients computation
        max_res = self.field.max_res
        base_res = self.field.base_res
        growth_factor = self.field.growth_factor

        steps_per_level = self.config.steps_per_level

        init_delta = 1.0 / base_res
        1.0 / max_res

        # compute the delta based on level
        if self.config.enable_numerical_gradients_schedule:

            def set_delta(step):
                delta = 1.0 / (base_res * growth_factor ** (step / steps_per_level))
                delta = max(1.0 / (4.0 * max_res), delta)
                self.field.set_numerical_gradients_delta(
                    delta * 4.0
                )  # TODO because we divide 4 to normalize points to [0, 1]

            callbacks.append(
                TrainingCallback(
                    where_to_run=[TrainingCallbackLocation.BEFORE_TRAIN_ITERATION],
                    update_every_num_iters=1,
                    func=set_delta,
                )
            )

        # schedule the current level of multi-resolution hash encoding
        if self.config.enable_progressive_hash_encoding:

            def set_mask(step):
                # TODO make this consistent with delta schedule
                level = int(step / steps_per_level) + 1
                level = max(level, level_init)
                self.field.update_mask(level)

            callbacks.append(
                TrainingCallback(
                    where_to_run=[TrainingCallbackLocation.BEFORE_TRAIN_ITERATION],
                    update_every_num_iters=1,
                    func=set_mask,
                )
            )
        # schedule the curvature loss weight
        # linear warmup for 5000 steps to 5e-4 and then decay as delta
        self.curvature_loss_multi_factor = 1.0
        if self.config.enable_curvature_loss_schedule:

            def set_curvature_loss_mult_factor(step):
                if step < self.config.curvature_loss_warmup_steps:
                    factor = step / self.config.curvature_loss_warmup_steps
                else:
                    delta = 1.0 / (
                        base_res * growth_factor ** ((step - self.config.curvature_loss_warmup_steps) / steps_per_level)
                    )
                    delta = max(1.0 / (max_res * 10.0), delta)
                    factor = delta / init_delta

                self.curvature_loss_multi_factor = factor

            callbacks.append(
                TrainingCallback(
                    where_to_run=[TrainingCallbackLocation.BEFORE_TRAIN_ITERATION],
                    update_every_num_iters=1,
                    func=set_curvature_loss_mult_factor,
                )
            )

        # TODO switch to analytic gradients after delta is small enough?

        return callbacks

    def sample_and_forward_field(self, ray_bundle: RayBundle):
        ray_samples, weights_list, ray_samples_list = self.proposal_sampler(ray_bundle, density_fns=self.density_fns)

        field_outputs = self.field(ray_samples, return_alphas=True)

        # The merge replaces samples outside the unit sphere, and the object collider keeps every sample of a
        # ray that meets the box inside it: with the background behind the box the merge would only cost a
        # background pass over all samples.
        if self.config.background_model != "none" and not self.config.background_past_object:
            field_outputs = self.forward_background_field_and_merge(ray_samples, field_outputs)

        alphas = field_outputs[FieldHeadNames.ALPHA]
        if not torch.isfinite(alphas).all():
            print(f"WARNING: alphas are not finite: {alphas}")
        weights = ray_samples.get_weights_from_alphas(alphas)

        weights_list.append(weights)
        ray_samples_list.append(ray_samples)

        samples_and_field_outputs = {
            "ray_samples": ray_samples,
            "field_outputs": field_outputs,
            "weights": weights,
            "weights_list": weights_list,
            "ray_samples_list": ray_samples_list,
        }
        if self.config.background_past_object:
            # what the box lets through; get_outputs renders the background field behind it
            samples_and_field_outputs["bg_transmittance"] = (1.0 - weights.sum(dim=-2)).clamp_min(0.0)
        return samples_and_field_outputs

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        loss_dict = super().get_loss_dict(outputs, batch, metrics_dict)

        if self.training:
            loss_dict["interlevel_loss"] = self.config.interlevel_loss_mult * interlevel_loss_zip(
                outputs["weights_list"], outputs["ray_samples_list"]
            )

            # distortion loss as in mip-NeRF 360 / nerfacto
            if self.config.distortion_loss_mult > 0.0:
                assert metrics_dict is not None and "distortion" in metrics_dict
                loss_dict["distortion_loss"] = self.config.distortion_loss_mult * metrics_dict["distortion"]

        # curvature loss
        if self.training and self.config.curvature_loss_multi > 0.0:
            delta = self.field.numerical_gradients_delta
            centered_sdf = outputs["field_outputs"][FieldHeadNames.SDF]
            sourounding_sdf = outputs["field_outputs"]["sampled_sdf"]

            sourounding_sdf = sourounding_sdf.reshape(centered_sdf.shape[:2] + (3, 2))

            # (a - b)/d - (b -c)/d = (a + c - 2b)/d
            # ((a - b)/d - (b -c)/d)/d = (a + c - 2b)/(d*d)
            curvature = (sourounding_sdf.sum(dim=-1) - 2 * centered_sdf) / (delta * delta)
            loss_dict["curvature_loss"] = (
                torch.abs(curvature).mean() * self.config.curvature_loss_multi * self.curvature_loss_multi_factor
            )

        if self.training and self.config.pbr_ndf_specular_loss_mult > 0.0:
            field_outputs = outputs["field_outputs"]
            diffuse_lobe = (1.0 - field_outputs["metallic"]) * srgb_to_linear(field_outputs["diffuse"])
            fg_weights = self._foreground_weights(outputs["weights"], outputs["ray_samples"])
            loss_dict["pbr_ndf_specular_loss"] = (
                self.config.pbr_ndf_specular_loss_mult * (fg_weights * diffuse_lobe).sum(dim=-2).mean()
            )

        return loss_dict

    def get_metrics_dict(self, outputs, batch) -> dict:
        metrics_dict = super().get_metrics_dict(outputs, batch)

        if self.training:
            # training statistics
            metrics_dict["activated_encoding"] = self.field.hash_encoding_mask.mean().item()
            metrics_dict["numerical_gradients_delta"] = self.field.numerical_gradients_delta
            metrics_dict["curvature_loss_multi"] = self.curvature_loss_multi_factor * self.config.curvature_loss_multi

            # distortion loss over proposal + main samples
            if self.config.distortion_loss_mult > 0.0:
                metrics_dict["distortion"] = distortion_loss(
                    outputs["weights_list"],
                    outputs["ray_samples_list"],
                )

        return metrics_dict

    def get_image_metrics_and_images(
        self, outputs: dict[str, torch.Tensor], batch: dict[str, Any]
    ) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
        metrics_dict, images_dict = super().get_image_metrics_and_images(outputs, batch)
        for i in range(self.config.num_proposal_iterations):
            key = f"prop_depth_{i}"
            prop_depth_i = colormaps.apply_depth_colormap(
                outputs[key],
                accumulation=outputs["accumulation"],
            )
            images_dict[key] = prop_depth_i

        return metrics_dict, images_dict

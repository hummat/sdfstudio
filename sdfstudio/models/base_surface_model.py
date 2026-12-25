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
Implementation of Base surface model.
"""

from __future__ import annotations

import warnings
from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import torch
from rich.console import Console
from torch import Tensor as TensorType
from torch.nn import Parameter
from torchmetrics.functional.image import structural_similarity_index_measure
from torchmetrics.image import PeakSignalNoiseRatio
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from sdfstudio.cameras.rays import RayBundle, RaySamples
from sdfstudio.engine.callbacks import TrainingCallback, TrainingCallbackAttributes, TrainingCallbackLocation
from sdfstudio.field_components.encodings import NeRFEncoding
from sdfstudio.field_components.field_heads import FieldHeadNames
from sdfstudio.field_components.spatial_distortions import SceneContraction
from sdfstudio.fields.nerfacto_field import TCNN_EXISTS as NERFACTO_TCNN_EXISTS
from sdfstudio.fields.nerfacto_field import TCNNNerfactoField
from sdfstudio.fields.sdf_field import SDFFieldConfig, active_hash_levels
from sdfstudio.fields.vanilla_nerf_field import NeRFField
from sdfstudio.model_components.lib_ppisp import PPISP
from sdfstudio.model_components.losses import (
    LOSSES,
    S3IM,
    L1Loss,
    MSELoss,
    MultiViewLoss,
    ScaleAndShiftInvariantLoss,
    SensorDepthLoss,
    censor_clipped,
    compute_scale_and_shift,
    gain_aligned_l1_loss,
    linear_decay,
    monosdf_normal_loss,
    orientation_loss,
)
from sdfstudio.model_components.patch_warping import PatchWarping
from sdfstudio.model_components.ray_samplers import LinearDisparitySampler
from sdfstudio.model_components.renderers import (
    AccumulationRenderer,
    DepthRenderer,
    RGBRenderer,
    SemanticRenderer,
)
from sdfstudio.model_components.scene_colliders import (
    AABBBoxCollider,
    NearFarCollider,
    ObjectCollider,
    SphereCollider,
)
from sdfstudio.models.base_model import Model, ModelConfig
from sdfstudio.utils import colormaps
from sdfstudio.utils.colors import get_color

CONSOLE = Console(width=120)


@dataclass
class SurfaceModelConfig(ModelConfig):
    """Nerfacto Model Config"""

    _target: type = field(default_factory=lambda: SurfaceModel)
    near_plane: float = 0.05
    """How far along the ray to start sampling."""
    far_plane: float = 4.0
    """How far along the ray to stop sampling."""
    far_plane_bg: float = 1000.0
    """How far along the ray to stop sampling of the background model."""
    background_color: Literal["random", "last_sample", "white", "black"] = "black"
    """Whether to randomize the background color."""
    use_average_appearance_embedding: bool = False
    """Whether to use average appearance embedding or zeros for inference."""
    use_ppisp: bool = False
    """Whether to learn each training photo's exposure and white balance, and the camera's response curve (PPISP,
    https://arxiv.org/abs/2601.18336), applied to the rendered colour in training only. Renders and exports show the
    scene at the photos' average exposure and white balance. For photos of one camera; needs a "ppisp" optimizer."""
    eikonal_loss_mult: float = 0.1
    """Eikonal loss multiplier."""
    background: Literal["masked", "photo"] = "masked"
    """What surrounds the object in the training images.

    - "masked": the object on a plain background; with `fg_mask` in the data, the mask loss pulls the object's
      rendered opacity onto the mask.
    - "photo": the unmasked photo. The background model renders it behind the object (neus-facto under the object
      collider: from where each ray leaves the object's box) and the mask loss is off. Needs a background model.
    """
    fg_mask_loss_mult: Optional[float] = None
    """Foreground mask loss multiplier; None takes the default of `background` (masked 0.01, photo 0)."""
    mono_normal_loss_mult: float = 0.0
    """Monocular normal consistency loss multiplier."""
    mono_normal_decay_end: int = 0
    """Step at which the normal prior's weight, falling linearly from its full value at step 0, reaches 0, so the
    prior shapes the surface early and photometry alone refines it late. 0 keeps the weight constant."""
    mono_depth_loss_mult: float = 0.0
    """Monocular depth consistency loss multiplier."""
    patch_warp_loss_mult: float = 0.0
    """Multi-view consistency warping loss multiplier."""
    patch_size: int = 11
    """Multi-view consistency warping loss patch size."""
    patch_warp_angle_thres: float = 0.3
    """Threshold for valid homograph of multi-view consistency warping loss"""
    min_patch_variance: float = 0.01
    """Threshold for minimal patch variance"""
    topk: int = 4
    """Number of minimal patch consistency selected for training"""
    sensor_depth_truncation: float = 0.015
    """Sensor depth trunction, default value is 0.015 which means 5cm with a rough scale value 0.3 (0.015 = 0.05 * 0.3)"""
    sensor_depth_l1_loss_mult: float = 0.0
    """Sensor depth L1 loss multiplier."""
    sensor_depth_freespace_loss_mult: float = 0.0
    """Sensor depth free space loss multiplier."""
    sensor_depth_sdf_loss_mult: float = 0.0
    """Sensor depth sdf loss multiplier."""
    sparse_points_sdf_loss_mult: float = 0.0
    """sparse point sdf loss multiplier"""
    sparse_points_sdf_decay_end: int = 0
    """Step at which the sparse point sdf loss's weight, falling linearly from its full value at step 0, reaches 0.
    0 keeps the weight constant."""
    s3im_loss_mult: float = 0.0
    """S3IM loss multiplier."""
    s3im_kernel_size: int = 4
    """S3IM kernel size."""
    s3im_stride: int = 4
    """S3IM stride."""
    s3im_repeat_time: int = 10
    """S3IM repeat time."""
    s3im_patch_height: int = 32
    """S3IM virtual patch height."""
    rgb_loss_type: Literal["L1", "MSE", "Huber"] = "L1"
    """Which per-pixel RGB reconstruction loss to use."""
    rgb_clip_level: Optional[float] = None
    """Ground-truth channels at or above this level (sRGB in [0, 1]; 1.0 is 8-bit 255) count as clipped highlights,
    known only to be at least this bright: the rgb loss there penalises only predictions below the level. Off when
    unset. The rendered colour is clamped to 1, so a level of 1.0 changes nothing; set it where the camera's
    highlights start to saturate, e.g. 250/255."""
    iid_priors: Literal["none", "roughness", "all"] = "none"
    """Intrinsic-image priors from `iid_path` in the data, each an L1 over the pixels the prior marks valid.

    - "roughness": the rendered roughness towards the prior's; needs `sdf_field.appearance` "reflective" or "pbr".
    - "all": also the base colour towards the albedo after matching its per-channel gain (the base colour's scale
      is tied to the unknown light), and the metallic towards the prior's; needs "pbr".
    """
    iid_loss_mult: float = 0.1
    """Weight of each intrinsic-image prior term."""
    enable_progressive_hash_encoding: bool = False
    """Coarse-to-fine hash grid (Neuralangelo): train with the first `level_init` levels and switch level l on at
    step (l - 1) * steps_per_level; switched-off levels feed zeros to the SDF network. Needs
    sdf_field.encoding_type hash."""
    level_init: int = 4
    """Hash grid levels on from the first step under enable_progressive_hash_encoding."""
    steps_per_level: int = 5000
    """Steps per hash grid level; paces all three coarse-to-fine schedules."""
    enable_numerical_gradients_schedule: bool = False
    """Shrink the numerical-gradient step with the cell size of the finest hash level reached (needs
    sdf_field.use_numerical_gradients)."""
    curvature_loss_multi: float = 0.0
    """Weight of the finite-difference curvature loss (needs sdf_field.use_numerical_gradients)."""
    enable_curvature_loss_schedule: bool = False
    """Raise the curvature weight linearly over curvature_loss_warmup_steps, then shrink it with the hash cell size."""
    curvature_loss_warmup_steps: int = 5000
    """Warmup steps of the curvature weight under enable_curvature_loss_schedule."""
    use_anneal_beta: bool = False
    """Shrink beta, the width of the SDF-to-opacity conversion (the Laplace scale of the VolSDF methods, 1 / s_val of
    the NeuS methods), on BakedSDF's schedule instead of learning it. UniSurf has no such width."""
    beta_anneal_max_num_iters: int = 1000_000
    """Step at which beta reaches beta_anneal_end."""
    beta_anneal_init: float = 0.05
    """Beta at step 0 under use_anneal_beta."""
    beta_anneal_end: float = 0.0002
    """Beta from step beta_anneal_max_num_iters on under use_anneal_beta."""
    sdf_field: SDFFieldConfig = field(default_factory=SDFFieldConfig)
    """Config for SDF Field"""
    background_model: Literal["grid", "mlp", "none"] = "mlp"
    """background models"""
    num_samples_outside: int = 32
    """Number of samples outside the bounding sphere for backgound"""
    periodic_tvl_mult: float = 0.0
    """Total variational loss mutliplier"""
    orientation_loss_mult: float = 0.0
    """Orientation loss multiplier. Penalizes backfacing normals on visible surfaces (Ref-NeRF-style)."""
    overwrite_near_far_plane: bool = False
    """whether to use near and far collider from command line"""
    auto_near_far_plane: bool = False
    """Whether to derive near/far collider planes from dataparser camera-distance metadata."""
    auto_near_plane_margin: float = 0.8
    """Multiplier applied to the dataparser near camera-distance bound."""
    auto_far_plane_margin: float = 1.2
    """Multiplier applied to the dataparser far camera-distance bound."""
    auto_near_plane_min: float = 0.01
    """Lower clamp for automatically derived near planes."""
    scene_contraction_norm: Literal["inf", "l2"] = "inf"
    """Which norm to use for the scene contraction."""

    def get_fg_mask_loss_mult(self) -> float:
        """The foreground mask loss weight in effect: fg_mask_loss_mult if set, else the background's default."""
        if self.fg_mask_loss_mult is not None:
            return self.fg_mask_loss_mult
        return 0.0 if self.background == "photo" else 0.01


class SurfaceModel(Model):
    """Base surface model

    Args:
        config: Base surface model configuration to instantiate model
    """

    config: SurfaceModelConfig
    # The coarse-to-fine schedules in grid cells of the finest active level: the numerical-gradient step is
    # delta_scale cells, but no fewer than delta_scale * delta_min_cells cells of the finest level; the curvature
    # weight shrinks with the cell size down to curvature_min_cells of the finest level. These are the values
    # neus-facto and bakedangelo were published with; Neuralangelo's own differ.
    delta_scale: float = 4.0
    delta_min_cells: float = 0.25
    curvature_min_cells: float = 0.1
    # False in models whose own parameter groups and losses leave PPISP untrained
    supports_ppisp: bool = True

    def populate_modules(self):
        """Set the fields and modules."""
        super().populate_modules()
        if self.config.use_ppisp and not self.supports_ppisp:
            raise ValueError(f"`use_ppisp`: {type(self).__name__} does not train PPISP; use neus-facto or neus-grid.")
        if self.config.background == "photo" and self.config.background_model == "none":
            raise ValueError('`background="photo"` needs a background model.')
        appearance = self.config.sdf_field.appearance
        if self.config.iid_priors == "roughness" and appearance == "radiance":
            raise ValueError('`iid_priors="roughness"` needs `sdf_field.appearance` "reflective" or "pbr".')
        if self.config.iid_priors == "all" and appearance != "pbr":
            raise ValueError('`iid_priors="all"` needs `sdf_field.appearance="pbr"`.')
        # factors on mono_normal_loss_mult, sparse_points_sdf_loss_mult and curvature_loss_multi, set each step by
        # their schedules
        self.mono_normal_scale = 1.0
        self.sparse_points_sdf_scale = 1.0
        self.curvature_loss_multi_factor = 1.0

        if self.config.scene_contraction_norm == "inf":
            order = float("inf")
        elif self.config.scene_contraction_norm == "l2":
            order = None
        else:
            raise ValueError("Invalid scene contraction norm")

        self.scene_contraction = SceneContraction(order=order)
        # Can we also use contraction for sdf?
        # Fields
        self.field = self.config.sdf_field.setup(
            aabb=self.scene_box.aabb,
            spatial_distortion=self.scene_contraction,
            num_images=self.num_train_data,
            use_average_appearance_embedding=self.config.use_average_appearance_embedding,
            device=self.kwargs.get("device"),
        )
        if self.config.enable_progressive_hash_encoding:
            self.field.save_hash_level_mask(self.config.level_init)
        if self.config.use_anneal_beta:
            # frozen rather than left out of the param groups, so optimizer states of older checkpoints still load
            self.field.laplace_density.beta.requires_grad_(False)
            self.field.deviation_network.variance.requires_grad_(False)

        # Collider
        if self.scene_box.collider_type == "near_far":
            self.collider = NearFarCollider(near_plane=self.scene_box.near, far_plane=self.scene_box.far)
        elif self.scene_box.collider_type == "box":
            self.collider = AABBBoxCollider(self.scene_box, near_plane=self.scene_box.near)
        elif self.scene_box.collider_type == "sphere":
            # TODO do we also use near if the ray don't intersect with the sphere
            self.collider = SphereCollider(radius=self.scene_box.radius, soft_intersection=True)
        elif self.scene_box.collider_type == "object":
            # radius 1: the foreground sphere of get_foreground_mask
            self.collider = ObjectCollider(self.scene_box.object_rotation, self.scene_box.object_half_extents)
        else:
            raise NotImplementedError

        # the object's bounds are per ray and tighter than camera-distance planes
        if self.config.auto_near_far_plane and self.scene_box.collider_type != "object":
            metadata = self.kwargs.get("metadata", {})
            camera_distance_bounds = metadata.get("camera_distance_bounds") if isinstance(metadata, Mapping) else None
            if (
                isinstance(camera_distance_bounds, Mapping)
                and "near_plane" in camera_distance_bounds
                and "far_plane" in camera_distance_bounds
            ):
                near_plane = max(
                    self.config.auto_near_plane_min,
                    float(camera_distance_bounds["near_plane"]) * self.config.auto_near_plane_margin,
                )
                far_plane = float(camera_distance_bounds["far_plane"]) * self.config.auto_far_plane_margin
                far_plane = max(far_plane, near_plane + 1e-6)
                self.collider = NearFarCollider(near_plane=near_plane, far_plane=far_plane)

        # command line near and far has highest priority
        if self.config.overwrite_near_far_plane:
            self.collider = NearFarCollider(near_plane=self.config.near_plane, far_plane=self.config.far_plane)

        # background model
        background_model = self.config.background_model
        model_device = str(self.kwargs.get("device") or "")
        if background_model == "grid" and (not NERFACTO_TCNN_EXISTS or not model_device.startswith("cuda")):
            warnings.warn(
                "background_model='grid' requested but TCNN is unavailable or device is not CUDA; "
                "falling back to background_model='mlp'.",
                RuntimeWarning,
                stacklevel=2,
            )
            background_model = "mlp"

        if background_model == "grid":
            self.field_background = TCNNNerfactoField(
                self.scene_box.aabb,
                spatial_distortion=self.scene_contraction,
                num_images=self.num_train_data,
                use_average_appearance_embedding=self.config.use_average_appearance_embedding,
            )
        elif background_model == "mlp":
            position_encoding = NeRFEncoding(
                in_dim=3,
                num_frequencies=10,
                min_freq_exp=0.0,
                max_freq_exp=9.0,
                include_input=True,
            )
            direction_encoding = NeRFEncoding(
                in_dim=3,
                num_frequencies=4,
                min_freq_exp=0.0,
                max_freq_exp=3.0,
                include_input=True,
            )

            self.field_background = NeRFField(
                position_encoding=position_encoding,
                direction_encoding=direction_encoding,
                spatial_distortion=self.scene_contraction,
            )
        else:
            # dummy background model
            self.field_background = Parameter(torch.ones(1), requires_grad=False)

        self.sampler_bg = LinearDisparitySampler(num_samples=self.config.num_samples_outside)
        if self.config.use_ppisp:
            self.ppisp = PPISP(self.num_train_data)

        # renderers
        background_color = (
            get_color(self.config.background_color)
            if self.config.background_color in {"white", "black"}
            else self.config.background_color
        )
        self.renderer_rgb = RGBRenderer(background_color=background_color)
        self.renderer_accumulation = AccumulationRenderer()
        self.renderer_depth = DepthRenderer(method="expected")
        self.renderer_normal = SemanticRenderer()
        # patch warping
        self.patch_warping = PatchWarping(
            patch_size=self.config.patch_size,
            valid_angle_thres=self.config.patch_warp_angle_thres,
        )

        # losses
        self.rgb_loss = LOSSES.get(self.config.rgb_loss_type, L1Loss)()
        self.s3im_loss = S3IM(
            s3im_kernel_size=self.config.s3im_kernel_size,
            s3im_stride=self.config.s3im_stride,
            s3im_repeat_time=self.config.s3im_repeat_time,
            s3im_patch_height=self.config.s3im_patch_height,
        )

        self.eikonal_loss = MSELoss()
        self.depth_loss = ScaleAndShiftInvariantLoss(alpha=0.5, scales=1)
        self.patch_loss = MultiViewLoss(
            patch_size=self.config.patch_size,
            topk=self.config.topk,
            min_patch_variance=self.config.min_patch_variance,
        )
        self.sensor_depth_loss = SensorDepthLoss(truncation=self.config.sensor_depth_truncation)

        # metrics
        self.psnr = PeakSignalNoiseRatio(data_range=1.0)
        self.ssim = structural_similarity_index_measure
        self.lpips = LearnedPerceptualImagePatchSimilarity()

    def get_training_callbacks(
        self, training_callback_attributes: TrainingCallbackAttributes
    ) -> list[TrainingCallback]:
        callbacks = super().get_training_callbacks(training_callback_attributes)
        schedules = []
        if self.config.mono_normal_decay_end > 0:

            def set_mono_normal_scale(step: int) -> None:
                self.mono_normal_scale = linear_decay(step, self.config.mono_normal_decay_end)

            schedules.append(set_mono_normal_scale)
        if self.config.use_anneal_beta:
            beta_init, beta_end = self.config.beta_anneal_init, self.config.beta_anneal_end

            def set_beta(step: int) -> None:
                # BakedSDF's schedule
                train_frac = min(step / self.config.beta_anneal_max_num_iters, 1.0)
                self.field.set_beta(beta_init / (1 + (beta_init - beta_end) / beta_end * train_frac**0.8))

            schedules.append(set_beta)
        if self.config.sparse_points_sdf_decay_end > 0:

            def set_sparse_points_sdf_scale(step: int) -> None:
                self.sparse_points_sdf_scale = linear_decay(step, self.config.sparse_points_sdf_decay_end)

            schedules.append(set_sparse_points_sdf_scale)
        schedules += self._coarse_to_fine_schedules()
        callbacks += [
            TrainingCallback(
                where_to_run=[TrainingCallbackLocation.BEFORE_TRAIN_ITERATION], update_every_num_iters=1, func=func
            )
            for func in schedules
        ]
        return callbacks

    def _coarse_to_fine_schedules(self) -> list:
        """Per-step functions of Neuralangelo's coarse-to-fine schedules that are on, all paced by steps_per_level:
        active hash levels, numerical-gradient step and curvature weight."""
        config = self.config
        schedules = []
        if config.enable_progressive_hash_encoding:

            def set_mask(step: int) -> None:
                self.field.update_mask(active_hash_levels(step, config.level_init, config.steps_per_level))

            schedules.append(set_mask)
        if not (config.enable_numerical_gradients_schedule or config.enable_curvature_loss_schedule):
            return schedules

        base_res, growth_factor, max_res = self.field.base_res, self.field.growth_factor, self.field.max_res

        def cell_size(step: float) -> float:
            """Cell size of the finest hash level reached at STEP, continuous in the step."""
            return 1.0 / (base_res * growth_factor ** (step / config.steps_per_level))

        if config.enable_numerical_gradients_schedule:

            def set_delta(step: int) -> None:
                self.field.set_numerical_gradients_delta(
                    self.delta_scale * max(cell_size(step), self.delta_min_cells / max_res)
                )

            schedules.append(set_delta)
        if config.enable_curvature_loss_schedule:
            warmup = config.curvature_loss_warmup_steps

            def set_curvature_loss_multi_factor(step: int) -> None:
                if step < warmup:
                    self.curvature_loss_multi_factor = step / warmup
                else:
                    self.curvature_loss_multi_factor = (
                        max(cell_size(step - warmup), self.curvature_min_cells / max_res) * base_res
                    )

            schedules.append(set_curvature_loss_multi_factor)
        return schedules

    def get_curvature_loss(self, outputs: dict) -> TensorType:
        """Mean absolute Laplacian of the SDF at the samples, from the central differences the numerical gradients
        sampled."""
        delta = self.field.numerical_gradients_delta
        centered_sdf = outputs["field_outputs"][FieldHeadNames.SDF]
        surrounding_sdf = outputs["field_outputs"]["sampled_sdf"].reshape(centered_sdf.shape[:2] + (3, 2))
        # ((a - b) / d - (b - c) / d) / d = (a + c - 2b) / d^2
        curvature = (surrounding_sdf.sum(dim=-1) - 2 * centered_sdf) / (delta * delta)
        return torch.abs(curvature).mean()

    def get_scheduled_curvature_loss(self, outputs: dict) -> dict:
        """The curvature loss term at the scheduled weight, empty when curvature_loss_multi is 0."""
        if self.config.curvature_loss_multi <= 0.0:
            return {}
        weight = self.config.curvature_loss_multi * self.curvature_loss_multi_factor
        return {"curvature_loss": self.get_curvature_loss(outputs) * weight}

    def get_param_groups(self) -> dict[str, list[Parameter]]:
        param_groups = {}
        param_groups["fields"] = list(self.field.parameters())
        if self.config.use_ppisp:
            param_groups["ppisp"] = list(self.ppisp.parameters())
        if self.config.background_model != "none":
            param_groups["field_background"] = list(self.field_background.parameters())
        else:
            param_groups["field_background"] = list(self.field_background)
        return param_groups

    @abstractmethod
    def sample_and_forward_field(self, ray_bundle: RayBundle) -> dict:
        """_summary_

        Args:
            ray_bundle (RayBundle): _description_
            return_samples (bool, optional): _description_. Defaults to False.
        """

    def get_foreground_mask(self, ray_samples: RaySamples) -> TensorType:
        """_summary_

        Args:
            ray_samples (RaySamples): _description_
        """
        # TODO support multiple foreground type: box and sphere
        inside_sphere_mask = (ray_samples.frustums.get_start_positions().norm(dim=-1, keepdim=True) < 1.0).float()
        return inside_sphere_mask

    def forward_background_field_and_merge(self, ray_samples: RaySamples, field_outputs: dict) -> dict:
        """_summary_

        Args:
            ray_samples (RaySamples): _description_
            field_outputs (Dict): _description_
        """

        inside_sphere_mask = self.get_foreground_mask(ray_samples)
        # TODO only forward the points that are outside the sphere if there is a background model

        field_outputs_bg = self.field_background(ray_samples)
        field_outputs_bg[FieldHeadNames.ALPHA] = ray_samples.get_alphas(field_outputs_bg[FieldHeadNames.DENSITY])

        # the SDF's own alphas inside the sphere: the foreground mask supervises the object, not the
        # background field behind or in front of it (get_outputs' fg_accumulation)
        field_outputs["alpha_fg"] = field_outputs[FieldHeadNames.ALPHA] * inside_sphere_mask
        field_outputs[FieldHeadNames.ALPHA] = (
            field_outputs[FieldHeadNames.ALPHA] * inside_sphere_mask
            + (1.0 - inside_sphere_mask) * field_outputs_bg[FieldHeadNames.ALPHA]
        )
        field_outputs[FieldHeadNames.RGB] = (
            field_outputs[FieldHeadNames.RGB] * inside_sphere_mask
            + (1.0 - inside_sphere_mask) * field_outputs_bg[FieldHeadNames.RGB]
        )

        # TODO make everything outside the sphere to be 0
        return field_outputs

    def shade_surface(
        self, rgb: TensorType, field_outputs: dict, weights: TensorType, ray_samples: RaySamples, ray_bundle: RayBundle
    ) -> TensorType:
        """Final shading of the rendered foreground colour RGB [N, 3], before the background merge. The base
        model returns RGB unchanged; subclasses override it, e.g. for occlusion-aware shading."""
        return rgb

    def get_outputs(self, ray_bundle: RayBundle) -> dict:
        samples_and_field_outputs = self.sample_and_forward_field(ray_bundle=ray_bundle)

        # Shotscuts
        field_outputs = samples_and_field_outputs["field_outputs"]
        ray_samples = samples_and_field_outputs["ray_samples"]
        weights = samples_and_field_outputs["weights"]
        outputs = {}

        rgb = self.renderer_rgb(rgb=field_outputs[FieldHeadNames.RGB], weights=weights)
        rgb = self.shade_surface(rgb, field_outputs, weights, ray_samples, ray_bundle)
        if "diffuse" in field_outputs:
            outputs["diffuse"] = self.renderer_rgb(rgb=field_outputs["diffuse"], weights=weights)
        if "specular" in field_outputs:
            outputs["specular"] = self.renderer_rgb(rgb=field_outputs["specular"], weights=weights)
        if "roughness" in field_outputs:
            outputs["roughness"] = self.renderer_normal(semantics=field_outputs["roughness"], weights=weights)
        if "metallic" in field_outputs:
            outputs["metallic"] = self.renderer_normal(semantics=field_outputs["metallic"], weights=weights)
        depth = self.renderer_depth(weights=weights, ray_samples=ray_samples)
        # the rendered depth is point-to-point distance and we should convert to depth
        depth = depth / ray_bundle.directions_norm

        # remove the rays that don't intersect with the surface
        # hit = (field_outputs[FieldHeadNames.SDF] > 0.0).any(dim=1) & (field_outputs[FieldHeadNames.SDF] < 0).any(dim=1)
        # depth[~hit] = 10000.0

        normal = self.renderer_normal(semantics=field_outputs[FieldHeadNames.NORMAL], weights=weights)
        accumulation = self.renderer_accumulation(weights=weights)
        # opacity of the object alone: with a background model merged into the same samples (neus-facto,
        # bakedsdf), WEIGHTS also hold the background field's opacity, which could satisfy the mask
        if "alpha_fg" in field_outputs:
            fg_weights = ray_samples.get_weights_from_alphas(field_outputs["alpha_fg"])
            fg_accumulation = self.renderer_accumulation(weights=fg_weights)
        else:
            fg_accumulation = accumulation

        # TODO add a flat to control how the background model are combined with foreground sdf field
        # background model
        if self.config.background_model != "none" and "bg_transmittance" in samples_and_field_outputs:
            bg_transmittance = samples_and_field_outputs["bg_transmittance"]

            # sample inversely from far to 1000 and points and forward the bg model
            ray_bundle.nears = ray_bundle.fars
            ray_bundle.fars = torch.ones_like(ray_bundle.fars) * self.config.far_plane_bg

            ray_samples_bg = self.sampler_bg(ray_bundle)
            # use the same background model for both density field and occupancy field
            field_outputs_bg = self.field_background(ray_samples_bg)
            weights_bg = ray_samples_bg.get_weights(field_outputs_bg[FieldHeadNames.DENSITY])

            # Nothing lies behind the background, so its last sample takes the light its density lets through. A
            # background that may stay transparent, because it learns too slowly or its density collapses, leaves
            # the backdrop to the SDF, which paints it on walls around the object.
            rgb_bg = RGBRenderer.combine_rgb(
                field_outputs_bg[FieldHeadNames.RGB], weights_bg, background_color="last_sample"
            )

            # merge background color to foreground color
            rgb = rgb + bg_transmittance * rgb_bg

        if self.config.use_ppisp and self.training:
            rgb = self.ppisp(rgb, ray_bundle.camera_indices.squeeze(-1))

        outputs.update(
            {
                "rgb": rgb,
                "accumulation": accumulation,
                "fg_accumulation": fg_accumulation,
                "depth": depth,
                "normal": normal,
                "weights": weights,
                "viewdirs": ray_bundle.directions,
                "ray_points": self.scene_contraction(
                    ray_samples.frustums.get_start_positions()
                ),  # used for creating visiblity mask
                "directions_norm": ray_bundle.directions_norm,  # used to scale z_vals for free space and sdf loss
            }
        )

        if self.training:
            grad_points = field_outputs[FieldHeadNames.GRADIENT]
            points_norm = field_outputs["points_norm"]
            outputs.update({"eik_grad": grad_points, "points_norm": points_norm})

            # TODO volsdf use different point set for eikonal loss
            # grad_points = self.field.gradient(eik_points)
            # outputs.update({"eik_grad": grad_points})

            outputs.update(samples_and_field_outputs)

        # TODO how can we move it to neus_facto without out of memory
        if "weights_list" in samples_and_field_outputs:
            weights_list = samples_and_field_outputs["weights_list"]
            ray_samples_list = samples_and_field_outputs["ray_samples_list"]

            for i in range(len(weights_list) - 1):
                outputs[f"prop_depth_{i}"] = self.renderer_depth(
                    weights=weights_list[i], ray_samples=ray_samples_list[i]
                )
        # this is used only in viewer
        outputs["normal_vis"] = (outputs["normal"] + 1.0) / 2.0
        return outputs

    def get_outputs_flexible(self, ray_bundle: RayBundle, additional_inputs: dict[str, TensorType]) -> dict:
        """run the model with additional inputs such as warping or rendering from unseen rays
        Args:
            ray_bundle: containing all the information needed to render that ray latents included
            additional_inputs: addtional inputs such as images, src_idx, src_cameras

        Returns:
            dict: information needed for compute gradients
        """
        if self.collider is not None:
            ray_bundle = self.collider(ray_bundle)

        outputs = self.get_outputs(ray_bundle)

        ray_samples = outputs["ray_samples"]
        field_outputs = outputs["field_outputs"]

        if self.config.patch_warp_loss_mult > 0:
            # patch warping
            warped_patches, valid_mask = self.patch_warping(
                ray_samples,
                field_outputs[FieldHeadNames.SDF],
                field_outputs[FieldHeadNames.NORMAL],
                additional_inputs["src_cameras"],
                additional_inputs["src_imgs"],
                pix_indices=additional_inputs["uv"],
            )

            outputs.update({"patches": warped_patches, "patches_valid_mask": valid_mask})

        return outputs

    def get_rgb_loss(self, image: TensorType, rgb: TensorType) -> TensorType:
        """The configured rgb loss of the rendered RGB against IMAGE, clipped highlights censored (rgb_clip_level)."""
        if self.config.rgb_clip_level is not None:
            image = censor_clipped(image, rgb, self.config.rgb_clip_level)
        return self.rgb_loss(image, rgb)

    def get_mask_and_prior_losses(self, outputs, batch) -> dict:
        """Foreground-mask, monocular normal and monocular depth losses, each gated by its multiplier and batch key.
        Models that build their own loss dict (bakedsdf) call this to share them."""
        loss_dict = {}
        # foreground mask loss
        fg_mask_loss_mult = self.config.get_fg_mask_loss_mult()
        if "fg_mask" in batch and fg_mask_loss_mult > 0.0:
            fg_label = batch["fg_mask"].float().to(self.device)
            # models with their own get_outputs (neus-acc) render the object alone into WEIGHTS
            acc = outputs["fg_accumulation"] if "fg_accumulation" in outputs else outputs["weights"].sum(dim=1)
            weights_sum = acc.float().clip(1e-3, 1.0 - 1e-3)
            # Binary cross-entropy written out: F.binary_cross_entropy refuses to run under autocast.
            bce = -(fg_label * weights_sum.log() + (1.0 - fg_label) * (1.0 - weights_sum).log()).mean()
            loss_dict["fg_mask_loss"] = bce * fg_mask_loss_mult

        # monocular normal loss
        if "normal" in batch and self.config.mono_normal_loss_mult > 0.0:
            normal_gt = batch["normal"].to(self.device).float()
            normal_pred = outputs["normal"]
            weight = batch.get("normal_confidence")
            if weight is not None:
                weight = weight.to(self.device).float()
            loss_dict["normal_loss"] = (
                monosdf_normal_loss(normal_pred, normal_gt, weight)
                * self.config.mono_normal_loss_mult
                * self.mono_normal_scale
            )

        # monocular depth loss
        if "depth" in batch and self.config.mono_depth_loss_mult > 0.0:
            # TODO check it's true that's we sample from only a single image
            # TODO only supervised pixel that hit the surface and remove hard-coded scaling for depth
            depth_gt = batch["depth"].to(self.device)[..., None]
            depth_pred = outputs["depth"]

            mask = torch.ones_like(depth_gt).reshape(1, 32, -1).bool()
            loss_dict["depth_loss"] = (
                self.depth_loss(
                    depth_pred.reshape(1, 32, -1),
                    (depth_gt * 50 + 0.5).reshape(1, 32, -1),
                    mask,
                )
                * self.config.mono_depth_loss_mult
            )
        return loss_dict

    def get_loss_dict(self, outputs, batch, metrics_dict=None) -> dict:
        loss_dict = {}
        image = batch["image"].to(self.device)
        loss_dict["rgb_loss"] = self.get_rgb_loss(image, outputs["rgb"])
        if self.training:
            # eikonal loss
            grad_theta = outputs["eik_grad"]
            loss_dict["eikonal_loss"] = ((grad_theta.norm(2, dim=-1) - 1) ** 2).mean() * self.config.eikonal_loss_mult
            # s3im loss
            if self.config.s3im_loss_mult > 0:
                loss_dict["s3im_loss"] = self.s3im_loss(image, outputs["rgb"]) * self.config.s3im_loss_mult
            loss_dict.update(self.get_mask_and_prior_losses(outputs, batch))
            loss_dict.update(self.get_scheduled_curvature_loss(outputs))
            if self.config.use_ppisp:
                loss_dict["ppisp_reg"] = self.ppisp.regularization_loss()

            # intrinsic-image priors on the material outputs, only where the prediction is valid
            if self.config.iid_priors != "none" and "iid_valid" in batch:
                iid_valid = batch["iid_valid"].to(self.device).float()
                mult = self.config.iid_loss_mult
                names = ["roughness"]
                if self.config.iid_priors == "all":
                    names.append("metallic")
                    # The base colour's scale is tied to the unknown light scale, so match the prior's gain first.
                    albedo = batch["iid_albedo"].to(self.device).float()
                    loss_dict["iid_albedo_loss"] = (
                        gain_aligned_l1_loss(outputs["diffuse"].float(), albedo, iid_valid) * mult
                    )
                for name in names:
                    target = batch[f"iid_{name}"].to(self.device).float()
                    loss_dict[f"iid_{name}_loss"] = (iid_valid * torch.abs(outputs[name] - target)).mean() * mult

            # sensor depth loss
            if "sensor_depth" in batch and (
                self.config.sensor_depth_l1_loss_mult > 0.0
                or self.config.sensor_depth_freespace_loss_mult > 0.0
                or self.config.sensor_depth_sdf_loss_mult > 0.0
            ):
                l1_loss, free_space_loss, sdf_loss = self.sensor_depth_loss(batch, outputs)

                loss_dict["sensor_l1_loss"] = l1_loss * self.config.sensor_depth_l1_loss_mult
                loss_dict["sensor_freespace_loss"] = free_space_loss * self.config.sensor_depth_freespace_loss_mult
                loss_dict["sensor_sdf_loss"] = sdf_loss * self.config.sensor_depth_sdf_loss_mult

            # multi-view photoconsistency loss as Geo-NeuS
            if "patches" in outputs and self.config.patch_warp_loss_mult > 0.0:
                patches = outputs["patches"]
                patches_valid_mask = outputs["patches_valid_mask"]

                loss_dict["patch_loss"] = (
                    self.patch_loss(patches, patches_valid_mask) * self.config.patch_warp_loss_mult
                )

            # sparse points sdf loss
            if "sparse_sfm_points" in batch and self.config.sparse_points_sdf_loss_mult > 0.0:
                sparse_sfm_points = batch["sparse_sfm_points"].to(self.device)
                sparse_sfm_points_sdf = self.field.forward_geonetwork(sparse_sfm_points)[:, 0].contiguous()
                loss_dict["sparse_sfm_points_sdf_loss"] = (
                    torch.mean(torch.abs(sparse_sfm_points_sdf))
                    * self.config.sparse_points_sdf_loss_mult
                    * self.sparse_points_sdf_scale
                )

            # total variational loss for multi-resolution periodic feature volume
            if self.config.periodic_tvl_mult > 0.0:
                assert self.field.config.encoding_type == "periodic"
                loss_dict["tvl_loss"] = self.field.encoding.get_total_variation_loss() * self.config.periodic_tvl_mult

            # orientation loss (Ref-NeRF-style), encourages normals to face the camera where density is non-zero
            if self.config.orientation_loss_mult > 0.0:
                if "field_outputs" in outputs and "ray_samples" in outputs:
                    field_outputs = outputs["field_outputs"]
                    weights = outputs["weights"]
                    viewdirs = outputs["viewdirs"]
                    rendered_orientation_loss = orientation_loss(
                        weights.detach(),
                        field_outputs[FieldHeadNames.NORMAL],
                        viewdirs,
                    )
                    loss_dict["orientation_loss"] = rendered_orientation_loss.mean() * self.config.orientation_loss_mult

        return loss_dict

    def get_metrics_dict(self, outputs, batch) -> dict:
        metrics_dict = {}
        image = batch["image"].to(self.device)
        rgb = outputs["rgb"].to(self.device)
        metrics_dict["psnr"] = self.psnr(rgb, image)
        if self.training:
            if self.config.enable_progressive_hash_encoding:
                metrics_dict["activated_encoding"] = self.field.hash_encoding_mask.mean().item()
            if self.config.enable_numerical_gradients_schedule:
                metrics_dict["numerical_gradients_delta"] = self.field.numerical_gradients_delta
            if self.config.curvature_loss_multi > 0.0:
                metrics_dict["curvature_loss_multi"] = (
                    self.curvature_loss_multi_factor * self.config.curvature_loss_multi
                )
        return metrics_dict

    def get_image_metrics_and_images(
        self, outputs: dict[str, torch.Tensor], batch: dict[str, Any]
    ) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
        image = batch["image"].to(self.device)
        rgb = outputs["rgb"].to(self.device)
        normal = (outputs["normal"].to(self.device) + 1.0) / 2.0
        acc = colormaps.apply_colormap(outputs["accumulation"].to(self.device))

        combined_rgb = torch.cat([image, rgb], dim=1)
        combined_acc = torch.cat([acc], dim=1)
        if "depth" in batch:
            depth_pred = outputs["depth"].to(self.device)
            depth_gt = batch["depth"].to(self.device)

            # align to predicted depth and normalize
            scale, shift = compute_scale_and_shift(
                depth_pred[None, ..., 0], depth_gt[None, ...], depth_gt[None, ...] > 0.0
            )
            depth_pred = depth_pred * scale + shift

            combined_depth = torch.cat([depth_gt[..., None], depth_pred], dim=1)
            combined_depth = colormaps.apply_depth_colormap(combined_depth)
        else:
            depth = colormaps.apply_depth_colormap(
                outputs["depth"].to(self.device),
                accumulation=outputs["accumulation"].to(self.device),
            )
            combined_depth = torch.cat([depth], dim=1)

        if "normal" in batch:
            normal_gt = (batch["normal"].to(self.device).float() + 1.0) / 2.0
            combined_normal = torch.cat([normal_gt, normal], dim=1)
        else:
            combined_normal = torch.cat([normal], dim=1)

        images_dict = {
            "img": combined_rgb,
            "accumulation": combined_acc,
            "depth": combined_depth,
            "normal": combined_normal,
        }

        if "sensor_depth" in batch:
            sensor_depth = batch["sensor_depth"]
            depth_pred = outputs["depth"]

            combined_sensor_depth = torch.cat([sensor_depth[..., None], depth_pred], dim=1)
            combined_sensor_depth = colormaps.apply_depth_colormap(combined_sensor_depth)
            images_dict["sensor_depth"] = combined_sensor_depth

        # Switch images from [H, W, C] to [1, C, H, W] for metrics computations
        image = torch.moveaxis(image, -1, 0)[None, ...]
        rgb = torch.moveaxis(rgb, -1, 0)[None, ...]

        psnr = self.psnr(image, rgb)
        ssim = self.ssim(image, rgb)
        lpips = self.lpips(image, rgb)

        # all of these metrics will be logged as scalars
        metrics_dict = {"psnr": float(psnr.item()), "ssim": float(ssim)}  # type: ignore
        metrics_dict["lpips"] = float(lpips)

        return metrics_dict, images_dict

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
from sdfstudio.data.datamanagers.base_datamanager import FlexibleDataManager
from sdfstudio.data.datasets.base_dataset import InputDataset
from sdfstudio.engine.callbacks import TrainingCallback, TrainingCallbackAttributes, TrainingCallbackLocation
from sdfstudio.field_components.encodings import NeRFEncoding
from sdfstudio.field_components.field_heads import FieldHeadNames
from sdfstudio.field_components.spatial_distortions import SceneContraction
from sdfstudio.fields.nerfacto_field import TCNN_EXISTS as NERFACTO_TCNN_EXISTS
from sdfstudio.fields.nerfacto_field import TCNNNerfactoField
from sdfstudio.fields.sdf_field import SDFFieldConfig
from sdfstudio.fields.vanilla_nerf_field import NeRFField
from sdfstudio.model_components.losses import (
    LOSSES,
    S3IM,
    L1Loss,
    MSELoss,
    MultiViewLoss,
    RelativeL1Loss,
    ScaleAndShiftInvariantLoss,
    SensorDepthLoss,
    censor_clipped,
    compute_scale_and_shift,
    dark_pixel_weight,
    gain_aligned_l1_loss,
    linear_decay,
    monosdf_normal_loss,
    orientation_loss,
)
from sdfstudio.model_components.patch_warping import (
    PatchWarping,
    PatchWarpViews,
    RayPatchWarping,
    get_intersection_points,
)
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
    eikonal_loss_mult: float = 0.1
    """Eikonal loss multiplier."""
    fg_mask_loss_mult: float = 0.01
    """Foreground mask loss multiplier."""
    mono_normal_loss_mult: float = 0.0
    """Monocular normal consistency loss multiplier."""
    mono_normal_dark_gamma: float = 0.0
    """Scales the normal prior's weight by (1 - Y)^gamma, Y the luminance of the ground-truth pixel, so the prior
    leads on dark surfaces and photometry on bright ones. 0 keeps the plain prior; try 1 to 2."""
    mono_normal_decay_start: int = 0
    """Step at which the normal prior's weight starts to fall linearly from mono_normal_loss_mult."""
    mono_normal_decay_end: int = 0
    """Step from which the normal prior's weight is 0, so the prior shapes the surface early and photometry
    alone refines it late. 0 keeps the weight constant."""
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
    patch_warp_num_sources: int = 6
    """Source views per training image when a batch holds rays from many images (VanillaDataManager); the loss
    keeps the topk best of them per patch. `select_source_views` states how they are picked."""
    patch_warp_start_step: int = 2000
    """Step from which the multi-view loss applies to batches of rays from many images: NCC between patches warped
    through a surface that has not formed yet is noise (NeuralWarp starts from a converged VolSDF)."""
    patch_warp_max_rays: int = 0
    """Most rays per batch, of those that hit the surface, the multi-view loss uses on batches of rays from many
    images (a random subset); 0 uses them all."""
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
    rgb_loss_type: Literal["L1", "MSE", "Huber", "RelativeL1"] = "L1"
    """Which per-pixel RGB reconstruction loss to use. RelativeL1 divides the error by the detached prediction
    (RawNeRF), giving dark pixels more weight; use it for dark or black surfaces that otherwise get holes."""
    rgb_relative_eps: float = 0.05
    """Offset added to the prediction in the RelativeL1 denominator; caps the weight of a black pixel at 1/eps."""
    rgb_clip_level: Optional[float] = None
    """Ground-truth channels at or above this level (sRGB in [0, 1]; 1.0 is 8-bit 255) count as clipped highlights,
    known only to be at least this bright: the rgb loss there penalises only predictions below the level. Off when
    unset. The rendered colour is clamped to 1, so a level of 1.0 changes nothing; set it where the camera's
    highlights start to saturate, e.g. 250/255."""
    iid_albedo_loss_mult: float = 0.0
    """L1 between the rendered base colour and the scale-aligned IID albedo prior (needs iid_path in the data
    and a field that outputs "diffuse"). Keeps highlights, shadows and colour casts out of the base colour."""
    iid_roughness_loss_mult: float = 0.0
    """L1 between the rendered roughness and the IID roughness prior (needs iid_path and a roughness output)."""
    iid_metallic_loss_mult: float = 0.0
    """L1 between the rendered metallic and the IID metallic prior (needs iid_path and a metallic output)."""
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
    roughness_sparsity_loss_mult: float = 0.0
    """L1 penalty on roughness values. Encourages low roughness (smooth/specular surfaces).

    Ref-NeRF uses this to prevent the network from explaining all view-dependence via high
    roughness. This term is applied to the *rendered* roughness mean, so it can quickly
    collapse roughness → 0 if set too high (making roughness/ORM exports uninformative).

    Start with 0; if you enable it, try ~1e-4–1e-3 and consider turning it on late in training.
    Requires enable_pred_roughness=True in SDFFieldConfig."""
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


class SurfaceModel(Model):
    """Base surface model

    Args:
        config: Base surface model configuration to instantiate model
    """

    config: SurfaceModelConfig

    def populate_modules(self):
        """Set the fields and modules."""
        super().populate_modules()
        # factor on mono_normal_loss_mult, set each step by the decay callback
        self.mono_normal_scale = 1.0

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
        self.ray_patch_warping = RayPatchWarping(
            patch_size=self.config.patch_size,
            valid_angle_thres=self.config.patch_warp_angle_thres,
        )
        # set by get_training_callbacks for datamanagers that mix images in a batch
        self.patch_warp_views: PatchWarpViews | None = None
        self.patch_warp_active = False

        # losses
        if self.config.rgb_loss_type == "RelativeL1":
            self.rgb_loss = RelativeL1Loss(eps=self.config.rgb_relative_eps)
        else:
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
        assert training_callback_attributes.pipeline is not None
        datamanager = training_callback_attributes.pipeline.datamanager
        # FlexibleDataManager brings its own source images and the model warps them in get_outputs_flexible
        if self.config.patch_warp_loss_mult > 0.0 and not isinstance(datamanager, FlexibleDataManager):
            if self.config.topk > self.config.patch_warp_num_sources:
                raise ValueError(
                    f"topk ({self.config.topk}) exceeds patch_warp_num_sources ({self.config.patch_warp_num_sources})"
                )
            self.patch_warp_views = self.load_patch_warp_views(datamanager.train_dataset)

            def start_patch_warp(step: int):
                self.patch_warp_active = step >= self.config.patch_warp_start_step

            callbacks.append(
                TrainingCallback(
                    where_to_run=[TrainingCallbackLocation.BEFORE_TRAIN_ITERATION],
                    update_every_num_iters=1,
                    func=start_patch_warp,
                )
            )
        if self.config.mono_normal_decay_end > 0:

            def set_mono_normal_scale(step: int) -> None:
                self.mono_normal_scale = linear_decay(
                    step, self.config.mono_normal_decay_start, self.config.mono_normal_decay_end
                )

            callbacks.append(
                TrainingCallback(
                    where_to_run=[TrainingCallbackLocation.BEFORE_TRAIN_ITERATION],
                    update_every_num_iters=1,
                    func=set_mono_normal_scale,
                )
            )
        return callbacks

    def load_patch_warp_views(self, dataset: InputDataset) -> PatchWarpViews:
        """The grayscale training images on the model's device, with their cameras and source views."""
        images = torch.stack([dataset.get_image(i).mean(dim=-1) for i in range(len(dataset))]).to(self.device)
        views = PatchWarpViews.from_cameras(dataset.cameras, images, self.config.patch_warp_num_sources)
        CONSOLE.print(
            f"Patch warping: {len(images)} grayscale images {tuple(images.shape[1:])} "
            f"({images.numel() * images.element_size() / 2**20:.0f} MiB), {views.sources.shape[1]} source views each"
        )
        return views

    def get_ray_patch_loss(self, outputs: dict, pixels: TensorType) -> TensorType:
        """Multi-view NCC loss of a batch of rays from many images with (image, y, x) PIXELS [R, 3]."""
        assert self.patch_warp_views is not None
        field_outputs = outputs["field_outputs"]
        with torch.autocast(device_type=self.device.type, enabled=False):
            pixels = pixels.to(self.device)
            points, normals, hit = get_intersection_points(
                outputs["ray_samples"],
                field_outputs[FieldHeadNames.SDF].float(),
                field_outputs[FieldHeadNames.NORMAL].float(),
                self.ray_patch_warping.patch_inside(pixels, self.patch_warp_views),
            )
            pixels = pixels[hit]
            if 0 < self.config.patch_warp_max_rays < len(pixels):
                keep = torch.randperm(len(pixels), device=pixels.device)[: self.config.patch_warp_max_rays]
                points, normals, pixels = points[keep], normals[keep], pixels[keep]
            patches, valid = self.ray_patch_warping(points, normals, pixels, self.patch_warp_views)
            return self.patch_loss(patches, valid)

    def get_param_groups(self) -> dict[str, list[Parameter]]:
        param_groups = {}
        param_groups["fields"] = list(self.field.parameters())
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
        if "tint" in field_outputs:
            outputs["tint"] = self.renderer_rgb(rgb=field_outputs["tint"], weights=weights)
        if "roughness" in field_outputs:
            outputs["roughness"] = self.renderer_normal(semantics=field_outputs["roughness"], weights=weights)
        if "metallic" in field_outputs:
            outputs["metallic"] = self.renderer_normal(semantics=field_outputs["metallic"], weights=weights)
        if "specular_scale" in field_outputs:
            outputs["specular_scale"] = self.renderer_normal(semantics=field_outputs["specular_scale"], weights=weights)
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

            rgb_bg = self.renderer_rgb(rgb=field_outputs_bg[FieldHeadNames.RGB], weights=weights_bg)

            # merge background color to foreground color
            rgb = rgb + bg_transmittance * rgb_bg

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

    def get_mask_and_prior_losses(self, outputs, batch, image: TensorType) -> dict:
        """Foreground-mask, monocular normal and monocular depth losses, each gated by its multiplier and batch key.
        Models that build their own loss dict (bakedsdf) call this to share them."""
        loss_dict = {}
        # foreground mask loss
        if "fg_mask" in batch and self.config.fg_mask_loss_mult > 0.0:
            fg_label = batch["fg_mask"].float().to(self.device)
            # models with their own get_outputs (neus-acc) render the object alone into WEIGHTS
            acc = outputs["fg_accumulation"] if "fg_accumulation" in outputs else outputs["weights"].sum(dim=1)
            weights_sum = acc.float().clip(1e-3, 1.0 - 1e-3)
            # Binary cross-entropy written out: F.binary_cross_entropy refuses to run under autocast.
            bce = -(fg_label * weights_sum.log() + (1.0 - fg_label) * (1.0 - weights_sum).log()).mean()
            loss_dict["fg_mask_loss"] = bce * self.config.fg_mask_loss_mult

        # monocular normal loss
        if "normal" in batch and self.config.mono_normal_loss_mult > 0.0:
            normal_gt = batch["normal"].to(self.device).float()
            normal_pred = outputs["normal"]
            weight = batch.get("normal_confidence")
            if weight is not None:
                weight = weight.to(self.device).float()
            if self.config.mono_normal_dark_gamma > 0.0:
                dark = dark_pixel_weight(image.float(), self.config.mono_normal_dark_gamma)
                weight = dark if weight is None else weight * dark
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
            loss_dict.update(self.get_mask_and_prior_losses(outputs, batch, image))

            # intrinsic-image priors on the material outputs, only where the prediction is valid
            if "iid_valid" in batch:
                iid_valid = batch["iid_valid"].to(self.device).float()
                if self.config.iid_albedo_loss_mult > 0.0:
                    # The base colour's scale is tied to the unknown light scale, so match the prior's gain first.
                    albedo = batch["iid_albedo"].to(self.device).float()
                    loss_dict["iid_albedo_loss"] = (
                        gain_aligned_l1_loss(outputs["diffuse"].float(), albedo, iid_valid)
                        * self.config.iid_albedo_loss_mult
                    )
                for name, mult in (
                    ("roughness", self.config.iid_roughness_loss_mult),
                    ("metallic", self.config.iid_metallic_loss_mult),
                ):
                    if mult > 0.0:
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
            elif self.patch_warp_active:
                loss_dict["patch_loss"] = (
                    self.get_ray_patch_loss(outputs, batch["indices"]) * self.config.patch_warp_loss_mult
                )

            # sparse points sdf loss
            if "sparse_sfm_points" in batch and self.config.sparse_points_sdf_loss_mult > 0.0:
                sparse_sfm_points = batch["sparse_sfm_points"].to(self.device)
                sparse_sfm_points_sdf = self.field.forward_geonetwork(sparse_sfm_points)[:, 0].contiguous()
                loss_dict["sparse_sfm_points_sdf_loss"] = (
                    torch.mean(torch.abs(sparse_sfm_points_sdf)) * self.config.sparse_points_sdf_loss_mult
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

            # roughness regularization losses (Ref-NeRF-style)
            # outputs["roughness"] is already the rendered (alpha-weighted) roughness per ray
            if "roughness" in outputs:
                rendered_roughness = outputs["roughness"]  # shape: (num_rays, 1)

                # sparsity loss: L1 penalty encourages low roughness (specular default)
                if self.config.roughness_sparsity_loss_mult > 0.0:
                    loss_dict["roughness_sparsity_loss"] = (
                        rendered_roughness.mean() * self.config.roughness_sparsity_loss_mult
                    )

        return loss_dict

    def get_metrics_dict(self, outputs, batch) -> dict:
        metrics_dict = {}
        image = batch["image"].to(self.device)
        rgb = outputs["rgb"].to(self.device)
        metrics_dict["psnr"] = self.psnr(rgb, image)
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

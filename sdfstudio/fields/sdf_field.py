from __future__ import annotations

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
Field for compound nerf model, adds scene contraction and image embeddings to instant ngp
"""

import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor as TensorType
from torch import nn
from torch.nn.parameter import Parameter

from sdfstudio.cameras.rays import RaySamples
from sdfstudio.field_components.embedding import Embedding
from sdfstudio.field_components.encodings import (
    HashEncoding,
    NeRFEncoding,
    PeriodicVolumeEncoding,
    TensorVMEncoding,
)
from sdfstudio.field_components.field_heads import FieldHeadNames
from sdfstudio.field_components.pbr import (
    IRRADIANCE_KAPPA_INV,
    EnvironmentLight,
    ggx_kappa_inv,
    linear_to_srgb,
    reflect,
    split_sum_shading,
)
from sdfstudio.field_components.spatial_distortions import SpatialDistortion
from sdfstudio.fields.base_field import Field, FieldConfig

try:
    import tinycudann as tcnn  # type: ignore
except (ImportError, ModuleNotFoundError, OSError) as e:
    tcnn = None  # type: ignore
    warnings.warn(
        f"tinycudann not available ({type(e).__name__}: {e}); SDFField will use PyTorch encodings where applicable.",
        RuntimeWarning,
        stacklevel=2,
    )


def active_hash_levels(step: int, level_init: int, steps_per_level: int) -> int:
    """Hash grid levels a coarse-to-fine schedule has switched on at a training step (Neuralangelo's rule).

    Level ``l`` switches on at step ``(l - 1) * steps_per_level``; the first ``level_init`` are on from the start,
    so a grid of ``n`` levels is complete at step ``(n - 1) * steps_per_level`` whatever ``level_init`` is."""
    return max(step // steps_per_level + 1, level_init)


class LaplaceDensity(nn.Module):  # alpha * Laplace(loc=0, scale=beta).cdf(-sdf)
    """Laplace density from VolSDF"""

    def __init__(self, init_val, beta_min=0.0001):
        super().__init__()
        self.register_parameter("beta_min", nn.Parameter(beta_min * torch.ones(1), requires_grad=False))
        self.register_parameter("beta", nn.Parameter(init_val * torch.ones(1), requires_grad=True))

    def forward(self, sdf: TensorType, beta: Optional[TensorType] = None) -> TensorType:
        """convert sdf value to density value with beta, if beta is missing, then use learable beta"""

        if beta is None:
            beta = self.get_beta()

        alpha = 1.0 / beta
        return alpha * (0.5 + 0.5 * sdf.sign() * torch.expm1(-sdf.abs() / beta))

    def get_beta(self):
        """return current beta value"""
        beta = self.beta.abs() + self.beta_min
        return beta


class SigmoidDensity(nn.Module):  # alpha * Laplace(loc=0, scale=beta).cdf(-sdf)
    """Sigmoid density from VolSDF"""

    def __init__(self, init_val, beta_min=0.0001):
        super().__init__()
        self.register_parameter("beta_min", nn.Parameter(beta_min * torch.ones(1), requires_grad=False))
        self.register_parameter("beta", nn.Parameter(init_val * torch.ones(1), requires_grad=True))

    def forward(self, sdf: TensorType, beta: Optional[TensorType] = None) -> TensorType:
        """convert sdf value to density value with beta, if beta is missing, then use learable beta"""

        if beta is None:
            beta = self.get_beta()

        alpha = 1.0 / beta

        # negtive sdf will have large density
        return alpha * torch.sigmoid(-sdf * alpha)

    def get_beta(self):
        """return current beta value"""
        beta = self.beta.abs() + self.beta_min
        return beta


class SingleVarianceNetwork(nn.Module):
    """Variance network in NeuS

    Args:
        nn (_type_): init value in NeuS variance network
    """

    def __init__(self, init_val):
        super().__init__()
        self.register_parameter("variance", nn.Parameter(init_val * torch.ones(1), requires_grad=True))

    def forward(self, x):
        """Returns current variance value"""
        return torch.ones([len(x), 1], device=x.device) * torch.exp(self.variance * 10.0)

    def get_variance(self):
        """return current variance value"""
        return torch.exp(self.variance * 10.0).clip(1e-6, 1e6)


@dataclass
class SDFFieldConfig(FieldConfig):
    """Nerfacto Model Config"""

    _target: type = field(default_factory=lambda: SDFField)
    num_layers: int = 8
    """Number of layers for geometric network"""
    hidden_dim: int = 256
    """Number of hidden dimension of geometric network"""
    geo_feat_dim: int = 256
    """Dimension of geometric feature"""
    num_layers_color: int = 4
    """Number of layers for color network"""
    hidden_dim_color: int = 256
    """Number of hidden dimension of color network"""
    appearance_embedding_dim: int = 32
    """Dimension of the per-image appearance (color) embedding."""
    use_appearance_embedding: bool = False
    """Whether to feed a learned per-image appearance embedding into the color MLP.

    When enabled, each training image gets a small latent code that can absorb exposure / white-balance /
    lighting variation in the color network instead of pushing it into geometry or BRDF parameters."""
    bias: float = 0.8
    """Offset of the geometric SDF initialization.

    With ``geometric_init=True`` and ``inside_outside=False`` the SDF MLP starts near ``|x| - bias`` plus a
    positive offset: the Softplus(beta=100) hidden activations are positive at zero. With two 256-wide hidden
    layers the offset is about 0.22 at the centre, so a ``bias`` below that starts with no zero crossing (soft
    opacity around the centre), and 0.3 or 0.5 start with spheres of radius about 0.2 or 0.45.
    ``inside_outside=True`` flips the sign for scenes seen from inside."""
    geometric_init: bool = True
    """Whether to use geometric initialization"""
    inside_outside: bool = True
    """whether to revert signed distance value, set to True for indoor scene"""
    weight_norm: bool = True
    """Whether to use weight norm for linear laer"""
    use_grid_feature: bool = False
    """Whether to use multi-resolution feature grids"""
    divide_factor: float = 2.0
    """Normalization factor for multi-resolution grids"""
    beta_init: float = 0.1
    """Initial sharpness of the SDF-to-density mapping, read differently by the two density models.

    The VolSDF Laplace density takes it as ``beta``, a width: smaller values start sharper. The NeuS
    variance network takes it as a log sharpness, ``s_val = exp(10 * beta_init)``: larger values start
    sharper (0.1 gives ``s_val`` 2.7, 0.3 gives 20)."""
    encoding_type: Literal["hash", "periodic", "tensorf_vm"] = "hash"
    """feature grid encoding type"""
    position_encoding_max_degree: int = 6
    """Positional encoding max degree for spatial inputs."""
    use_diffuse_color: bool = False
    """Enable a Ref-NeRF-style diffuse/specular split.

    Adds a view-independent diffuse head fed from geo features + appearance embedding, while the main
    color MLP focuses on view-dependent (specular-like) effects. This makes it easier to keep albedo
    separate from highlights and reduces pressure to encode specular behavior into geometry."""
    use_specular_tint: bool = False
    """Enable Ref-NeRF-style specular tint.

    Learns an RGB tint for the specular component so the network can represent colored specular (metals)
    instead of assuming neutral/white highlights."""
    use_reflections: bool = False
    """Use reflection directions for view encoding as in Ref-NeRF.

    When enabled, the color MLP sees features derived from both the view direction and its reflection
    about the surface normal, improving specular highlight placement and reflection-like view dependence."""
    use_n_dot_v: bool = False
    """Provide n·v (cosine of view incidence) to the color MLP.

    This gives the network an explicit angle-of-incidence cue, making limb darkening, foreshortening,
    and Fresnel-like intensity ramps easier to learn."""
    enable_pred_roughness: bool = False
    """Predict a PBR-style roughness in [0, 1] and use it to mix view and reflection encodings.

    With `use_reflections=True`, roughness=0 (specular) relies purely on reflection directions and
    roughness=1 (diffuse) uses only view directions, giving an interpretable roughness map and a
    simple roughness-dependent bias on specular sharpness (no full microfacet BRDF)."""
    roughness_blend_space: Literal["encoding", "direction"] = "encoding"
    """Where to mix view/reflection signals when `enable_pred_roughness=True` and `use_reflections=True`.

    - "encoding": encode view and reflection directions separately, then blend encoded features (default).
    - "direction": blend the raw directions first, then encode once (encoding is non-linear, so this differs).
    """
    use_roughness_in_color_mlp: bool = False
    """Append the predicted roughness (scalar) as an extra input to the view-dependent color MLP.

    Requires `enable_pred_roughness=True`.
    """
    use_fresnel_term: bool = False
    """Append a Schlick-style Fresnel term (scalar) as an extra input to the view-dependent color MLP."""
    specular_exclude_geo_features: bool = False
    """When use_diffuse_color=True, exclude geo_features from the specular MLP.

    Forces the specular branch to be purely view-dependent, with all spatial color
    variation going through the diffuse branch. Recommended for scenes with uniform
    specular behavior (e.g., plastic objects like lego)."""
    use_roughness_gated_specular: bool = False
    """Gate the specular contribution by (1 - roughness).

    When enabled with enable_pred_roughness=True and use_diffuse_color=True, the
    final color becomes: rgb = diffuse + specular * (1 - roughness).
    This allows rough surfaces to have minimal specular contribution."""
    learned_specular_scale: bool = False
    """Learn a per-point specular scale instead of using fixed 0.5.

    Predicts a scalar in [0, 1] from geo_features that multiplies the specular
    contribution, allowing the network to control specular intensity spatially.
    Requires use_diffuse_color=True and excludes use_specular_tint."""
    color_model: Literal["mlp", "pbr"] = "mlp"
    """How the field turns geometry features into colour.

    - "mlp": a view-dependent colour MLP, optionally with the Ref-NeRF-style flags above.
    - "pbr": a metallic-roughness material (base colour, roughness, metallic) lit by one learned environment
      light with split-sum image-based lighting; conditioned on the appearance embedding when that is enabled.
      Incompatible with the Ref-NeRF colour flags above. Emits per-sample "diffuse" (base colour, sRGB),
      "roughness", "metallic" and "specular" (sRGB) next to the shaded RGB.
    """
    env_light_hidden_dim: int = 64
    """Width of the environment light MLP (color_model="pbr")."""
    env_light_deg_view: int = 4
    """Number of spherical harmonic degrees 1, 2, 4, ... in the environment light's directional encoding.
    The highest degree, 2^(deg - 1), bounds the sharpest reflection the light can show."""
    pbr_roughness_init: float = 0.5
    """Roughness every surface starts from (color_model="pbr"), in (0, 1)."""
    rgb_padding: float = 0.001
    """Padding added to the RGB outputs"""
    off_axis: bool = False
    """whether to use off axis encoding from mipnerf360"""
    use_numerical_gradients: bool = False
    """whether to use numercial gradients"""
    num_levels: int = 16
    """number of levels for multi-resolution hash grids"""
    max_res: int = 2048
    """max resolution for multi-resolution hash grids"""
    base_res: int = 16
    """base resolution for multi-resolution hash grids"""
    log2_hashmap_size: int = 19
    """log2 hash map size for multi-resolution hash grids"""
    hash_features_per_level: int = 2
    """number of features per level for multi-resolution hash grids"""
    hash_smoothstep: bool = True
    """whether to use smoothstep for multi-resolution hash grids"""
    use_position_encoding: bool = True
    """whether to use positional encoding as input for geometric network"""


class SDFField(Field):
    """_summary_

    Args:
        Field (_type_): _description_
    """

    config: SDFFieldConfig

    def __init__(
        self,
        config: SDFFieldConfig,
        aabb,
        num_images: int,
        use_average_appearance_embedding: bool = False,
        spatial_distortion: Optional[SpatialDistortion] = None,
        device: Optional[torch.device | str] = None,
    ) -> None:
        super().__init__()
        self.config = config
        if self.config.use_roughness_in_color_mlp and not self.config.enable_pred_roughness:
            raise ValueError("`use_roughness_in_color_mlp=True` requires `enable_pred_roughness=True`.")
        if self.config.specular_exclude_geo_features and not self.config.use_diffuse_color:
            raise ValueError("`specular_exclude_geo_features=True` requires `use_diffuse_color=True`.")
        if self.config.use_roughness_gated_specular and not (
            self.config.enable_pred_roughness and self.config.use_diffuse_color
        ):
            raise ValueError(
                "`use_roughness_gated_specular=True` requires both `enable_pred_roughness=True` "
                "and `use_diffuse_color=True`."
            )
        if self.config.learned_specular_scale and not self.config.use_diffuse_color:
            raise ValueError("`learned_specular_scale=True` requires `use_diffuse_color=True`.")
        if self.config.learned_specular_scale and self.config.use_specular_tint:
            raise ValueError("`learned_specular_scale=True` and `use_specular_tint=True` both scale the specular term.")
        if self.config.color_model == "pbr":
            ref_nerf_flags = (
                "use_diffuse_color",
                "use_specular_tint",
                "use_reflections",
                "use_n_dot_v",
                "enable_pred_roughness",
                "use_roughness_in_color_mlp",
                "use_fresnel_term",
                "specular_exclude_geo_features",
                "use_roughness_gated_specular",
                "learned_specular_scale",
            )
            enabled = [name for name in ref_nerf_flags if getattr(self.config, name)]
            if enabled:
                raise ValueError(f"`color_model='pbr'` is incompatible with {enabled}.")

        # TODO do we need aabb here?
        self.aabb = Parameter(aabb, requires_grad=False)

        self.spatial_distortion = spatial_distortion
        self.num_images = num_images

        self.embedding_appearance = Embedding(self.num_images, self.config.appearance_embedding_dim)
        self.use_average_appearance_embedding = use_average_appearance_embedding
        self.use_grid_feature = self.config.use_grid_feature
        self.divide_factor = self.config.divide_factor

        self.num_levels = self.config.num_levels
        self.max_res = self.config.max_res
        self.base_res = self.config.base_res
        self.log2_hashmap_size = self.config.log2_hashmap_size
        self.features_per_level = self.config.hash_features_per_level
        use_hash = True
        smoothstep = self.config.hash_smoothstep
        self.growth_factor = np.exp((np.log(self.max_res) - np.log(self.base_res)) / (self.num_levels - 1))

        if self.config.encoding_type == "hash":
            # feature encoding
            device_str = str(device) if device is not None else None
            use_tcnn = tcnn is not None and device_str is not None and device_str.startswith("cuda")
            if device_str is not None and device_str.startswith("cuda") and tcnn is None:
                warnings.warn(
                    "CUDA device requested but tinycudann is unavailable; using PyTorch hash encoding fallback.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            if use_tcnn:
                self.encoding = tcnn.Encoding(
                    n_input_dims=3,
                    encoding_config={
                        "otype": "HashGrid" if use_hash else "DenseGrid",
                        "n_levels": self.num_levels,
                        "n_features_per_level": self.features_per_level,
                        "log2_hashmap_size": self.log2_hashmap_size,
                        "base_resolution": self.base_res,
                        "per_level_scale": self.growth_factor,
                        "interpolation": "Smoothstep" if smoothstep else "Linear",
                    },
                )
            else:
                # CPU-only / no-tcnn fallback for tests and non-CUDA installs
                self.encoding = HashEncoding(
                    num_levels=self.num_levels,
                    min_res=self.base_res,
                    max_res=self.max_res,
                    log2_hashmap_size=self.log2_hashmap_size,
                    features_per_level=self.features_per_level,
                    implementation="torch",
                )
            self.hash_encoding_mask = torch.ones(
                self.num_levels * self.features_per_level,
                dtype=torch.float32,
            )

        elif self.config.encoding_type == "periodic":
            print("using periodic encoding")
            self.encoding = PeriodicVolumeEncoding(
                num_levels=self.num_levels,
                min_res=self.base_res,
                max_res=self.max_res,
                log2_hashmap_size=18,  # 64 ** 3 = 2^18
                features_per_level=self.features_per_level,
                smoothstep=smoothstep,
            )
        elif self.config.encoding_type == "tensorf_vm":
            print("using tensor vm")
            self.encoding = TensorVMEncoding(128, 24, smoothstep=smoothstep)

        # we concat inputs position ourselves
        self.position_encoding = NeRFEncoding(
            in_dim=3,
            num_frequencies=self.config.position_encoding_max_degree,
            min_freq_exp=0.0,
            max_freq_exp=self.config.position_encoding_max_degree - 1,
            include_input=False,
            off_axis=self.config.off_axis,
        )

        self.direction_encoding = NeRFEncoding(
            in_dim=3, num_frequencies=4, min_freq_exp=0.0, max_freq_exp=3.0, include_input=True
        )

        # TODO move it to field components
        # MLP with geometric initialization
        dims = [self.config.hidden_dim for _ in range(self.config.num_layers)]
        if hasattr(self.encoding, "n_output_dims"):
            self.encoding_out_dim = int(self.encoding.n_output_dims)  # type: ignore[attr-defined]
        else:
            self.encoding_out_dim = int(self.encoding.get_out_dim())
        in_dim = 3 + self.position_encoding.get_out_dim() + self.encoding_out_dim
        dims = [in_dim] + dims + [1 + self.config.geo_feat_dim]
        self.num_layers = len(dims)
        # TODO check how to merge skip_in to config
        self.skip_in = [4]

        for layer_idx in range(0, self.num_layers - 1):
            if layer_idx + 1 in self.skip_in:
                out_dim = dims[layer_idx + 1] - dims[0]
            else:
                out_dim = dims[layer_idx + 1]

            lin = nn.Linear(dims[layer_idx], out_dim)

            if self.config.geometric_init:
                if layer_idx == self.num_layers - 2:
                    if not self.config.inside_outside:
                        torch.nn.init.normal_(lin.weight, mean=np.sqrt(np.pi) / np.sqrt(dims[layer_idx]), std=0.0001)
                        torch.nn.init.constant_(lin.bias, -self.config.bias)
                    else:
                        torch.nn.init.normal_(lin.weight, mean=-np.sqrt(np.pi) / np.sqrt(dims[layer_idx]), std=0.0001)
                        torch.nn.init.constant_(lin.bias, self.config.bias)
                elif layer_idx == 0:
                    torch.nn.init.constant_(lin.bias, 0.0)
                    torch.nn.init.constant_(lin.weight[:, 3:], 0.0)
                    torch.nn.init.normal_(lin.weight[:, :3], 0.0, np.sqrt(2) / np.sqrt(out_dim))
                elif layer_idx in self.skip_in:
                    torch.nn.init.constant_(lin.bias, 0.0)
                    torch.nn.init.normal_(lin.weight, 0.0, np.sqrt(2) / np.sqrt(out_dim))
                    torch.nn.init.constant_(lin.weight[:, -(dims[0] - 3) :], 0.0)
                else:
                    torch.nn.init.constant_(lin.bias, 0.0)
                    torch.nn.init.normal_(lin.weight, 0.0, np.sqrt(2) / np.sqrt(out_dim))

            if self.config.weight_norm:
                lin = nn.utils.parametrizations.weight_norm(lin)
            setattr(self, "glin" + str(layer_idx), lin)

        # laplace function for transform sdf to density from VolSDF
        self.laplace_density = LaplaceDensity(init_val=self.config.beta_init)
        # self.laplace_density = SigmoidDensity(init_val=self.config.beta_init)

        # TODO use different name for beta_init for config
        # deviation_network to compute alpha from sdf from NeuS
        self.deviation_network = SingleVarianceNetwork(init_val=self.config.beta_init)

        # diffuse, specular tint, roughness, and specular scale layers
        if self.config.use_diffuse_color:
            self.diffuse_color_pred = nn.Linear(self.config.geo_feat_dim, 3)
        if self.config.use_specular_tint:
            self.specular_tint_pred = nn.Linear(self.config.geo_feat_dim, 3)
        if self.config.enable_pred_roughness:
            self.roughness_pred = nn.Linear(self.config.geo_feat_dim, 1)
        if self.config.learned_specular_scale:
            self.specular_scale_pred = nn.Linear(self.config.geo_feat_dim, 1)

        if self.config.color_model == "pbr":
            # Base colour (3, linear), roughness (1), metallic (1). The biases start every surface as a grey
            # (0.25 linear, about 0.54 sRGB), nearly dielectric material of roughness `pbr_roughness_init`.
            self.material_pred = nn.Linear(self.config.geo_feat_dim, 5)
            r = self.config.pbr_roughness_init
            with torch.no_grad():
                self.material_pred.bias.copy_(torch.tensor([-math.log(3.0)] * 3 + [math.log(r / (1 - r)), -3.0]))
            condition_dim = self.config.appearance_embedding_dim if self.config.use_appearance_embedding else 0
            self.env_light = EnvironmentLight(
                deg_view=self.config.env_light_deg_view,
                hidden_dim=self.config.env_light_hidden_dim,
                condition_dim=condition_dim,
            )
        else:
            self._build_color_network()

        self.softplus = nn.Softplus(beta=100)
        self.relu = nn.ReLU()
        self.sigmoid = torch.nn.Sigmoid()

        self._cos_anneal_ratio = 1.0
        self.numerical_gradients_delta = 0.0001

    def _build_color_network(self) -> None:
        """View-dependent colour MLP of color_model="mlp"."""
        dims = [self.config.hidden_dim_color for _ in range(self.config.num_layers_color)]
        if self.config.use_diffuse_color:
            in_dim = self.direction_encoding.get_out_dim() + self.embedding_appearance.get_out_dim()
            if not self.config.specular_exclude_geo_features:
                in_dim += self.config.geo_feat_dim
        else:
            # point, view_direction, normal, feature, embedding
            in_dim = (
                3
                + self.direction_encoding.get_out_dim()
                + 3
                + self.config.geo_feat_dim
                + self.embedding_appearance.get_out_dim()
            )
        if self.config.use_n_dot_v:
            in_dim += 1
        if self.config.use_roughness_in_color_mlp:
            in_dim += 1
        if self.config.use_fresnel_term:
            in_dim += 1

        dims = [in_dim] + dims + [3]
        self.num_layers_color = len(dims)

        for layer_idx in range(0, self.num_layers_color - 1):
            out_dim = dims[layer_idx + 1]
            lin = nn.Linear(dims[layer_idx], out_dim)
            torch.nn.init.kaiming_uniform_(lin.weight.data)
            torch.nn.init.zeros_(lin.bias.data)

            if self.config.weight_norm:
                lin = nn.utils.parametrizations.weight_norm(lin)
            setattr(self, "clin" + str(layer_idx), lin)

    def set_cos_anneal_ratio(self, anneal: float) -> None:
        """Set the anneal value for the proposal network."""
        self._cos_anneal_ratio = anneal

    def update_mask(self, level: int):
        self.hash_encoding_mask[:] = 1.0
        self.hash_encoding_mask[level * self.features_per_level :] = 0

    def save_hash_level_mask(self, level: int) -> None:
        """Starts the hash grid at ``level`` levels and saves the mask with the checkpoint, so a run that stops
        before its last level is evaluated and exported with the levels it trained."""
        if self.config.encoding_type != "hash":
            raise ValueError(f"coarse-to-fine levels need encoding_type 'hash', not {self.config.encoding_type!r}")
        mask = self.hash_encoding_mask
        del self.hash_encoding_mask
        self.register_buffer("hash_encoding_mask", mask)
        self.update_mask(level)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        key = prefix + "hash_encoding_mask"
        if "hash_encoding_mask" in self._buffers and key not in state_dict:
            # a checkpoint from before the mask was saved: its run ended with every level on
            state_dict[key] = torch.ones_like(self.hash_encoding_mask)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def encoding_param_groups(self, encoding_lr: float) -> list[dict[str, Any]]:
        """The field's parameters as two optimizer groups: the grid encoding at ``encoding_lr`` and the rest (MLPs,
        density, appearance) at the optimizer's own rate. Schedulers scale both groups by the same factor."""
        encoding = list(self.encoding.parameters())
        encoding_ids = {id(p) for p in encoding}
        rest = [p for p in self.parameters() if id(p) not in encoding_ids]
        return [{"params": rest}, {"params": encoding, "lr": encoding_lr}]

    def forward_geonetwork(self, inputs):
        """forward the geonetwork"""
        if self.use_grid_feature:
            # TODO normalize inputs depending on the whether we model the background or not
            positions = (inputs + 2.0) / 4.0
            # positions = (inputs + 1.0) / 2.0
            feature = self.encoding(positions)
            # mask feature
            feature = feature * self.hash_encoding_mask.to(feature.device)
        else:
            feature = torch.zeros_like(inputs[:, :1].repeat(1, self.encoding_out_dim))

        pe = self.position_encoding(inputs)
        if not self.config.use_position_encoding:
            pe = torch.zeros_like(pe)

        inputs = torch.cat((inputs, pe, feature), dim=-1)

        x = inputs

        for layer_idx in range(0, self.num_layers - 1):
            lin = getattr(self, "glin" + str(layer_idx))

            if layer_idx in self.skip_in:
                x = torch.cat([x, inputs], 1) / np.sqrt(2)

            x = lin(x)

            if layer_idx < self.num_layers - 2:
                x = self.softplus(x)
        return x

    def get_sdf(self, ray_samples: RaySamples):
        """predict the sdf value for ray samples"""
        positions = ray_samples.frustums.get_start_positions()
        positions_flat = positions.view(-1, 3)
        h = self.forward_geonetwork(positions_flat).view(*ray_samples.frustums.shape, -1)
        sdf, _ = torch.split(h, [1, self.config.geo_feat_dim], dim=-1)
        return sdf

    def set_numerical_gradients_delta(self, delta: float) -> None:
        """Set the delta value for numerical gradient."""
        self.numerical_gradients_delta = delta

    def gradient(self, x, skip_spatial_distortion=False, return_sdf=False):
        """compute the gradient of the ray"""
        if self.spatial_distortion is not None and not skip_spatial_distortion:
            x = self.spatial_distortion(x)

        # compute gradient in contracted space
        if self.config.use_numerical_gradients:
            # https://github.com/bennyguo/instant-nsr-pl/blob/main/models/geometry.py#L173
            delta = self.numerical_gradients_delta
            points = torch.stack(
                [
                    x + torch.as_tensor([delta, 0.0, 0.0]).to(x),
                    x + torch.as_tensor([-delta, 0.0, 0.0]).to(x),
                    x + torch.as_tensor([0.0, delta, 0.0]).to(x),
                    x + torch.as_tensor([0.0, -delta, 0.0]).to(x),
                    x + torch.as_tensor([0.0, 0.0, delta]).to(x),
                    x + torch.as_tensor([0.0, 0.0, -delta]).to(x),
                ],
                dim=0,
            )

            points_sdf = self.forward_geonetwork(points.view(-1, 3))[..., 0].view(6, *x.shape[:-1])
            gradients = torch.stack(
                [
                    0.5 * (points_sdf[0] - points_sdf[1]) / delta,
                    0.5 * (points_sdf[2] - points_sdf[3]) / delta,
                    0.5 * (points_sdf[4] - points_sdf[5]) / delta,
                ],
                dim=-1,
            )
        else:
            x.requires_grad_(True)

            y = self.forward_geonetwork(x)[:, :1]
            d_output = torch.ones_like(y, requires_grad=False, device=y.device)
            gradients = torch.autograd.grad(
                outputs=y, inputs=x, grad_outputs=d_output, create_graph=True, retain_graph=True, only_inputs=True
            )[0]
        if not return_sdf:
            return gradients
        else:
            return gradients, points_sdf

    def get_density(self, ray_samples: RaySamples):
        """Computes and returns the densities."""
        positions = ray_samples.frustums.get_start_positions()
        positions_flat = positions.view(-1, 3)
        h = self.forward_geonetwork(positions_flat).view(*ray_samples.frustums.shape, -1)
        sdf, geo_feature = torch.split(h, [1, self.config.geo_feat_dim], dim=-1)
        density = self.laplace_density(sdf)
        return density, geo_feature

    @torch.amp.autocast("cuda", enabled=False)
    def get_alpha(self, ray_samples: RaySamples, sdf=None, gradients=None):
        """compute alpha from sdf as in NeuS"""
        if sdf is None or gradients is None:
            inputs = ray_samples.frustums.get_start_positions()
            inputs.requires_grad_(True)
            with torch.enable_grad():
                h = self.forward_geonetwork(inputs)
                sdf, _ = torch.split(h, [1, self.config.geo_feat_dim], dim=-1)
            d_output = torch.ones_like(sdf, requires_grad=False, device=sdf.device)
            gradients = torch.autograd.grad(
                outputs=sdf,
                inputs=inputs,
                grad_outputs=d_output,
                create_graph=True,
                retain_graph=True,
                only_inputs=True,
            )[0]

        inv_s = self.deviation_network.get_variance()  # Single parameter

        true_cos = (ray_samples.frustums.directions * gradients).sum(-1, keepdim=True)

        # anneal as NeuS
        cos_anneal_ratio = self._cos_anneal_ratio

        # "cos_anneal_ratio" grows from 0 to 1 in the beginning training iterations. The anneal strategy below makes
        # the cos value "not dead" at the beginning training iterations, for better convergence.
        iter_cos = -(
            F.relu(-true_cos * 0.5 + 0.5) * (1.0 - cos_anneal_ratio) + F.relu(-true_cos) * cos_anneal_ratio
        )  # always non-positive

        # Estimate signed distances at section points
        estimated_next_sdf = sdf + iter_cos * ray_samples.deltas * 0.5
        estimated_prev_sdf = sdf - iter_cos * ray_samples.deltas * 0.5

        prev_cdf = torch.sigmoid(estimated_prev_sdf * inv_s)
        next_cdf = torch.sigmoid(estimated_next_sdf * inv_s)

        p = prev_cdf - next_cdf
        c = prev_cdf

        alpha = ((p + 1e-5) / (c + 1e-5)).clip(0.0, 1.0)

        # HF-NeuS
        # # sigma
        # cdf = torch.sigmoid(sdf * inv_s)
        # e = inv_s * (1 - cdf) * (-iter_cos) * ray_samples.deltas
        # alpha = (1 - torch.exp(-e)).clip(0.0, 1.0)

        return alpha

    def get_occupancy(self, sdf):
        """compute occupancy as in UniSurf"""
        occupancy = self.sigmoid(-10.0 * sdf)
        return occupancy

    def get_appearance_embedding(self, camera_indices: TensorType, batch_shape: torch.Size) -> TensorType:
        """Per-image appearance code.

        Training: the image's code, shaped like `camera_indices` (zeros unless `use_appearance_embedding`).
        Eval: the mean code if `use_average_appearance_embedding`, else zeros, shaped `batch_shape`.
        """
        if self.training:
            embedded = self.embedding_appearance(camera_indices)
            return embedded if self.config.use_appearance_embedding else torch.zeros_like(embedded)
        if self.use_average_appearance_embedding:
            return torch.ones((*batch_shape, 1), device=camera_indices.device) * self.embedding_appearance.mean(dim=0)
        return torch.zeros((*batch_shape, self.config.appearance_embedding_dim), device=camera_indices.device)

    def get_pbr_outputs(
        self, directions: TensorType, gradients: TensorType, geo_features: TensorType, camera_indices: TensorType
    ) -> dict[str, TensorType]:
        """Shade samples with the metallic-roughness material under the environment light (color_model="pbr").

        Args:
            directions: ray directions (camera -> point), (N, 3).
            gradients: SDF gradients, (N, 3).
            geo_features: geometry features, (..., geo_feat_dim) with N entries.
            camera_indices: camera index per sample.

        Returns:
            (N, C) tensors: "rgb" (shaded, sRGB, padded like the MLP colours), "diffuse" (base colour, sRGB),
            "roughness", "metallic", "specular" (specular radiance, sRGB).
        """
        material = self.material_pred(geo_features.view(-1, self.config.geo_feat_dim))
        base = torch.sigmoid(material[:, :3])
        roughness = torch.sigmoid(material[:, 3:4])
        metallic = torch.sigmoid(material[:, 4:5])

        normals = F.normalize(gradients, p=2, dim=-1)
        view = -directions
        refdirs = reflect(view, normals)
        n_dot_v = (normals * view).sum(-1, keepdim=True).clamp(0.0, 1.0)
        condition = None
        if self.config.use_appearance_embedding:
            condition = self.get_appearance_embedding(camera_indices, directions.shape[:-1]).view(
                -1, self.config.appearance_embedding_dim
            )
        specular_light = self.env_light(refdirs, ggx_kappa_inv(roughness), condition)
        diffuse_light = self.env_light(normals, torch.full_like(roughness, IRRADIANCE_KAPPA_INV), condition)
        diffuse, specular = split_sum_shading(base, metallic, roughness, n_dot_v, specular_light, diffuse_light)

        rgb = linear_to_srgb(diffuse + specular).clamp(0, 1)
        rgb = rgb * (1 + 2 * self.config.rgb_padding) - self.config.rgb_padding
        return {
            "rgb": rgb,
            "diffuse": linear_to_srgb(base).clamp(0, 1),
            "roughness": roughness,
            "metallic": metallic,
            "specular": linear_to_srgb(specular).clamp(0, 1),
        }

    def get_colors(self, points, directions, gradients, geo_features, camera_indices):
        """Compute view-dependent colors with Ref-NeRF-inspired BRDF signals.

        - Diffuse/specular split (`use_diffuse_color`) separates view-independent albedo from
          view-dependent components.
        - Specular tint (`use_specular_tint`) lets the model learn colored specular (metals).
        - Reflection encoding (`use_reflections`) provides reflection-direction features for
          more accurate highlight and reflection placement.
        - Roughness (`enable_pred_roughness`) in [0, 1] mixes view and reflection encodings
          (0 = fully specular / reflection-dir, 1 = fully diffuse / view-dir).
        - n·v (`use_n_dot_v`) explicitly encodes angle of incidence for Fresnel/foreshortening-
          like behavior.
        - Exclude geo features (`specular_exclude_geo_features`) forces the specular MLP to be
          purely view-dependent, with all spatial color going through diffuse.
        - Roughness gating (`use_roughness_gated_specular`) multiplies specular by (1 - roughness)
          so rough surfaces contribute less specular.
        - Learned specular scale (`learned_specular_scale`) replaces the fixed 0.5 multiplier
          with a per-point learned value.

        All effects are realized through a learned MLP; this is not a full analytic microfacet
        BRDF and there is no explicit environment lighting.

        Args:
            points: Sample positions (unused for shading, reserved for spatial variation).
            directions: View directions, shape (..., 3).
            gradients: SDF gradients used to compute normals, shape (..., 3).
            geo_features: Geometry features from the SDF network.
            camera_indices: Per-ray camera indices for appearance embedding.

        Returns:
            If `use_diffuse_color` is False: RGB colors, shape (..., 3).
            If `use_diffuse_color` is True: tuple of (rgb, diffuse, specular) plus optional
                tint, roughness, specular_scale depending on config.
        """

        # diffuse color, specular tint, roughness, and specular scale
        if self.config.use_diffuse_color:
            raw_rgb_diffuse = self.diffuse_color_pred(geo_features.view(-1, self.config.geo_feat_dim))
        if self.config.use_specular_tint:
            tint = self.sigmoid(self.specular_tint_pred(geo_features.view(-1, self.config.geo_feat_dim)))
        if self.config.enable_pred_roughness:
            roughness = self.sigmoid(self.roughness_pred(geo_features.view(-1, self.config.geo_feat_dim)))
        if self.config.learned_specular_scale:
            specular_scale = self.sigmoid(self.specular_scale_pred(geo_features.view(-1, self.config.geo_feat_dim)))

        normals = F.normalize(gradients, p=2, dim=-1)

        # Encode view and (optionally) reflection directions, with optional roughness-controlled blending.
        if self.config.use_reflections:
            # https://github.com/google-research/multinerf/blob/5d4c82831a9b94a87efada2eee6a993d530c4226/internal/ref_utils.py#L22
            refdirs = 2.0 * torch.sum(normals * -directions, axis=-1, keepdims=True) * normals + directions

            if self.config.roughness_blend_space == "direction":
                if self.config.enable_pred_roughness:
                    # roughness in [0, 1]: 0=specular (reflection dir), 1=diffuse (view dir)
                    mix_dirs = directions * roughness + refdirs * (1.0 - roughness)
                else:
                    mix_dirs = 0.5 * (directions + refdirs)
                d = self.direction_encoding(mix_dirs)
            else:
                d_view = self.direction_encoding(directions)
                d_ref = self.direction_encoding(refdirs)
                if self.config.enable_pred_roughness:
                    # roughness in [0, 1]: 0=specular (reflection dir), 1=diffuse (view dir)
                    d = d_view * roughness + d_ref * (1.0 - roughness)
                else:
                    # if roughness is not predicted, fall back to a simple average
                    d = 0.5 * (d_view + d_ref)
        else:
            d = self.direction_encoding(directions)

        # appearance
        embedded_appearance = self.get_appearance_embedding(camera_indices, directions.shape[:-1])
        if self.config.use_diffuse_color:
            h = [
                d,
                embedded_appearance.view(-1, self.config.appearance_embedding_dim),
            ]
            if not self.config.specular_exclude_geo_features:
                h.insert(1, geo_features.view(-1, self.config.geo_feat_dim))
        else:
            h = [
                points,
                d,
                gradients,
                geo_features.view(-1, self.config.geo_feat_dim),
                embedded_appearance.view(-1, self.config.appearance_embedding_dim),
            ]

        if self.config.use_n_dot_v:
            # `directions` points from camera -> point (ray direction). View vector is point -> camera = -directions.
            n_dot_v = torch.sum(normals * (-directions), dim=-1, keepdims=True)
            h.append(n_dot_v)
        if self.config.use_roughness_in_color_mlp:
            h.append(roughness)
        if self.config.use_fresnel_term:
            # Schlick Fresnel uses cos(theta) between normal and view vector (point -> camera).
            n_dot_v_f = torch.sum(normals * (-directions), dim=-1, keepdims=True).clamp(0.0, 1.0)
            if self.config.use_specular_tint:
                f0 = tint.mean(dim=-1, keepdims=True).clamp(0.0, 1.0)
            else:
                f0 = torch.full_like(n_dot_v_f, 0.04)
            fresnel = f0 + (1.0 - f0) * (1.0 - n_dot_v_f).pow(5.0)
            h.append(fresnel)

        h = torch.cat(h, dim=-1)

        for layer_idx in range(0, self.num_layers_color - 1):
            lin = getattr(self, "clin" + str(layer_idx))

            h = lin(h)

            if layer_idx < self.num_layers_color - 2:
                h = self.relu(h)

        rgb = self.sigmoid(h)

        if self.config.use_diffuse_color:
            # Initialize linear diffuse color around 0.25, so that the combined
            # linear color is initialized around 0.5.
            diffuse_linear = self.sigmoid(raw_rgb_diffuse - math.log(3.0))

            # Determine specular scale: learned, tinted, or fixed 0.5
            if self.config.use_specular_tint:
                specular_linear = tint * rgb
            elif self.config.learned_specular_scale:
                specular_linear = specular_scale * rgb
            else:
                specular_linear = 0.5 * rgb

            # Optionally gate specular by roughness: rough surfaces get less specular
            if self.config.use_roughness_gated_specular:
                specular_linear = specular_linear * (1.0 - roughness)

            # Combine specular and diffuse components and tone map to sRGB.
            rgb = linear_to_srgb(specular_linear + diffuse_linear).clamp(0, 1)

        # Apply padding, mapping color to [-rgb_padding, 1+rgb_padding].
        rgb = rgb * (1 + 2 * self.config.rgb_padding) - self.config.rgb_padding
        if self.config.use_diffuse_color:
            components: list[TensorType] = [
                rgb,
                linear_to_srgb(2 * diffuse_linear).clamp(0, 1),
                linear_to_srgb(specular_linear).clamp(0, 1),
            ]
            if self.config.use_specular_tint:
                components.append(linear_to_srgb(tint).clamp(0, 1))
            if self.config.enable_pred_roughness:
                components.append(roughness)
            if self.config.learned_specular_scale:
                components.append(specular_scale)
            return tuple(components)
        return rgb

    def get_outputs(self, ray_samples: RaySamples, return_alphas: bool = False, return_occupancy: bool = False):
        """compute output of ray samples"""
        if ray_samples.camera_indices is None:
            raise AttributeError("Camera indices are not provided.")

        outputs = {}

        camera_indices = ray_samples.camera_indices.squeeze()

        inputs = ray_samples.frustums.get_start_positions()
        inputs = inputs.view(-1, 3)

        directions = ray_samples.frustums.directions
        directions_flat = directions.reshape(-1, 3)

        if self.spatial_distortion is not None:
            inputs = self.spatial_distortion(inputs)
        points_norm = inputs.norm(dim=-1)
        # compute gradient in constracted space
        inputs.requires_grad_(True)
        with torch.enable_grad():
            h = self.forward_geonetwork(inputs)
            sdf, geo_feature = torch.split(h, [1, self.config.geo_feat_dim], dim=-1)

        if self.config.use_numerical_gradients:
            gradients, sampled_sdf = self.gradient(
                inputs,
                skip_spatial_distortion=True,
                return_sdf=True,
            )
            sampled_sdf = (
                sampled_sdf.view(-1, *ray_samples.frustums.directions.shape[:-1]).permute(1, 2, 0).contiguous()
            )
        else:
            d_output = torch.ones_like(sdf, requires_grad=False, device=sdf.device)
            gradients = torch.autograd.grad(
                outputs=sdf,
                inputs=inputs,
                grad_outputs=d_output,
                create_graph=True,
                retain_graph=True,
                only_inputs=True,
            )[0]
            sampled_sdf = None

        if self.config.color_model == "pbr":
            pbr_outputs = self.get_pbr_outputs(directions_flat, gradients, geo_feature, camera_indices)
            rgb = pbr_outputs.pop("rgb")
            for name, value in pbr_outputs.items():
                outputs[name] = value.view(*ray_samples.frustums.directions.shape[:-1], -1)
        else:
            rgb = self.get_colors(inputs, directions_flat, gradients, geo_feature, camera_indices)
        if isinstance(rgb, tuple):
            components = list(rgb)
            rgb = components[0]
            diffuse = components[1]
            specular = components[2]
            outputs["diffuse"] = diffuse.view(*ray_samples.frustums.directions.shape[:-1], -1)
            outputs["specular"] = specular.view(*ray_samples.frustums.directions.shape[:-1], -1)

            idx = 3
            if self.config.use_specular_tint:
                tint = components[idx]
                outputs["tint"] = tint.view(*ray_samples.frustums.directions.shape[:-1], -1)
                idx += 1
            if self.config.enable_pred_roughness:
                roughness = components[idx]
                outputs["roughness"] = roughness.view(*ray_samples.frustums.directions.shape[:-1], -1)
                idx += 1
            if self.config.learned_specular_scale:
                specular_scale = components[idx]
                outputs["specular_scale"] = specular_scale.view(*ray_samples.frustums.directions.shape[:-1], -1)

        density = self.laplace_density(sdf)

        rgb = rgb.view(*ray_samples.frustums.directions.shape[:-1], -1)
        sdf = sdf.view(*ray_samples.frustums.directions.shape[:-1], -1)
        density = density.view(*ray_samples.frustums.directions.shape[:-1], -1)
        gradients = gradients.view(*ray_samples.frustums.directions.shape[:-1], -1)
        normals = F.normalize(gradients, p=2, dim=-1)
        points_norm = points_norm.view(*ray_samples.frustums.directions.shape[:-1], -1)

        outputs.update(
            {
                FieldHeadNames.RGB: rgb,
                FieldHeadNames.DENSITY: density,
                FieldHeadNames.SDF: sdf,
                FieldHeadNames.NORMAL: normals,
                FieldHeadNames.GRADIENT: gradients,
                "points_norm": points_norm,
                "sampled_sdf": sampled_sdf,
            }
        )

        if return_alphas:
            # NeuS paper evaluates SDF at interval boundaries (t_i, t_{i+1}), but we use
            # start positions for ~3x faster training: hierarchical sampling can merge
            # samples without re-evaluating SDF since only deltas change, not starts.
            # get_alpha() compensates via first-order Taylor estimation of boundary SDFs.
            alphas = self.get_alpha(ray_samples, sdf, gradients)
            outputs.update({FieldHeadNames.ALPHA: alphas})

        if return_occupancy:
            occupancy = self.get_occupancy(sdf)
            outputs.update({FieldHeadNames.OCCUPANCY: occupancy})

        return outputs

    def forward(self, ray_samples: RaySamples, return_alphas=False, return_occupancy=False):
        """Evaluates the field at points along the ray.

        Args:
            ray_samples: Samples to evaluate field on.
        """
        field_outputs = self.get_outputs(ray_samples, return_alphas=return_alphas, return_occupancy=return_occupancy)
        return field_outputs

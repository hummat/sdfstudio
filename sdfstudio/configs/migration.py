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

"""Loading saved `config.yml` files, including those written before sdfstudio 0.12.0.

A saved config is a YAML dump of the dataclasses. Loading one restores every attribute it holds, so options that
0.12.0 removed come back as stray attributes and options it added fall back to their class defaults. The
migration maps the removed options onto their replacements where 0.12.0 can reproduce the run, drops them where
they hold their old default, and refuses the config otherwise.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from sdfstudio.configs.base_config import Config, LiveConfig
from sdfstudio.data.datamanagers.base_datamanager import FlexibleDataManagerConfig
from sdfstudio.fields.sdf_field import SDFFieldConfig
from sdfstudio.models.base_surface_model import SurfaceModelConfig

REMOVED_IN = "sdfstudio 0.12.0"

# Ref-NeRF colour options of the SDF field and their defaults before 0.12.0
_REF_NERF_DEFAULTS: dict[str, Any] = {
    "use_diffuse_color": False,
    "use_specular_tint": False,
    "use_reflections": False,
    "use_n_dot_v": False,
    "enable_pred_roughness": False,
    "roughness_blend_space": "encoding",
    "use_roughness_in_color_mlp": False,
    "use_fresnel_term": False,
    "specular_exclude_geo_features": False,
    "use_roughness_gated_specular": False,
    "learned_specular_scale": False,
}
# the one combination that became appearance "reflective"
_REFLECTIVE = {
    **_REF_NERF_DEFAULTS,
    "use_diffuse_color": True,
    "use_reflections": True,
    "use_n_dot_v": True,
    "enable_pred_roughness": True,
    "specular_exclude_geo_features": True,
}
# removed surface-model options that only have their old default to migrate from
_REMOVED_MODEL_DEFAULTS: dict[str, Any] = {
    "encoding_lr": None,
    "rgb_relative_eps": 0.05,
    "roughness_sparsity_loss_mult": 0.0,
    "mono_normal_dark_gamma": 0.0,
    "mono_normal_decay_start": 0,
    "pbr_ndf_specular_loss_mult": 0.0,
    "patch_warp_num_sources": 6,
    "patch_warp_start_step": 2000,
    "patch_warp_max_rays": 0,
}
_IID_MULTS = ("iid_albedo_loss_mult", "iid_roughness_loss_mult", "iid_metallic_loss_mult")


def load_config(path: Path) -> Config:
    """The run config saved at PATH, migrated to this version."""
    config = yaml.load(path.read_text(), Loader=yaml.Loader)
    assert isinstance(config, Config), f"{path} does not hold an sdfstudio config"
    return migrate_config(config)


def migrate_config(config: Config) -> Config:
    """Rewrites the options of CONFIG that 0.12.0 replaced, in place, and returns it.

    Raises:
        ValueError: when CONFIG relies on a removed option, naming each one.
    """
    if not hasattr(config, "live"):
        config.live = LiveConfig()  # save_config leaves it out
    model = config.pipeline.model
    if not isinstance(model, SurfaceModelConfig):
        return config
    problems = _migrate_surface_model(model, config.pipeline.datamanager)
    problems += _migrate_sdf_field(model.sdf_field)
    if problems:
        raise ValueError(
            f"This config uses options removed in {REMOVED_IN}; retrain with their replacements:\n- "
            + "\n- ".join(problems)
        )
    return config


def _pop(obj: object, name: str, default: Any) -> Any:
    """Removes the stray attribute NAME from a loaded config object and returns its value (DEFAULT if absent)."""
    return vars(obj).pop(name, default)


def _migrate_surface_model(model: SurfaceModelConfig, datamanager: object) -> list[str]:
    problems = []
    for name, default in _REMOVED_MODEL_DEFAULTS.items():
        value = _pop(model, name, default)
        if value != default:
            problems.append(f"`{name}` = {value!r}")
    if model.rgb_loss_type not in ("L1", "MSE", "Huber"):
        problems.append(f"`rgb_loss_type` = {model.rgb_loss_type!r}")
    if model.patch_warp_loss_mult > 0.0 and not isinstance(datamanager, FlexibleDataManagerConfig):
        problems.append("`patch_warp_loss_mult` > 0 on batches of rays from many images (mixed-batch patch warping)")

    if _pop(model, "background_past_object", False):
        model.background = "photo"

    albedo, roughness, metallic = (_pop(model, name, 0.0) for name in _IID_MULTS)
    if albedo == roughness == metallic == 0.0:
        pass
    elif albedo == metallic == 0.0:
        model.iid_priors, model.iid_loss_mult = "roughness", roughness
    elif albedo == roughness == metallic:
        model.iid_priors, model.iid_loss_mult = "all", albedo
    else:
        problems.append(
            f"IID prior weights albedo {albedo}, roughness {roughness}, metallic {metallic} (now `iid_priors` none, "
            "roughness or all with one `iid_loss_mult`)"
        )
    return problems


def _migrate_sdf_field(field: SDFFieldConfig) -> list[str]:
    if not vars(field).keys() & {"color_model", *_REF_NERF_DEFAULTS}:
        return []  # saved by 0.12.0 or later, so `appearance` is the one that trained
    color_model = _pop(field, "color_model", "mlp")
    flags = {name: _pop(field, name, default) for name, default in _REF_NERF_DEFAULTS.items()}
    if color_model == "pbr":
        field.appearance = "pbr"
    elif flags == _REFLECTIVE:
        field.appearance = "reflective"
    elif flags == _REF_NERF_DEFAULTS:
        field.appearance = "radiance"
    else:
        changed = {name: value for name, value in flags.items() if value != _REF_NERF_DEFAULTS[name]}
        return [f"the SDF field's colour options {changed} (now `sdf_field.appearance` radiance, reflective or pbr)"]
    return []

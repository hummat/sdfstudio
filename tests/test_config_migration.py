"""Loading run configs saved before sdfstudio 0.12.0."""

import copy
from pathlib import Path

import pytest
import yaml

from sdfstudio.configs.method_configs import method_configs
from sdfstudio.configs.migration import load_config


def _saved_config(tmp_path: Path, method: str, field: dict, model: dict) -> Path:
    """A config.yml as an older release wrote it: METHOD's config with stray FIELD and MODEL attributes and
    without the options 0.12.0 added."""
    config = copy.deepcopy(method_configs[method])
    for obj, extra, added in (
        (config.pipeline.model.sdf_field, field, ("appearance",)),
        (config.pipeline.model, model, ("background", "fg_mask_loss_mult", "iid_priors", "iid_loss_mult")),
    ):
        for name in added:
            vars(obj).pop(name, None)
        vars(obj).update(extra)
    path = tmp_path / "config.yml"
    path.write_text(yaml.dump(config), "utf8")
    return path


REFLECTIVE = {
    "use_diffuse_color": True,
    "use_reflections": True,
    "use_n_dot_v": True,
    "enable_pred_roughness": True,
    "specular_exclude_geo_features": True,
}


@pytest.mark.parametrize(
    ("field", "appearance"),
    [({}, "radiance"), ({"color_model": "pbr"}, "pbr"), (REFLECTIVE, "reflective")],
)
def test_old_colour_options_become_the_matching_appearance(tmp_path, field, appearance):
    config = load_config(_saved_config(tmp_path, "neus", {"color_model": "mlp", **field}, {}))

    sdf_field = config.pipeline.model.sdf_field
    assert sdf_field.appearance == appearance
    assert "color_model" not in vars(sdf_field) and "use_reflections" not in vars(sdf_field)


@pytest.mark.parametrize("appearance", ["pbr", "reflective"])
def test_a_current_config_keeps_its_appearance(tmp_path, appearance):
    config = copy.deepcopy(method_configs["neus-grid"])
    config.pipeline.model.sdf_field.appearance = appearance
    path = tmp_path / "config.yml"
    path.write_text(yaml.dump(config), "utf8")

    assert load_config(path).pipeline.model.sdf_field.appearance == appearance, "a 0.12.0 config was re-migrated"


def test_old_model_options_become_background_and_iid_priors(tmp_path):
    model = {
        "background_past_object": True,
        "fg_mask_loss_mult": 0.0,
        "iid_albedo_loss_mult": 0.0,
        "iid_roughness_loss_mult": 0.05,
        "iid_metallic_loss_mult": 0.0,
        "patch_warp_num_sources": 6,
        "mono_normal_decay_start": 0,
    }
    config = load_config(_saved_config(tmp_path, "neus-facto", {}, model))

    model_config = config.pipeline.model
    assert (model_config.background, model_config.get_fg_mask_loss_mult()) == ("photo", 0.0)
    assert (model_config.iid_priors, model_config.iid_loss_mult) == ("roughness", 0.05)
    assert "patch_warp_num_sources" not in vars(model_config)


@pytest.mark.parametrize(
    ("field", "model", "named"),
    [
        ({"use_diffuse_color": True, "use_specular_tint": True}, {}, "use_specular_tint"),
        ({}, {"encoding_lr": 0.01}, "encoding_lr"),
        ({}, {"mono_normal_dark_gamma": 2.0}, "mono_normal_dark_gamma"),
        ({}, {"iid_albedo_loss_mult": 0.0, "iid_roughness_loss_mult": 0.1, "iid_metallic_loss_mult": 0.1}, "IID"),
        ({}, {"patch_warp_loss_mult": 0.3}, "patch_warp_loss_mult"),
        ({}, {"rgb_loss_type": "RelativeL1"}, "RelativeL1"),
    ],
)
def test_a_config_relying_on_a_removed_option_names_it_and_the_release(tmp_path, field, model, named):
    with pytest.raises(ValueError, match=r"0\.12\.0") as error:
        load_config(_saved_config(tmp_path, "neus", field, model))

    assert named in str(error.value)

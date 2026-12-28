"""`use_anneal_beta`: the width of the SDF-to-opacity conversion follows the schedule instead of the optimizer."""

from __future__ import annotations

import pytest
import torch

from sdfstudio.data.scene_box import SceneBox
from sdfstudio.engine.callbacks import TrainingCallbackAttributes, TrainingCallbackLocation
from sdfstudio.models.neus import NeuSModelConfig
from sdfstudio.models.unisurf import UniSurfModelConfig
from sdfstudio.models.volsdf import VolSDFModelConfig

SCHEDULE = {"beta_anneal_init": 0.1, "beta_anneal_end": 0.01, "beta_anneal_max_num_iters": 100}


def _model(config):
    scene_box = SceneBox(aabb=torch.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]))
    return config.setup(scene_box=scene_box, num_train_data=1, device="cpu").train()


def _neus_beta(field) -> torch.Tensor:
    return 1.0 / field.deviation_network.get_variance()


def _volsdf_beta(field) -> torch.Tensor:
    return field.laplace_density.get_beta()


@pytest.mark.parametrize(("config", "beta"), [(NeuSModelConfig, _neus_beta), (VolSDFModelConfig, _volsdf_beta)])
@pytest.mark.parametrize("anneal", [False, True])
def test_beta_follows_the_schedule_only_when_annealed(config, beta, anneal):
    model = _model(config(use_anneal_beta=anneal, background_model="none", **SCHEDULE))
    optimizer = torch.optim.Adam(model.get_param_groups()["fields"], lr=0.01)
    callbacks = model.get_training_callbacks(TrainingCallbackAttributes(None, None, None, None, None))
    initial = beta(model.field).item()

    after_step = []
    for step in (0, 50, 100, 200):
        for callback in callbacks:
            if TrainingCallbackLocation.BEFORE_TRAIN_ITERATION in callback.where_to_run:
                callback.run_callback(step)
        sdf = model.field.forward_geonetwork(torch.rand(4, 3))[:, :1]
        optimizer.zero_grad()
        (beta(model.field) * sdf.square().mean() + sdf.mean()).sum().backward()
        optimizer.step()
        after_step.append(beta(model.field).item())

    if anneal:
        # 0.1 / (1 + 9 * 0.5^0.8) at half time; the Laplace density adds its floor of 1e-4
        assert after_step == pytest.approx([0.1, 0.016210, 0.01, 0.01], abs=1.1e-4)
    else:
        assert after_step[0] != initial and after_step[-1] != after_step[0], "beta is no longer learned"


def test_unisurf_refuses_to_anneal_the_beta_it_does_not_have():
    with pytest.raises(ValueError, match="use_anneal_beta"):
        _model(UniSurfModelConfig(use_anneal_beta=True))

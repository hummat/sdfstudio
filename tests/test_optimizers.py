import pytest
import torch
from torch.nn import Parameter

from sdfstudio.engine.optimizers import AdamOptimizerConfig, Optimizers
from sdfstudio.engine.schedulers import NeuSSchedulerConfig


def test_mixed_precision_steps_past_an_optimizer_without_gradients():
    """background_model "none" keeps a frozen dummy parameter group; mixed precision must still train."""
    used, dummy = Parameter(torch.ones(2)), Parameter(torch.ones(1), requires_grad=False)
    config = {name: {"optimizer": AdamOptimizerConfig(lr=0.1), "scheduler": None} for name in ("fields", "bg")}
    optimizers = Optimizers(config, {"fields": [used], "bg": [dummy]})
    scaler = torch.amp.GradScaler("cpu")
    scaler.scale(used.sum()).backward()
    optimizers.optimizer_scaler_step_all(scaler)
    scaler.update()
    assert not torch.equal(used.detach(), torch.ones(2)), "the group with gradients did not step"


def test_decay_branch_resumed_from_the_constant_phase_ends_at_alpha():
    """Warmup-stable-decay: a run holding the full rate, resumed at step 80 with decay_start there, decays by a
    cosine to alpha at its own max_steps and stays there."""

    def lr_at(scheduler, step):
        while scheduler.last_epoch < step:
            scheduler.optimizer.step()
            scheduler.step()
        return scheduler.optimizer.param_groups[0]["lr"]

    def scheduler(**kwargs):
        optimizer = torch.optim.SGD([Parameter(torch.ones(1))], lr=1.0)
        return NeuSSchedulerConfig(warm_up_end=10, learning_rate_alpha=0.05, **kwargs).setup(optimizer)

    constant = scheduler(max_steps=200, decay_start=200)
    assert lr_at(constant, 5) == 0.5, "linear warmup"
    assert lr_at(constant, 80) == 1.0, "the full rate until decay_start"
    branch = scheduler(max_steps=100, decay_start=80)
    branch.load_state_dict(constant.state_dict())
    assert lr_at(branch, 90) == pytest.approx(0.525), "half-way down the cosine"
    assert lr_at(branch, 100) == 0.05 and lr_at(branch, 120) == 0.05, "alpha from max_steps on"

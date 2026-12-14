import torch
from torch.nn import Parameter

from sdfstudio.engine.optimizers import AdamOptimizerConfig, Optimizers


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

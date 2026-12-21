"""
Test losses
"""

import pytest
import torch

from sdfstudio.model_components.losses import L1Loss, MSELoss, censor_clipped, orientation_loss

CLIP = 250 / 255


@pytest.mark.parametrize("loss", [L1Loss(), MSELoss()])
def test_censored_rgb_loss_is_the_plain_loss_without_clipped_pixels(loss):
    gt = torch.rand(64, 3) * CLIP * 0.999
    pred = torch.rand(64, 3, requires_grad=True)

    censored = loss(censor_clipped(gt, pred, CLIP), pred)
    (censored_grad,) = torch.autograd.grad(censored, pred)
    plain = loss(gt, pred)
    (plain_grad,) = torch.autograd.grad(plain, pred)

    assert torch.equal(censored, plain)
    assert torch.equal(censored_grad, plain_grad)


def test_censored_rgb_loss_ignores_over_prediction_on_clipped_channels_only():
    # one pixel: red clipped at 1.0, green clipped at the level, blue unclipped
    gt = torch.tensor([[1.0, CLIP, 0.5]])
    pred = torch.tensor([[0.995, 1.0, 0.6]], requires_grad=True)

    loss = L1Loss(reduction="sum")(censor_clipped(gt, pred, CLIP), pred)
    (grad,) = torch.autograd.grad(loss, pred)

    assert loss.item() == pytest.approx(0.1)  # only blue's error counts
    assert grad.tolist() == [[0.0, 0.0, 1.0]]

    # a clipped channel predicted below the level is pulled up to the level, not to the GT value
    under = torch.tensor([[0.9, 0.9, 0.5]], requires_grad=True)
    loss = L1Loss(reduction="sum")(censor_clipped(gt, under, CLIP), under)
    assert loss.item() == pytest.approx(2 * (CLIP - 0.9))
    (grad,) = torch.autograd.grad(loss, under)
    assert grad.tolist() == [[-1.0, -1.0, 0.0]]


def test_orientation_loss_uses_point_to_camera_viewdirs():
    """Orientation loss should be zero when normals face the camera.

    In this codebase `viewdirs` are ray directions (camera→point), and `orientation_loss()`
    internally uses `v = -viewdirs` so that the dot product uses the point→camera view vector.
    """

    weights = torch.ones((1, 1, 1))
    normals = torch.tensor([[[0.0, 0.0, 1.0]]])  # facing +Z

    viewdirs_camera_to_point = torch.tensor([[0.0, 0.0, -1.0]])
    loss_good = orientation_loss(weights, normals, viewdirs_camera_to_point)
    assert torch.allclose(loss_good, torch.zeros_like(loss_good))

    viewdirs_point_to_camera = torch.tensor([[0.0, 0.0, 1.0]])
    loss_bad = orientation_loss(weights, normals, viewdirs_point_to_camera)
    assert torch.all(loss_bad > 0.0)

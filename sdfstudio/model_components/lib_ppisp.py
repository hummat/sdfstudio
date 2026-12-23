# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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
#
# Modified for SDFStudio from our nerfstudio fork: PyTorch only, one camera, no controller, no vignetting, applied to
# a batch of rays, and wrapped in the inverse response curve.

"""
Per-photo exposure and white balance, and the camera's response curve, for photos whose brightness changes from one to
the next. From "PPISP: Physically-Plausible Compensation and Control of Photometric Variations in Radiance Field
Reconstruction" (https://arxiv.org/abs/2601.18336, https://github.com/nv-tlabs/ppisp).

PPISP trains a linear scene and applies the learned response curve f to every render. Here a photo is
f(ISP(f^-1(render))) instead. With no exposure and colour correction this is the render itself whatever f is, so the
plain renders and exports show the scene at the photos' average (log) exposure and white balance.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# Latent to chromaticity offsets of the four control points of the white balance (blue, red, green, grey), scaled so
# that one learning rate suits all eight.
_COLOR_SCALE = torch.block_diag(
    torch.tensor([[0.0480542, -0.0043631], [-0.0043631, 0.0481283]]),
    torch.tensor([[0.0580570, -0.0179872], [-0.0179872, 0.0431061]]),
    torch.tensor([[0.0433336, -0.0180537], [-0.0180537, 0.0580500]]),
    torch.tensor([[0.0128369, -0.0034654], [-0.0034654, 0.0128158]]),
)
_CONTROL_POINTS = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0 / 3.0, 1.0 / 3.0]])
_CONTROL_INVERSE = torch.tensor([[-1.0, -1.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def _power(base: Tensor, exponent: Tensor) -> Tensor:
    """base ** exponent, with value and gradients 0 next to 0, where the slope can be infinite."""
    return torch.where(base > 1e-6, base.clamp_min(1e-6) ** exponent, 0.0)


class PPISP(nn.Module):
    """Turns a rendered colour into what the camera made of it in one training photo.

    Args:
        num_images: number of training photos
    """

    color_scale: Tensor

    def __init__(self, num_images: int):
        super().__init__()
        self.exposure = nn.Parameter(torch.zeros(num_images))
        """stops, per photo"""
        self.color = nn.Parameter(torch.zeros(num_images, 8))
        """white balance latents, per photo"""
        inverse_softplus = torch.log(torch.expm1(torch.tensor([0.7, 0.7, 0.9])))
        self.response = nn.Parameter(torch.cat([inverse_softplus, torch.zeros(1)]).repeat(3, 1))
        """per channel, unconstrained: exponents of toe, shoulder and gamma, and where toe and shoulder meet"""
        self.register_buffer("color_scale", _COLOR_SCALE.clone(), persistent=False)

    def _curve(self) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Toe, shoulder, gamma, meeting point and its value before gamma; identity at the start."""
        toe, shoulder, gamma = (F.softplus(self.response[:, :3]) + self.response.new_tensor([0.3, 0.3, 0.1])).unbind(-1)
        center = torch.sigmoid(self.response[:, 3])
        return toe, shoulder, gamma, center, shoulder * center / torch.lerp(toe, shoulder, center)

    def apply_response(self, x: Tensor) -> Tensor:
        """Scene light to photo values, (..., 3)."""
        toe, shoulder, gamma, center, middle = self._curve()
        x = x.clamp(0.0, 1.0)
        low = middle * _power(x / center, toe)
        high = 1.0 - (1.0 - middle) * _power((1.0 - x) / (1.0 - center), shoulder)
        return _power(torch.where(x <= center, low, high), gamma)

    def invert_response(self, y: Tensor) -> Tensor:
        """Photo values to scene light. Values above 1 are kept: a darker photo may show what the average one clips."""
        toe, shoulder, gamma, center, middle = self._curve()
        x = _power(y.clamp(0.0, 1.0), 1.0 / gamma)
        low = center * _power(x / middle, 1.0 / toe)
        high = 1.0 - (1.0 - center) * _power((1.0 - x) / (1.0 - middle), 1.0 / shoulder)
        return torch.where(y > 1.0, y, torch.where(x <= middle, low, high))

    def _homographies(self) -> Tensor:
        """(num_images, 3, 3), per photo, of (red, green, red + green + blue): takes the four control chromaticities
        to their corrected places."""
        points = _CONTROL_POINTS.to(self.color) + (self.color @ self.color_scale).view(-1, 4, 2)
        target = F.pad(points, (0, 1), value=1.0)
        corners, grey = target[:, :3].mT, target[:, 3]
        weights = torch.linalg.solve(corners, grey)  # times the grey point's own weights, which are all 1/3
        homographies = corners @ torch.diag_embed(weights) @ _CONTROL_INVERSE.to(self.color)
        return homographies / homographies[:, 2:, 2:]

    def forward(self, rgb: Tensor, image_indices: Tensor) -> Tensor:
        """The rendered colours RGB (..., 3) as the training photos IMAGE_INDICES (...) show them."""
        with torch.autocast(rgb.device.type, enabled=False):  # no linalg.solve in half precision
            x = self.invert_response(rgb.float()) * 2.0 ** self.exposure[image_indices][..., None]
            total = x.sum(-1, keepdim=True)
            features = torch.cat([x[..., :2], total], dim=-1)
            mapped = torch.einsum("...ij,...j->...i", self._homographies()[image_indices], features)
            red_green = mapped[..., :2] * (total / (mapped[..., 2:] + 1e-5))
            return self.apply_response(torch.cat([red_green, total - red_green.sum(-1, keepdim=True)], dim=-1))

    def regularization_loss(self) -> Tensor:
        """Keeps the average exposure and white balance at zero, which fixes what the plain renders show, and the
        response curve's channels alike. Weights as in PPISP."""

        def near_zero(x: Tensor, beta: float) -> Tensor:
            return F.smooth_l1_loss(x, torch.zeros_like(x), beta=beta)

        return (
            near_zero(self.exposure.mean(), 0.1)
            + near_zero((self.color @ self.color_scale).mean(0), 0.005)
            + 0.1 * self.response.var(0, unbiased=False).mean()
        )

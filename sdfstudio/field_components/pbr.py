"""Metallic-roughness shading under a learned environment light (split-sum image-based lighting).

Conventions: colours are linear unless named sRGB; directions are unit vectors; roughness is glTF perceptual
roughness in [0, 1] with GGX alpha = roughness^2. Lights return linear radiance.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor as TensorType
from torch import nn

from sdfstudio.field_components.encodings import NeRFEncoding

# vMF concentration of the best single-lobe fit to the clamped cosine (Wang et al. 2009, lambda = 2.133), so the
# prefiltered light at this width is the cosine-weighted mean radiance E / pi that Lambertian shading needs.
IRRADIANCE_KAPPA_INV = 1.0 / 2.133


def linear_to_srgb(linear: TensorType, eps: float | None = None) -> TensorType:
    """sRGB transfer function, adapted from multinerf (internal/image.py)."""
    if eps is None:
        eps = torch.finfo(linear.dtype).eps
    srgb0 = (323 / 25) * linear
    srgb1 = (211 * torch.clamp_min(linear, eps).pow(5 / 12) - 11) / 200
    return torch.where(linear <= 0.0031308, srgb0, srgb1)


def srgb_to_linear(srgb: TensorType, eps: float | None = None) -> TensorType:
    """Inverse of `linear_to_srgb`."""
    if eps is None:
        eps = torch.finfo(srgb.dtype).eps
    linear0 = (25 / 323) * srgb
    linear1 = ((200 * torch.clamp_min(srgb, eps) + 11) / 211).pow(12 / 5)
    return torch.where(srgb <= 0.04045, linear0, linear1)


def ggx_kappa_inv(roughness: TensorType) -> TensorType:
    """Inverse vMF concentration of the GGX lobe around the reflection direction.

    The half-vector NDF is close to a spherical Gaussian with sharpness 2 / alpha^2; warping it to the reflected
    direction quarters the sharpness at normal incidence, so 1 / kappa = 2 alpha^2 = 2 roughness^4.
    """
    return 2.0 * roughness.pow(4)


def _sph_harm_coeff(degree: int, m: int, k: int) -> float:
    """Coefficient of z^k in the normalised associated Legendre part of Y_degree^m (multinerf ref_utils)."""
    a = 0.5 * (degree + k + m - 1.0)
    binomial = np.prod(a - np.arange(degree)) / math.factorial(degree)
    legendre = (
        (-1) ** m * 2**degree * math.factorial(degree) / math.factorial(k) / math.factorial(degree - k - m) * binomial
    )
    norm = (2.0 * degree + 1.0) * math.factorial(degree - m) / (4.0 * math.pi * math.factorial(degree + m))
    return math.sqrt(norm) * legendre


class IntegratedDirEncoding(nn.Module):
    """Ref-NeRF integrated directional encoding: spherical harmonics of degrees 1, 2, 4, ..., 2^(deg_view - 1),
    each attenuated by exp(-l (l + 1) / 2 * kappa_inv), the expectation of Y_l^m under a vMF lobe of width kappa_inv.
    """

    def __init__(self, deg_view: int = 4) -> None:
        super().__init__()
        md = [(m, 2**i) for i in range(deg_view) for m in range(2**i + 1)]
        mat = np.zeros((2 ** (deg_view - 1) + 1, len(md)))
        for j, (m, degree) in enumerate(md):
            for k in range(degree - m + 1):
                mat[k, j] = _sph_harm_coeff(degree, m, k)
        self.register_buffer("mat", torch.tensor(mat, dtype=torch.float32), persistent=False)
        self.register_buffer("sigma", torch.tensor([0.5 * d * (d + 1) for _, d in md]), persistent=False)
        self.ms = [m for m, _ in md]

    def get_out_dim(self) -> int:
        return 2 * len(self.ms)

    def forward(self, directions: TensorType, kappa_inv: TensorType) -> TensorType:
        """directions (..., 3) unit, kappa_inv (..., 1) -> (..., out_dim), in float32 even under autocast: the
        Legendre coefficients of degree 16 reach 9e4, past float16's range."""
        with torch.autocast(device_type=directions.device.type, enabled=False):
            directions, kappa_inv = directions.float(), kappa_inv.float()
            x, y, z = directions[..., 0:1], directions[..., 1:2], directions[..., 2:3]
            z_powers = [torch.ones_like(z)]
            for _ in range(self.mat.shape[0] - 1):
                z_powers.append(z_powers[-1] * z)
            legendre = torch.cat(z_powers, dim=-1) @ self.mat
            # (x + iy)^m by repeated complex multiplication, kept in real arithmetic.
            real, imag = [torch.ones_like(x)], [torch.zeros_like(x)]
            for _ in range(max(self.ms)):
                real, imag = real + [real[-1] * x - imag[-1] * y], imag + [real[-1] * y + imag[-1] * x]
            attenuation = torch.exp(-self.sigma * kappa_inv)
            scale = legendre * attenuation
            real_part = torch.cat([real[m] for m in self.ms], dim=-1) * scale
            imag_part = torch.cat([imag[m] for m in self.ms], dim=-1) * scale
            return torch.cat([real_part, imag_part], dim=-1)


def _radiance_mlp(in_dim: int, hidden_dim: int, num_layers: int, init_radiance: float) -> nn.Sequential:
    """ReLU MLP ending in softplus, initialised to output roughly `init_radiance` everywhere."""
    layers: list[nn.Module] = []
    for _ in range(num_layers):
        layers += [nn.Linear(in_dim, hidden_dim), nn.ReLU()]
        in_dim = hidden_dim
    last = nn.Linear(in_dim, 3)
    nn.init.zeros_(last.weight)
    nn.init.constant_(last.bias, math.log(math.expm1(init_radiance)))
    return nn.Sequential(*layers, last, nn.Softplus())


class EnvironmentLight(nn.Module):
    """Distant light shared by all surface points: an MLP over the integrated directional encoding, so a wider
    lobe (larger kappa_inv) returns the light prefiltered over that lobe. Optionally conditioned on a per-image code.
    """

    def __init__(self, deg_view: int = 4, hidden_dim: int = 64, num_layers: int = 2, condition_dim: int = 0) -> None:
        super().__init__()
        self.ide = IntegratedDirEncoding(deg_view)
        self.mlp = _radiance_mlp(self.ide.get_out_dim() + condition_dim, hidden_dim, num_layers, init_radiance=1.0)

    def forward(self, directions: TensorType, kappa_inv: TensorType, condition: TensorType | None = None) -> TensorType:
        features = self.ide(directions, kappa_inv)
        if condition is not None:
            features = torch.cat([features, condition], dim=-1)
        return self.mlp(features)


class IndirectLight(nn.Module):
    """Light arriving at a surface point from other parts of the object (NeRO's indirect light):
    an MLP over a positional encoding of the point and the integrated directional encoding of the direction."""

    def __init__(self, deg_view: int = 4, num_frequencies: int = 6, hidden_dim: int = 64, num_layers: int = 2) -> None:
        super().__init__()
        self.ide = IntegratedDirEncoding(deg_view)
        self.position_encoding = NeRFEncoding(
            in_dim=3,
            num_frequencies=num_frequencies,
            min_freq_exp=0.0,
            max_freq_exp=num_frequencies - 1.0,
            include_input=True,
        )
        in_dim = self.position_encoding.get_out_dim() + self.ide.get_out_dim()
        # Interreflections start dimmer than the environment.
        self.mlp = _radiance_mlp(in_dim, hidden_dim, num_layers, init_radiance=0.25)

    def forward(self, positions: TensorType, directions: TensorType, kappa_inv: TensorType) -> TensorType:
        features = torch.cat([self.position_encoding(positions), self.ide(directions, kappa_inv)], dim=-1)
        return self.mlp(features)


def env_brdf_approx(roughness: TensorType, n_dot_v: TensorType) -> tuple[TensorType, TensorType]:
    """Karis' analytic fit ("Physically Based Shading on Mobile", 2014) of the split-sum GGX environment BRDF:
    directional albedo = F0 * A + B. Clamped to 0 <= A, 0 <= B and A + B <= 1; the raw fit leaves that range
    slightly near grazing angles on smooth surfaces."""
    rx = 1.0 - roughness
    ry = 0.0425 - 0.0275 * roughness
    rz = 1.04 - 0.572 * roughness
    rw = 0.022 * roughness - 0.04
    a004 = torch.minimum(rx * rx, torch.exp2(-9.28 * n_dot_v)) * rx + ry
    b = (1.04 * a004 + rw).clamp(0.0, 1.0)
    a = torch.minimum((rz - 1.04 * a004).clamp_min(0.0), 1.0 - b)
    return a, b


def split_sum_shading(
    base: TensorType,
    metallic: TensorType,
    roughness: TensorType,
    n_dot_v: TensorType,
    specular_light: TensorType,
    diffuse_light: TensorType,
) -> tuple[TensorType, TensorType]:
    """Energy-conserving split-sum image-based lighting (Fdez-Aguera 2019 multiple-scattering compensation).

    Args:
        base: linear base colour in [0, 1], (..., 3).
        metallic, roughness: in [0, 1], (..., 1).
        n_dot_v: cosine between normal and the direction to the viewer, in [0, 1], (..., 1).
        specular_light: light prefiltered by the GGX lobe around the reflection direction, (..., 3).
        diffuse_light: cosine-weighted mean incident radiance E / pi around the normal, (..., 3).

    Returns:
        Linear (diffuse, specular) radiance. With both lights 1 their sum is 1 - Edss (1 - base (1 - metallic))
        with Edss >= 0, so it never exceeds 1 and equals 1 for a white metal.
    """
    a, b = env_brdf_approx(roughness, n_dot_v)
    f0 = 0.04 * (1.0 - metallic) + base * metallic
    single_scatter = f0 * a + b
    multi_scatter_energy = 1.0 - (a + b)
    f_avg = f0 + (1.0 - f0) / 21.0
    multi_scatter = single_scatter * f_avg * multi_scatter_energy / (1.0 - multi_scatter_energy * f_avg)
    diffuse_energy = 1.0 - (single_scatter + multi_scatter)
    specular = single_scatter * specular_light + multi_scatter * diffuse_light
    diffuse = base * (1.0 - metallic) * diffuse_energy * diffuse_light
    return diffuse, specular


def reflect(view: TensorType, normals: TensorType) -> TensorType:
    """Mirror `view` (surface -> viewer) about `normals`."""
    return 2.0 * (normals * view).sum(-1, keepdim=True) * normals - view


def cosine_hemisphere_directions(
    normals: TensorType, num_directions: int, rotation: TensorType | None = None
) -> TensorType:
    """Fixed cosine-weighted spiral of directions around each normal, optionally spun by `rotation` radians.

    normals (N, 3), rotation (N, 1) -> (N, num_directions, 3).
    """
    u = (torch.arange(num_directions, device=normals.device, dtype=normals.dtype) + 0.5) / num_directions
    phi = torch.arange(num_directions, device=normals.device, dtype=normals.dtype) * (math.pi * (3.0 - math.sqrt(5.0)))
    if rotation is not None:
        phi = phi + rotation
    radius = u.sqrt()
    local_x, local_y, local_z = radius * torch.cos(phi), radius * torch.sin(phi), (1.0 - u).sqrt()
    helper = torch.zeros_like(normals)
    use_x = normals[:, 2].abs() > 0.9
    helper[use_x, 0] = 1.0
    helper[~use_x, 2] = 1.0
    tangent = torch.nn.functional.normalize(torch.cross(helper, normals, dim=-1), dim=-1)
    bitangent = torch.cross(normals, tangent, dim=-1)
    return (
        local_x.unsqueeze(-1) * tangent.unsqueeze(1)
        + local_y.unsqueeze(-1) * bitangent.unsqueeze(1)
        + local_z.unsqueeze(-1) * normals.unsqueeze(1)
    )


def sphere_trace_occlusion(
    sdf_fn: Callable[[TensorType], TensorType],
    origins: TensorType,
    directions: TensorType,
    num_steps: int,
    hit_eps: float,
    min_step: float,
    inside: Callable[[TensorType], TensorType],
) -> TensorType:
    """March rays through an SDF and report which hit a surface before leaving the region where `inside` holds.

    sdf_fn maps (N, 3) points to (N,) signed distances, positive outside; inside maps (N, 3) points to (N,) bool.
    origins, directions (N, 3) -> (N,) bool. Rays still inside after `num_steps` count as unoccluded.
    """
    t = torch.zeros_like(origins[:, 0])
    hit = torch.zeros_like(t, dtype=torch.bool)
    active = torch.ones_like(hit)
    for _ in range(num_steps):
        points = origins + t.unsqueeze(-1) * directions
        sdf = sdf_fn(points)
        # a step that left the region ends the ray before its SDF there can count as a hit
        active = active & inside(points)
        hit = hit | (active & (sdf < hit_eps))
        active = active & ~hit
        t = t + torch.where(active, sdf.clamp_min(min_step), torch.zeros_like(t))
    return hit

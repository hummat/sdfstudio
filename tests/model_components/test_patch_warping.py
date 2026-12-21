"""Plane homographies of the Geo-NeuS patch warping, and the NCC it scores patches with."""

import torch

from sdfstudio.model_components.losses import NCC
from sdfstudio.model_components.patch_warping import opencv_world_to_camera, plane_homographies


def look_at(centre: list[float], target: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> torch.Tensor:
    """Nerfstudio (OpenGL) camera-to-world [3, 4] at CENTRE looking at TARGET, z up."""
    c = torch.tensor(centre, dtype=torch.float64)
    back = torch.nn.functional.normalize(c - torch.tensor(target, dtype=torch.float64), dim=0)
    right = torch.nn.functional.normalize(
        torch.linalg.cross(torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64), back), dim=0
    )
    up = torch.linalg.cross(back, right)
    return torch.stack([right, up, back, c], dim=1)


def intrinsics(f: float, cx: float, cy: float) -> torch.Tensor:
    return torch.tensor([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=torch.float64)


# two cameras over the plane z = 0 with different focal lengths and principal points (as per-frame crops have)
C2W = torch.stack([look_at([0.3, -2.0, 2.0]), look_at([-1.0, -1.5, 2.2])])
K = torch.stack([intrinsics(300.0, 70.0, 45.0), intrinsics(320.0, 40.0, 62.0)])


def plane_hit(c2w: torch.Tensor, k: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """World points on z = 0 seen at image positions (U, V) (K's frame) of the camera C2W."""
    rotation, _ = opencv_world_to_camera(c2w)
    rays = torch.linalg.inv(k) @ torch.stack([u, v, torch.ones_like(u)], dim=0)
    directions = (rotation.T @ rays).T
    centre = c2w[:, 3]
    return centre - directions * (centre[2] / directions[:, 2:3])


def project(c2w: torch.Tensor, k: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    rotation, translation = opencv_world_to_camera(c2w)
    pixels = (k @ (points @ rotation.T + translation).T).T
    return pixels[:, :2] / pixels[:, 2:]


def test_plane_homography_maps_reference_pixels_onto_their_surface_points_in_the_source():
    rotation, translation = opencv_world_to_camera(C2W)
    u = torch.tensor([10.0, 70.5, 115.25], dtype=torch.float64)
    v = torch.tensor([5.0, 45.0, 90.75], dtype=torch.float64)
    point = plane_hit(C2W[0], K[0], u[1:2], v[1:2])
    normal = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)

    H = plane_homographies(
        point, normal, rotation[:1], translation[:1], K[:1], rotation[None, 1:], translation[None, 1:], K[None, 1:]
    )[0, 0]
    warped = H @ torch.stack([u, v, torch.ones_like(u)], dim=0)

    expected = project(C2W[1], K[1], plane_hit(C2W[0], K[0], u, v))
    assert torch.allclose((warped[:2] / warped[2]).T, expected, atol=1e-6)


def test_ncc_is_one_for_identical_patches_and_ignores_affine_brightness_changes():
    ncc = NCC(patch_size=5)
    patches = torch.rand(8, 1, 5, 5, generator=torch.Generator().manual_seed(0))

    assert torch.allclose(ncc(patches, patches), torch.zeros(8, 1, 1, 1), atol=1e-5)
    assert torch.allclose(ncc(patches, 0.4 * patches + 0.3), torch.zeros(8, 1, 1, 1), atol=1e-5)
    assert torch.allclose(ncc(patches, 1.0 - patches), torch.full((8, 1, 1, 1), 2.0), atol=1e-5)

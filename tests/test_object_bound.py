from __future__ import annotations

import json
import math

import pytest
import torch
from PIL import Image

from sdfstudio.cameras.rays import RayBundle
from sdfstudio.data.dataparsers.nerfstudio_dataparser import OBJECT_BOX_PADDING, NerfstudioDataParserConfig
from sdfstudio.data.datasets.base_dataset import InputDataset
from sdfstudio.data.scene_box import SceneBox
from sdfstudio.model_components.scene_colliders import ObjectCollider
from sdfstudio.models.neus import NeuSModel, NeuSModelConfig

CENTER = torch.tensor([0.4, -0.3, 0.2])
HALF_EXTENTS = [0.1, 0.2, 0.3]
RADIUS = 0.5


def _look_at(position: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Camera-to-world matrix of a camera at POSITION looking at TARGET (OpenGL: the camera looks down -z)."""
    back = position - target
    back = back / back.norm()
    right = torch.linalg.cross(torch.tensor([0.0, 0.0, 1.0]), back)
    right = right / right.norm()
    up = torch.linalg.cross(back, right)
    c2w = torch.eye(4)
    c2w[:3, :3] = torch.stack([right, up, back], dim=1)
    c2w[:3, 3] = position
    return c2w


def _write_orbit(data_dir, object_bound: dict) -> torch.Tensor:
    positions = []
    frames = []
    for index in range(8):
        angle = 2 * math.pi * index / 8
        position = CENTER + torch.tensor([3 * math.cos(angle), 3 * math.sin(angle), 1.0 + 0.2 * (index % 2)])
        positions.append(position)
        image_path = data_dir / f"{index:04d}.png"
        Image.new("RGB", (2, 2)).save(image_path)
        frames.append({"file_path": image_path.name, "transform_matrix": _look_at(position, CENTER).tolist()})
    meta = {"fl_x": 1.0, "fl_y": 1.0, "cx": 1.0, "cy": 1.0, "h": 2, "w": 2, "frames": frames}
    meta["object_bound"] = object_bound
    (data_dir / "transforms.json").write_text(json.dumps(meta), encoding="utf-8")
    return torch.stack(positions)


def test_object_bound_centres_and_scales_the_object(tmp_path):
    positions = _write_orbit(tmp_path, {"center": CENTER.tolist(), "half_extents": HALF_EXTENTS, "radius": RADIUS})
    # mini-mesh's data defaults; the object bound replaces the camera-based scale
    config = NerfstudioDataParserConfig(
        data=tmp_path, center_method="focus", auto_scale_poses="median", scale_factor=2.5, train_split_fraction=1.0
    )

    outputs = config.setup().get_dataparser_outputs(split="train")

    transform, scale = outputs.metadata["transform"], outputs.metadata["scale_factor"]
    assert scale * (transform[:, :3] @ CENTER + transform[:, 3]) == pytest.approx([0, 0, 0], abs=1e-5), (
        "the export transform must map the object's centre to the field origin"
    )
    assert scale * RADIUS == pytest.approx(0.8)
    assert outputs.cameras.camera_to_worlds[:, :3, 3].norm(dim=1) == pytest.approx(
        scale * (positions - CENTER).norm(dim=1), rel=1e-5
    ), "the cameras keep their distances to the object, scaled"
    box = outputs.scene_box
    assert box.collider_type == "object"
    assert torch.allclose(box.object_rotation, transform[:, :3])
    assert box.object_half_extents == pytest.approx([scale * h + OBJECT_BOX_PADDING for h in HALF_EXTENTS])

    ignored = NerfstudioDataParserConfig(data=tmp_path, object_radius=0, train_split_fraction=1.0)
    assert ignored.setup().get_dataparser_outputs(split="train").scene_box.collider_type == "box"


def test_sparse_points_follow_the_cameras_into_the_field_frame(tmp_path):
    _write_orbit(tmp_path, {"center": CENTER.tolist(), "half_extents": HALF_EXTENTS, "radius": RADIUS})
    transforms = json.loads((tmp_path / "transforms.json").read_text())
    for index, frame in enumerate(transforms["frames"]):  # one point per frame, RADIUS / 8 further out each time
        frame["sfm_sparse_points_view"] = f"{index}.txt"
        x, y, z = (CENTER + torch.tensor([RADIUS * (index + 1) / 8, 0.0, 0.0])).tolist()
        (tmp_path / f"{index}.txt").write_text(f"{x} {y} {z}\n")
    (tmp_path / "transforms.json").write_text(json.dumps(transforms), encoding="utf-8")
    config = NerfstudioDataParserConfig(data=tmp_path, train_split_fraction=0.75)

    outputs = config.setup().get_dataparser_outputs(split="train")
    dataset = InputDataset(outputs)

    for index, path in enumerate(outputs.image_filenames):
        points = dataset[index]["sparse_sfm_points"].images[0]
        assert points.shape == (1, 3)
        # the bound maps CENTER to the origin and RADIUS to 0.8 field units
        assert points.norm().item() == pytest.approx(0.8 * (int(path.stem) + 1) / 8, rel=1e-4)
        axis = outputs.metadata["transform"][:, 0]
        assert torch.allclose(points[0] / points.norm(), axis, atol=1e-4)


@pytest.mark.parametrize(
    ("rotation", "origin", "direction", "interval"),
    [
        pytest.param(torch.eye(3), (-3.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.5, 3.5), id="through-box"),
        pytest.param(torch.eye(3), (0.0, 0.0, -3.0), (0.0, 0.0, 1.0), (2.7, 3.3), id="through-box-z"),
        pytest.param(torch.eye(3), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.01, 0.5), id="origin-inside"),
        # the box's x axis along world y: the ray crosses its 0.2-wide side
        pytest.param(
            torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            (-3.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (2.8, 3.2),
            id="rotated-box",
        ),
        pytest.param(torch.eye(3), (-3.0, 0.5, 0.0), (1.0, 0.0, 0.0), None, id="misses-box-in-sphere"),
        pytest.param(torch.eye(3), (-3.0, 2.0, 0.0), (1.0, 0.0, 0.0), None, id="misses-sphere"),
        pytest.param(torch.eye(3), (3.0, 0.0, 0.0), (1.0, 0.0, 0.0), None, id="points-away"),
    ],
)
def test_object_collider_bounds_rays_by_box_and_sphere(rotation, origin, direction, interval):
    collider = ObjectCollider(rotation, torch.tensor([0.5, 0.2, 0.3]))
    origins, directions = torch.tensor([origin]), torch.tensor([direction])

    rays = collider(RayBundle(origins=origins, directions=directions, pixel_area=torch.ones(1, 1)))

    near, far = float(rays.nears), float(rays.fars)
    if interval is not None:
        assert (near, far) == pytest.approx(interval)
    else:
        assert near == far, "a ray that misses the object renders nothing"
        assert (origins + near * directions).norm() > 1.0, (
            "the empty interval must sit outside the foreground sphere, where its alpha is 0"
        )


def test_object_bound_distance_is_negative_exactly_where_rays_sample():
    """The mesh export clips the field to signed_distance < 0; that must be the region the rays train."""
    torch.manual_seed(0)
    rotation = torch.linalg.qr(torch.randn(3, 3))[0]
    collider = ObjectCollider(rotation, torch.tensor([0.5, 0.2, 0.9]))  # the sphere cuts the box's long ends
    origins = torch.nn.functional.normalize(torch.randn(256, 3), dim=-1) * 3.0
    directions = torch.nn.functional.normalize(-origins + 0.8 * torch.randn(256, 3), dim=-1)

    rays = collider(RayBundle(origins=origins, directions=directions, pixel_area=torch.ones(256, 1)))

    t = torch.linspace(0.0, 6.0, 1201)
    distance = collider.signed_distance(origins[:, None] + t[None, :, None] * directions[:, None])
    sampled = (t >= rays.nears) & (t <= rays.fars) & (rays.fars > rays.nears)
    clear = distance.abs() > 1e-4  # off the boundary, where rounding decides either way
    assert sampled.any() and (~sampled).any()
    assert torch.equal(distance[clear] < 0, sampled[clear])


def test_object_collider_is_not_replaced_by_camera_distance_planes():
    scene_box = SceneBox(
        aabb=torch.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]),
        collider_type="object",
        object_rotation=torch.eye(3),
        object_half_extents=torch.tensor([0.5, 0.5, 0.5]),
    )

    model = NeuSModel(
        config=NeuSModelConfig(auto_near_far_plane=True),
        scene_box=scene_box,
        num_train_data=1,
        metadata={"camera_distance_bounds": {"near_plane": 0.2, "far_plane": 2.0}},
        device="cpu",
    )

    assert isinstance(model.collider, ObjectCollider)

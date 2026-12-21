# Copyright 2022 The Nerfstudio Team. All rights reserved.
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
"""Data parser for sdfstudio datasets."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path, PurePath
from typing import Optional

import numpy as np
import torch
from PIL import Image
from rich.console import Console
from typing_extensions import Literal

from sdfstudio.cameras import camera_utils
from sdfstudio.cameras.cameras import CAMERA_MODEL_TO_TYPE, Cameras, CameraType
from sdfstudio.data.dataparsers.base_dataparser import (
    DataParser,
    DataParserConfig,
    DataparserOutputs,
)
from sdfstudio.data.dataparsers.sdfstudio_dataparser import get_sparse_sfm_points
from sdfstudio.data.scene_box import SceneBox
from sdfstudio.utils.io import load_from_json

CONSOLE = Console(width=120)
MAX_AUTO_RESOLUTION = 1600
OBJECT_BOX_PADDING = 0.05
"""Field units added to each side of the object's box: room for a mask-hull bound that runs slightly short."""


def load_normals(image_idx: int, filenames: list[Path], rotations: torch.Tensor) -> dict:
    """Monocular normals of one image, rotated into the world frame. Each .npz holds `normal` (H, W, 3) in
    the camera frame (x right, y up, z towards the camera) and `confidence` (H, W), 0 off the object."""
    data = np.load(filenames[image_idx])
    normal = torch.from_numpy(data["normal"]).float() @ rotations[image_idx].T
    return {"normal": normal.half(), "normal_confidence": torch.from_numpy(data["confidence"]).half()[..., None]}


def load_iid(image_idx: int, filenames: list[Path]) -> dict:
    """Intrinsic-image prediction of one image. Each .npz holds `albedo` (H, W, 3; sRGB in [0, 1]) and
    `roughness`, `metallic`, `valid` (H, W each); valid is 0 off the object and outside the prediction's crop."""
    data = np.load(filenames[image_idx])
    iid = {"iid_albedo": torch.from_numpy(data["albedo"]).half()}
    for key in ("roughness", "metallic", "valid"):
        iid[f"iid_{key}"] = torch.from_numpy(data[key]).half()[..., None]
    return iid


def load_alpha_mask(image_idx: int, filenames: list[Path]) -> dict:
    """Foreground mask of one RGBA image from its alpha channel, (H, W, 1) in [0, 1], the label of the
    model's fg_mask loss."""
    alpha = np.asarray(Image.open(filenames[image_idx]).getchannel("A"), dtype=np.float32) / 255.0
    return {"fg_mask": torch.from_numpy(alpha).half()[..., None]}


@dataclass
class NerfstudioDataParserConfig(DataParserConfig):
    """Nerfstudio dataset config"""

    _target: type = field(default_factory=lambda: Nerfstudio)
    """target class to instantiate"""
    data: Path = Path("data/sdfstudio/poster")
    """Directory specifying location of data."""
    scale_factor: float = 1.0
    """How much to scale the camera origins by."""
    downscale_factor: Optional[int] = None
    """How much to downscale images. If not set, images are chosen such that the max dimension is <1600px."""
    scene_scale: float = 1.0
    """How much to scale the region of interest by."""
    orientation_method: Literal["pca", "up", "vertical", "none"] = "vertical"
    """The method to use for orientation."""
    center_method: Literal["poses", "focus", "none"] = "poses"
    """The method to use to center the poses."""
    auto_scale_poses: str = "median"
    """Whether to automatically scale the poses to fit in +/- 1 bounding box (max), or to have a mean/median norm of 1 (mean/median)."""
    use_all_train_images: bool = False
    """Whether to use all images for training. If True, all images are used for training."""
    train_split_fraction: float = 0.9
    """The fraction of images to use for training. The remaining images are for eval."""
    object_radius: float = 0.8
    """When transforms.json carries an `object_bound` ({center, half_extents, radius} in the frames' world
    coordinates, e.g. a mask hull), centre the object at the origin and scale its radius to this, which
    replaces scale_factor and auto_scale_poses, and bound every ray by the object's box and the unit sphere.
    0 ignores the bound."""


@dataclass
class Nerfstudio(DataParser):
    """Nerfstudio DatasetParser"""

    config: NerfstudioDataParserConfig
    downscale_factor: Optional[int] = None

    def _generate_dataparser_outputs(self, split="train"):
        # pylint: disable=too-many-statements

        meta = load_from_json(self.config.data / "transforms.json")
        image_filenames = []
        mask_filenames = []
        normal_filenames = []
        iid_filenames = []
        sfm_points = []
        poses = []
        num_skipped_image_filenames = 0

        fx_fixed = "fl_x" in meta
        fy_fixed = "fl_y" in meta
        cx_fixed = "cx" in meta
        cy_fixed = "cy" in meta
        height_fixed = "h" in meta
        width_fixed = "w" in meta
        distort_fixed = False
        for distort_key in ["k1", "k2", "k3", "p1", "p2"]:
            if distort_key in meta:
                distort_fixed = True
                break
        fx = []
        fy = []
        cx = []
        cy = []
        height = []
        width = []
        distort = []

        # The train/eval split below goes by index, and transforms.json lists frames in the order the pose
        # solver registered them, which changes from run to run; sorted, every run of a scene trains on the
        # same frames.
        for frame in sorted(meta["frames"], key=lambda frame: frame["file_path"]):
            filepath = PurePath(frame["file_path"])
            fname = self._get_fname(filepath)
            if not fname.exists():
                num_skipped_image_filenames += 1
                continue

            if not fx_fixed:
                assert "fl_x" in frame, "fx not specified in frame"
                fx.append(float(frame["fl_x"]))
            if not fy_fixed:
                assert "fl_y" in frame, "fy not specified in frame"
                fy.append(float(frame["fl_y"]))
            if not cx_fixed:
                assert "cx" in frame, "cx not specified in frame"
                cx.append(float(frame["cx"]))
            if not cy_fixed:
                assert "cy" in frame, "cy not specified in frame"
                cy.append(float(frame["cy"]))
            if not height_fixed:
                assert "h" in frame, "height not specified in frame"
                height.append(int(frame["h"]))
            if not width_fixed:
                assert "w" in frame, "width not specified in frame"
                width.append(int(frame["w"]))
            if not distort_fixed:  # each frame's own distortion (one camera per frame, e.g. per-frame crops)
                distort.append(
                    camera_utils.get_distortion_params(
                        **{
                            key: float(frame.get(key, meta.get(key, 0.0)))
                            for key in ("k1", "k2", "k3", "k4", "p1", "p2")
                        }
                    )
                )

            image_filenames.append(fname)
            poses.append(np.array(frame["transform_matrix"]))
            if "mask_path" in frame:
                mask_filepath = PurePath(frame["mask_path"])
                mask_fname = self._get_fname(mask_filepath, downsample_folder_prefix="masks_")
                mask_filenames.append(mask_fname)
            if "normal_path" in frame:
                normal_filenames.append(self.config.data / frame["normal_path"])
            if "iid_path" in frame:
                iid_filenames.append(self.config.data / frame["iid_path"])
            if "sfm_sparse_points_view" in frame:
                points = np.loadtxt(self.config.data / frame["sfm_sparse_points_view"], dtype=np.float32, ndmin=2)
                sfm_points.append(torch.from_numpy(points))
        if num_skipped_image_filenames >= 0:
            CONSOLE.log(f"Skipping {num_skipped_image_filenames} files in dataset split {split}.")
        assert len(image_filenames) != 0, """
        No image files found.
        You should check the file_paths in the transforms.json file to make sure they are correct.
        """
        assert len(mask_filenames) == 0 or (len(mask_filenames) == len(image_filenames)), """
        Different number of image and mask filenames.
        You should check that mask_path is specified for every frame (or zero frames) in transforms.json.
        """
        assert len(normal_filenames) in (0, len(image_filenames)), "normal_path must be set for every frame or none"
        assert len(iid_filenames) in (0, len(image_filenames)), "iid_path must be set for every frame or none"
        assert len(sfm_points) in (0, len(image_filenames)), "sfm_sparse_points_view must be set for all frames or none"

        # filter image_filenames and poses based on train/eval split percentage
        num_images = len(image_filenames)
        num_train_images = math.ceil(num_images * self.config.train_split_fraction)
        num_eval_images = num_images - num_train_images
        i_all = np.arange(num_images)
        i_train = np.linspace(
            0, num_images - 1, num_train_images, dtype=int
        )  # equally spaced training images starting and ending at 0 and num_images-1
        i_eval = np.setdiff1d(i_all, i_train)  # eval images are the remaining images
        assert len(i_eval) == num_eval_images
        if split == "train":
            indices = i_train
            if self.config.use_all_train_images:
                indices = i_all
                num_train_images = num_images
        elif split in ["val", "test"]:
            indices = i_eval
        else:
            raise ValueError(f"Unknown dataparser split {split}")

        if "orientation_override" in meta:
            orientation_method = meta["orientation_override"]
            CONSOLE.log(f"[yellow] Dataset is overriding orientation method to {orientation_method}")
        else:
            orientation_method = self.config.orientation_method

        poses = torch.from_numpy(np.array(poses).astype(np.float32))
        poses, transform_matrix = camera_utils.auto_orient_and_center_poses(
            poses,
            method=orientation_method,
            center_method=self.config.center_method,
        )

        # Scale poses
        object_bound = meta.get("object_bound") if self.config.object_radius > 0 else None
        if object_bound is not None:
            # The orientation is a rotation, so the bound's radius holds in the oriented frame and its box
            # turns with the frame's rotation.
            rotation = transform_matrix[:3, :3]
            center = rotation @ torch.tensor(object_bound["center"], dtype=poses.dtype) + transform_matrix[:3, 3]
            poses[:, :3, 3] -= center
            transform_matrix[:3, 3] -= center
            scale_factor = self.config.object_radius / float(object_bound["radius"])
            CONSOLE.log(
                f"Object bound: radius {object_bound['radius']:.4g} scaled to {self.config.object_radius} "
                f"(scale factor {scale_factor:.4g}); scale_factor and auto_scale_poses don't apply"
            )
        else:
            scale_factor = 1.0
            if self.config.auto_scale_poses:
                if self.config.auto_scale_poses == "max":
                    scale_factor /= float(torch.max(torch.abs(poses[:, :3, 3])))
                elif self.config.auto_scale_poses == "mean":
                    scale_factor /= float(torch.mean(torch.norm(poses[:, :3, 3], dim=1)))
                elif self.config.auto_scale_poses == "median":
                    scale_factor /= float(torch.median(torch.norm(poses[:, :3, 3], dim=1)))
                CONSOLE.log(f"Estimated object scale: {scale_factor}")

            scale_factor *= self.config.scale_factor
        poses[:, :3, 3] *= scale_factor
        # The points are in the frame of the poses above, so they take the same rotation, shift and scale.
        sfm_points = [(p @ transform_matrix[:3, :3].T + transform_matrix[:3, 3]) * scale_factor for p in sfm_points]

        camera_distances = torch.norm(poses[:, :3, 3], dim=1)
        near_plane = float(camera_distances.min())
        far_plane = float(camera_distances.max())
        CONSOLE.log(f"Near plane: {near_plane}, Far plane: {far_plane}")

        # Choose image_filenames and poses based on split, but after auto orient and scaling the poses.
        image_filenames = [image_filenames[i] for i in indices]
        mask_filenames = [mask_filenames[i] for i in indices] if len(mask_filenames) > 0 else []
        poses = poses[indices]
        normal_filenames = [normal_filenames[i] for i in indices] if normal_filenames else []
        iid_filenames = [iid_filenames[i] for i in indices] if iid_filenames else []
        sfm_points = [sfm_points[i] for i in indices] if sfm_points else []

        # in x,y,z order
        # assumes that the scene is centered at the origin
        aabb_scale = self.config.scene_scale
        scene_box = SceneBox(
            aabb=torch.tensor(
                [
                    [-aabb_scale, -aabb_scale, -aabb_scale],
                    [aabb_scale, aabb_scale, aabb_scale],
                ],
                dtype=torch.float32,
            )
        )
        if object_bound is not None:
            scene_box.collider_type = "object"
            scene_box.object_rotation = rotation.float()
            half_extents = torch.tensor(object_bound["half_extents"], dtype=torch.float32)
            scene_box.object_half_extents = half_extents * scale_factor + OBJECT_BOX_PADDING

        if "camera_model" in meta:
            camera_type = CAMERA_MODEL_TO_TYPE[meta["camera_model"]]
        else:
            camera_type = CameraType.PERSPECTIVE

        idx_tensor = torch.tensor(indices, dtype=torch.long)
        fx = float(meta["fl_x"]) if fx_fixed else torch.tensor(fx, dtype=torch.float32)[idx_tensor]
        fy = float(meta["fl_y"]) if fy_fixed else torch.tensor(fy, dtype=torch.float32)[idx_tensor]
        cx = float(meta["cx"]) if cx_fixed else torch.tensor(cx, dtype=torch.float32)[idx_tensor]
        cy = float(meta["cy"]) if cy_fixed else torch.tensor(cy, dtype=torch.float32)[idx_tensor]
        height = int(meta["h"]) if height_fixed else torch.tensor(height, dtype=torch.int32)[idx_tensor]
        width = int(meta["w"]) if width_fixed else torch.tensor(width, dtype=torch.int32)[idx_tensor]
        if distort_fixed:
            distortion_params = camera_utils.get_distortion_params(
                k1=float(meta["k1"]) if "k1" in meta else 0.0,
                k2=float(meta["k2"]) if "k2" in meta else 0.0,
                k3=float(meta["k3"]) if "k3" in meta else 0.0,
                k4=float(meta["k4"]) if "k4" in meta else 0.0,
                p1=float(meta["p1"]) if "p1" in meta else 0.0,
                p2=float(meta["p2"]) if "p2" in meta else 0.0,
            )
        else:
            distortion_params = torch.stack(distort, dim=0)[idx_tensor]

        cameras = Cameras(
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            distortion_params=distortion_params,
            height=height,
            width=width,
            camera_to_worlds=poses[:, :3, :4],
            camera_type=camera_type,
        )

        assert self.downscale_factor is not None
        cameras.rescale_output_resolution(scaling_factor=1.0 / self.downscale_factor)

        if "applied_transform" in meta:
            applied_transform = torch.tensor(meta["applied_transform"], dtype=transform_matrix.dtype)
            transform_matrix = transform_matrix @ torch.cat(
                [
                    applied_transform,
                    torch.tensor([[0, 0, 0, 1]], dtype=transform_matrix.dtype),
                ],
                0,
            )
        if "applied_scale" in meta:
            applied_scale = float(meta["applied_scale"])
            scale_factor *= applied_scale

        additional_inputs = {}
        if normal_filenames:
            additional_inputs["normals"] = {
                "func": load_normals,
                "kwargs": {"filenames": normal_filenames, "rotations": poses[:, :3, :3]},
            }
        if iid_filenames:
            additional_inputs["iid"] = {"func": load_iid, "kwargs": {"filenames": iid_filenames}}
        if sfm_points:
            additional_inputs["sfm_points"] = {"func": get_sparse_sfm_points, "kwargs": {"sfm_points": sfm_points}}
        if meta.get("fg_mask_from_alpha", False):
            # The RGBA images' background is black, so without the mask a dark surface is free to vanish.
            additional_inputs["fg_mask"] = {"func": load_alpha_mask, "kwargs": {"filenames": image_filenames}}
        dataparser_outputs = DataparserOutputs(
            image_filenames=image_filenames,
            cameras=cameras,
            scene_box=scene_box,
            mask_filenames=mask_filenames if len(mask_filenames) > 0 else None,
            additional_inputs=additional_inputs,
            metadata={
                "transform": transform_matrix,
                "scale_factor": scale_factor,
                "camera_distance_bounds": {
                    "near_plane": near_plane,
                    "far_plane": far_plane,
                },
            },
        )
        return dataparser_outputs

    def _get_fname(self, filepath: PurePath, downsample_folder_prefix="images_") -> Path:
        """Get the filename of the image file.
        downsample_folder_prefix can be used to point to auxillary image data, e.g. masks
        """

        if self.downscale_factor is None:
            if self.config.downscale_factor is None:
                test_img = Image.open(self.config.data / filepath)
                h, w = test_img.size
                max_res = max(h, w)
                df = 0
                while True:
                    if (max_res / 2 ** (df)) < MAX_AUTO_RESOLUTION:
                        break
                    if not (self.config.data / f"{downsample_folder_prefix}{2 ** (df + 1)}" / filepath.name).exists():
                        break
                    df += 1

                self.downscale_factor = 2**df
                CONSOLE.log(f"Auto image downscale factor of {self.downscale_factor}")
            else:
                self.downscale_factor = self.config.downscale_factor

        if self.downscale_factor > 1:
            return self.config.data / f"{downsample_folder_prefix}{self.downscale_factor}" / filepath.name
        return self.config.data / filepath

"""
Script to texture an existing mesh file: xatlas UV unwrap and per-texel queries of the model, with the texels
rasterized on the CPU or on the GPU (nvdiffrast).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, Union

import tyro
from rich.console import Console

from sdfstudio.exporter import texture_utils_v2
from sdfstudio.exporter.exporter_utils import get_mesh_from_filename
from sdfstudio.utils.eval_utils import eval_setup

CONSOLE = Console(width=120)


@dataclass
class TextureMesh:
    """
    Export a textured mesh with color computed from the NeRF.
    """

    load_config: Path
    """Path to the config YAML file."""
    output_dir: Path
    """Path to the output directory."""
    input_mesh_filename: Path
    """Mesh filename to texture."""
    num_pixels_per_side: int = 2048
    """Pixels per side of the texture image."""
    target_num_faces: Union[int, float, None] = 50000
    """Target number of faces for the mesh to texture. If < 1, it is a fraction of the original mesh faces."""
    method: Literal["cpu", "gpu"] = "gpu"
    """Where the texels are rasterized: "gpu" (nvdiffrast) or "cpu"."""
    num_cameras: int = 3
    """Training cameras averaged per texel for the RGB bake. Unused for models trained with
    `--pipeline.model.sdf-field.appearance pbr`: their base colour is the field's diffuse output and their
    roughness (G) and metallic (B) go into orm.png and the glb's metallicRoughness texture."""
    pad_px: int = 32
    """Number of pixels to dilate charts outward."""
    eval_num_rays_per_chunk: Optional[int] = None
    """Override `pipeline.model.eval_num_rays_per_chunk` used during texture queries."""
    appearance_idx: Optional[int] = None
    """Camera index the model is queried with for appearance embeddings; 0 if unset."""
    use_average_appearance_embedding: Optional[bool] = None
    """Override how appearance embeddings are handled during export (inference mode).

    When a model was trained with `--pipeline.model.sdf-field.use-appearance-embedding True`, inference can either:
    - use the *mean* appearance embedding (more stable, canonical look), or
    - use a *zero* embedding (may be darker/shifted if training relied on embeddings).

    If unset, uses whatever is stored in the training config.
    """
    normal_map_convention: Literal["opengl", "directx"] = "opengl"
    """Tangent-space normal map convention.

    - "opengl": +Y (glTF default, Blender-friendly)
    - "directx": -Y (flip green channel)
    """
    normal_fd_step: Optional[float] = None
    """Bake the normal map from central differences of the SDF over this fraction of the mesh's bounding-box
    diagonal instead of the analytic gradient, which follows the hash grid's high-frequency bumps.
    The differences blur relief finer than two steps: 0.001 keeps what a miniature's mesh of 10,000 to 200,000
    faces lacks, 0.004 blurs the map more than a mesh of 50,000 faces."""
    data: Optional[Path] = None
    """Override the data path stored in config. Useful for loading configs from Docker or different machines."""

    def main(self) -> None:
        """Export textured mesh"""
        if not self.output_dir.exists():
            self.output_dir.mkdir(parents=True)

        # Load the mesh
        mesh = get_mesh_from_filename(str(self.input_mesh_filename), target_num_faces=self.target_num_faces)

        # Load the pipeline
        _, pipeline, _ = eval_setup(
            self.load_config,
            test_mode="inference",
            eval_num_rays_per_chunk=self.eval_num_rays_per_chunk,
            data_path=self.data,
        )
        if self.use_average_appearance_embedding is not None:
            # `eval_setup(..., test_mode="inference")` puts the pipeline in eval mode, and our fields choose
            # between (zeros vs mean) appearance embeddings based on a boolean captured at field construction.
            #
            # Expose this here so users can pick a stable "canonical" appearance for mesh exports without
            # having to edit the saved training config.
            if hasattr(pipeline.model, "config") and hasattr(pipeline.model.config, "use_average_appearance_embedding"):
                pipeline.model.config.use_average_appearance_embedding = self.use_average_appearance_embedding
            for field_name in ("field", "field_background"):
                field = getattr(pipeline.model, field_name, None)
                if field is not None and hasattr(field, "use_average_appearance_embedding"):
                    field.use_average_appearance_embedding = self.use_average_appearance_embedding

        CONSOLE.print(f"[green]Texturing on the {self.method}")
        texture_utils_v2.export_textured_mesh_v2(
            mesh,
            pipeline,
            output_dir=self.output_dir,
            texture_size=self.num_pixels_per_side,
            num_cameras=self.num_cameras,
            use_gpu_rasterization=(self.method == "gpu"),
            pad_px=self.pad_px,
            camera_index=0 if self.appearance_idx is None else self.appearance_idx,
            normal_map_convention=self.normal_map_convention,
            normal_fd_step=self.normal_fd_step,
        )


def entrypoint():
    """Entrypoint for use with pyproject scripts."""
    tyro.extras.set_accent_color("bright_yellow")
    tyro.cli(tyro.conf.FlagConversionOff[TextureMesh]).main()


if __name__ == "__main__":
    entrypoint()

# For sphinx docs
get_parser_fn = lambda: tyro.extras.get_parser(TextureMesh)  # noqa

"""Texture bake: RGB comes from directions the training cameras saw, and the bake's short rays need few samples."""

import math

import pytest
import torch
from torch import nn

from sdfstudio.cameras.rays import RayBundle
from sdfstudio.data.scene_box import SceneBox
from sdfstudio.exporter.texture_utils_v2 import query_nerf_textures
from sdfstudio.field_components.field_heads import FieldHeadNames
from sdfstudio.fields.sdf_field import SDFFieldConfig
from sdfstudio.models.neus import NeuSModel, NeuSModelConfig
from sdfstudio.models.neus_facto import NeuSFactoModel, NeuSFactoModelConfig
from sdfstudio.pipelines.base_pipeline import Pipeline

SEEN, UNSEEN = 0.4, 0.05


class OrbitColourModel(nn.Module):
    """A colour network trained on an orbit above the object: right for rays looking down at the surface,
    arbitrary (dark) for directions no camera covered."""

    device = torch.device("cpu")

    def get_outputs_for_camera_ray_bundle(self, ray_bundle: RayBundle, progress: bool = False, keys=None) -> dict:
        looks_down = ray_bundle.directions[..., 2:] < -0.2
        rgb = torch.where(looks_down, torch.tensor(SEEN), torch.tensor(UNSEEN)).expand(-1, -1, 3)
        return {"rgb": rgb, "normal": -ray_bundle.directions, "accumulation": torch.ones_like(rgb[..., :1])}


class ModelOnlyPipeline(Pipeline):
    def __init__(self, model: nn.Module) -> None:
        nn.Module.__init__(self)
        self.wrapped = model

    @property
    def model(self):
        return self.wrapped


def test_bake_colours_texels_from_camera_directions_orbit_above():
    # Eight cameras on a ring 30 deg above the object. Texel 0 sits on a vertical side facing +x, which
    # no camera sees head-on; texel 1 faces straight down, which no camera sees at all.
    ring = [2 * math.pi * i / 8 for i in range(8)]
    up = math.radians(30)
    centres = torch.tensor(
        [[3 * math.cos(a) * math.cos(up), 3 * math.sin(a) * math.cos(up), 3 * math.sin(up)] for a in ring]
    )
    origins = torch.zeros(1, 2, 3)
    normals = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]])

    textures = query_nerf_textures(
        ModelOnlyPipeline(OrbitColourModel()), origins, normals, torch.ones(1, 2, dtype=torch.bool), centres
    )

    rgb = textures["rgb"][0]
    assert torch.allclose(rgb[0], torch.full((3,), SEEN)), "a side the cameras saw from above bakes what they saw"
    assert torch.allclose(rgb[1], torch.full((3,), UNSEEN)), "a texel no camera faces keeps the query along the normal"
    assert torch.allclose(textures["normal"][0], normals[0]), "the normal map comes from the query along the normal"


class HazyModel(nn.Module):
    """A surface that lets 40% of the ray through towards a background, and nothing at all for rays at x > 0.5."""

    device = torch.device("cpu")

    def __init__(self) -> None:
        super().__init__()
        self.field_background = nn.Identity()  # stands for the background network

    def get_outputs_for_camera_ray_bundle(self, ray_bundle: RayBundle, progress: bool = False, keys=None) -> dict:
        opacity = torch.where(ray_bundle.origins[..., :1] > 0.5, 0.0, 0.6)
        behind = 0.2 * (1 - opacity) if isinstance(self.field_background, nn.Identity) else 0.0
        colour = (0.8 * opacity).expand(-1, -1, 3)
        return {
            "rgb": colour + behind,
            "diffuse": colour,
            "roughness": 0.5 * opacity,
            "normal": -ray_bundle.directions,
            "accumulation": opacity,
        }


def test_bake_takes_colour_and_material_from_the_surface_alone():
    model = HazyModel()
    origins = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    normals = torch.tensor([[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]])

    textures = query_nerf_textures(
        ModelOnlyPipeline(model), origins, normals, torch.ones(1, 2, dtype=torch.bool), torch.zeros(1, 3), num_cameras=0
    )

    for key, value in (("rgb", 0.8), ("diffuse", 0.8), ("roughness", 0.5)):
        assert torch.allclose(textures[key][0, 0], torch.tensor(value)), f"{key} is the surface's, not thinned by haze"
    assert torch.allclose(textures["rgb"][0, 1], torch.tensor(0.2)), "a ray that hits nothing shows what lies behind"
    assert isinstance(model.field_background, nn.Identity), "later renders have their background"


def test_bake_keeps_the_foreground_boundary_of_a_merged_background():
    # neus-facto merges the background into the samples outside the unit sphere, so the SDF there was never
    # seen; the extraction cube reaches out there. The surface here, a sphere of radius 1.2, lies outside.
    torch.manual_seed(0)
    field = SDFFieldConfig(num_layers=2, hidden_dim=32, num_layers_color=2, hidden_dim_color=32, bias=1.2)
    field.inside_outside = False
    scene_box = SceneBox(aabb=torch.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]))
    model = NeuSFactoModel(
        config=NeuSFactoModelConfig(sdf_field=field, background_model="mlp"),
        scene_box=scene_box,
        num_train_data=1,
        device="cpu",
    ).eval()
    normals = torch.full((1, 1, 3), 3**-0.5)
    origins = 1.2 * normals

    def background(ray_samples):
        ones = torch.ones_like(ray_samples.frustums.starts)
        return {FieldHeadNames.DENSITY: 1e3 * ones, FieldHeadNames.RGB: 0.25 * ones.expand(*ones.shape[:-1], 3)}

    model.field_background.forward = background

    textures = query_nerf_textures(
        ModelOnlyPipeline(model), origins, normals, torch.ones(1, 1, dtype=torch.bool), torch.zeros(1, 3), num_cameras=0
    )

    assert torch.allclose(textures["rgb"][0, 0], torch.tensor(0.25), atol=1e-3), "the SDF coloured a texel out there"
    assert torch.allclose(textures["normal"][0, 0], normals[0, 0]), "a texel out there keeps the mesh's normal"


@pytest.mark.parametrize(
    "config_class,model_class", [(NeuSModelConfig, NeuSModel), (NeuSFactoModelConfig, NeuSFactoModel)]
)
def test_bake_matches_the_models_own_sampling_on_a_soft_surface(config_class, model_class):
    torch.manual_seed(0)
    field = SDFFieldConfig(
        appearance="pbr",
        use_grid_feature=True,
        num_layers=2,
        hidden_dim=32,
        num_layers_color=2,
        hidden_dim_color=32,
        geo_feat_dim=8,
        num_levels=2,
        log2_hashmap_size=8,
        bias=0.3,
        inside_outside=False,
    )
    # a sphere collider replaces the ends of every ray it is given, the bake's included
    scene_box = SceneBox(aabb=torch.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]), collider_type="sphere", radius=1.0)
    model = model_class(
        config=config_class(sdf_field=field, background_model="mlp"),
        scene_box=scene_box,
        num_train_data=1,
        device="cpu",
    ).eval()
    with torch.no_grad():
        model.field.deviation_network.variance.fill_(0.6)
        model.field.material_pred.weight.mul_(30.0)  # a material that changes across the soft surface
        # surface points of the initial field, found along rays from the centre
        normals = torch.nn.functional.normalize(torch.randn(64, 3), dim=-1)
        radii = torch.linspace(0.05, 0.8, 2000)
        sdf = model.field.forward_geonetwork((normals[:, None] * radii[None, :, None]).reshape(-1, 3))[:, 0]
        origins = normals * radii[(sdf.reshape(64, -1) > 0).int().argmax(dim=1), None]

    length = 0.2
    rays = RayBundle(
        origins=(origins + 0.5 * length * normals)[None],
        directions=-normals[None],
        pixel_area=torch.ones(1, 64, 1),
        camera_indices=torch.zeros(1, 64, 1, dtype=torch.long),
        directions_norm=torch.ones(1, 64, 1),
        nears=torch.zeros(1, 64, 1),
        fars=torch.full((1, 64, 1), length),
    )
    collider, model.collider = model.collider, None
    reference = model.get_outputs_for_camera_ray_bundle(rays)
    model.collider = collider
    for key in ("diffuse", "roughness", "metallic"):
        reference[key] = reference[key] / reference["accumulation"]

    def render_setup():
        sampler = getattr(model, "proposal_sampler", None) or model.sampler
        config = model.config
        colour = model.renderer_rgb.background_color
        return sampler, model.collider, config.eval_num_rays_per_chunk, config.background_model, id(colour)

    before = render_setup()

    def searched(*_):
        raise AssertionError("a bake ray searched for the surface")

    with pytest.MonkeyPatch.context() as patch:
        # what the models' own samplers ask where the surface is
        patch.setattr(model.field, "get_sdf", searched)
        if model_class is NeuSFactoModel:
            patch.setattr(model, "density_fns", [searched] * len(model.density_fns))
        baked = query_nerf_textures(
            ModelOnlyPipeline(model),
            origins[None],
            normals[None],
            torch.ones(1, 64, dtype=torch.bool),
            torch.zeros(1, 3),
            num_cameras=0,
            ray_length=length,
        )

    for key in ("diffuse", "roughness", "metallic", "normal"):
        difference = (baked[key] - reference[key]).abs().mean().item()
        assert difference < 1 / 255, f"{key} differs by {255 * difference:.2f} of 255"
    assert render_setup() == before, "later renders sample as before the bake"

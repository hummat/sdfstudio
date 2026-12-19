"""Chunked rendering of a ray bundle."""

import torch

from sdfstudio.cameras.rays import RayBundle
from sdfstudio.data.scene_box import SceneBox
from sdfstudio.models.base_model import Model, ModelConfig


class PerSampleOutputsModel(Model):
    """Returns a per-ray colour and per-sample weights, as the surface models do."""

    def get_param_groups(self):
        return {}

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        return {}

    def get_outputs(self, ray_bundle: RayBundle):
        return {"rgb": ray_bundle.origins, "weights": torch.ones(len(ray_bundle), 64, 1)}


def test_chunked_render_keeps_only_requested_outputs():
    # A 4096^2 texture bake queries 10M rays; kept per-sample outputs ran a 20 GB export out of memory.
    config = ModelConfig(enable_collider=False, eval_num_rays_per_chunk=3)
    model = PerSampleOutputsModel(config, SceneBox(aabb=torch.ones(2, 3)), num_train_data=1)
    origins = torch.arange(30.0).reshape(1, 10, 3)
    bundle = RayBundle(origins=origins, directions=torch.ones(1, 10, 3), pixel_area=torch.ones(1, 10, 1))

    outputs = model.get_outputs_for_camera_ray_bundle(bundle, keys=("rgb",))

    assert outputs.keys() == {"rgb"}, "per-sample outputs the caller did not ask for are dropped"
    assert torch.equal(outputs["rgb"], origins), "chunks reassemble in ray order"

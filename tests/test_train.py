# pylint: disable=protected-access
"""
Default test to make sure train runs
"""

from __future__ import annotations

import copy
import importlib.util
import os
import tempfile
from pathlib import Path

import pytest
import torch

from scripts.train import launch, train_loop
from sdfstudio.configs.base_config import Config
from sdfstudio.configs.method_configs import method_configs
from sdfstudio.data.dataparsers.blender_dataparser import BlenderDataParserConfig
from sdfstudio.models import neus
from sdfstudio.utils import writer

TCNN_EXISTS = importlib.util.find_spec("tinycudann") is not None

USE_CUDA = os.environ.get("SDFSTUDIO_TEST_USE_CUDA", "0") == "1" and torch.cuda.is_available()

# Methods excluded from this smoke test:
# - "base": not a runnable method
# - "instant-ngp": requires TCNN
# - "semantic-nerfw": requires semantic metadata + TCNN
# - "nerfacto": kept out since this repo is primarily SDF-focused; also can be TCNN-heavy
# - "phototourism": requires dataset-specific extras
# - "dto": requires nerfacc CUDA APIs not present in the pinned nerfacc version
# - "neusW": requires NeuralReconW sampling infrastructure (coarse grids/etc.)
# - "neus-acc": requires nerfacc acceleration components not present in the pinned nerfacc version
BLACKLIST = ["base", "instant-ngp", "semantic-nerfw", "nerfacto", "phototourism", "dto", "neusW", "neus-acc"]

# These methods instantiate TCNN-only modules (e.g. proposal nets) and won't run on CPU.
if not USE_CUDA:
    BLACKLIST += ["bakedsdf", "bakedsdf-mlp", "bakedangelo"]


def set_reduced_config(config: Config):
    """Reducing the config settings to speedup test"""
    # Keep this test deterministic + CI-friendly: default to CPU even if a GPU is present.
    # Opt-in to CUDA via `SDFSTUDIO_TEST_USE_CUDA=1`.
    config.machine.num_gpus = torch.cuda.device_count() if USE_CUDA else 0
    config.trainer.max_num_iterations = 2
    # Run an eval batch, an eval image and a checkpoint save at step 1 so their code paths are tested;
    # the test images are 50x50, so this stays cheap. Evaluating all images adds nothing on one image.
    config.trainer.steps_per_save = 1
    config.trainer.steps_per_eval_batch = 1
    config.trainer.steps_per_eval_image = 1
    config.trainer.steps_per_eval_all_images = 10**9

    # reduce dataset factors; set dataset to test
    config.pipeline.datamanager.dataparser = BlenderDataParserConfig(data=Path("tests/data/lego_test"))
    config.pipeline.datamanager.train_num_images_to_sample_from = 1
    config.pipeline.datamanager.train_num_rays_per_batch = 4
    config.pipeline.datamanager.eval_num_rays_per_batch = 16
    # Eval at full resolution: half of the 50x50 test image is too small for LPIPS's AlexNet.
    config.pipeline.datamanager.eval_camera_res_scale_factor = 1.0
    # The test images carry no 'fg_mask', which foreground-weighted sampling (neus-grid) needs.
    config.pipeline.datamanager.train_fg_sample_fraction = 0.0

    # use tensorboard logging instead of wandb
    config.vis = "tensorboard"
    config.logging.steps_per_log = 10**9
    config.logging.enable_profiler = False
    config.logging.local_writer.enable = False

    # reduce model factors
    # Render the eval image in small chunks; the default chunk takes gigabytes on CPU.
    config.pipeline.model.eval_num_rays_per_chunk = 128
    # Neuralangelo's 2**22-entry hash tables take over 8 GB with their optimizer state.
    if hasattr(config.pipeline.model, "sdf_field"):
        config.pipeline.model.sdf_field.log2_hashmap_size = 16
    if hasattr(config.pipeline.model, "num_coarse_samples"):
        config.pipeline.model.num_coarse_samples = 4
    if hasattr(config.pipeline.model, "num_importance_samples"):
        config.pipeline.model.num_importance_samples = 4
    # disable losses that require extra datamanager inputs (pairs/src cameras/etc.)
    if hasattr(config.pipeline.model, "patch_warp_loss_mult"):
        config.pipeline.model.patch_warp_loss_mult = 0.0
    # remove viewer
    config.viewer.enable = False

    # model specific config settings
    if config.method_name == "instant-ngp" and not TCNN_EXISTS:
        config.pipeline.model.field_implementation = "torch"

    return config


def run_train(config: Config) -> None:
    """Train in this process. Event writers are module globals that outlive a run, so drop the ones
    earlier runs registered; they write to those runs' (possibly deleted) output directories."""
    writer.EVENT_WRITERS.clear()
    train_loop(local_rank=0, world_size=config.machine.num_gpus * config.machine.num_machines, config=config)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.integration
@pytest.mark.slow
@torch.amp.autocast("cuda", enabled=False)
def test_train():
    """test run train script works properly"""
    all_config_names = method_configs.keys()
    with tempfile.TemporaryDirectory(prefix="sdfstudio-test-") as tmpdir:
        for config_name in all_config_names:
            if config_name in BLACKLIST:
                print("skipping", config_name)
                continue
            print(f"testing run for: {config_name}")
            config = method_configs[config_name]
            config = set_reduced_config(config)
            config.output_dir = Path(tmpdir)
            config.experiment_name = "pytest"
            config.timestamp = "test"
            run_train(config)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.integration
@pytest.mark.slow
@torch.amp.autocast("cuda", enabled=False)
def test_train_pbr_occlusion():
    """neus-facto trains with the PBR appearance and occlusion-aware deferred shading."""
    config = set_reduced_config(copy.deepcopy(method_configs["neus-facto"]))
    config.pipeline.model.sdf_field.appearance = "pbr"
    config.pipeline.model.pbr_occlusion = True
    with tempfile.TemporaryDirectory(prefix="sdfstudio-test-") as tmpdir:
        config.output_dir = Path(tmpdir)
        config.experiment_name = "pytest-pbr"
        config.timestamp = "test"
        run_train(config)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@torch.amp.autocast("cuda", enabled=False)
def test_stop_on_fog_ends_the_training_without_saving(monkeypatch, tmp_path):
    """An untrained surface is fog: with stop_on_fog the run ends with FOG_EXIT_CODE before its first checkpoint."""
    monkeypatch.setattr(neus, "SHARPNESS_STEP", 1)
    config = set_reduced_config(copy.deepcopy(method_configs["neus-grid"]))
    config.machine.num_gpus = 0
    config.pipeline.model.stop_on_fog = True
    config.output_dir = tmp_path
    config.experiment_name = "pytest-fog"
    config.timestamp = "test"
    writer.EVENT_WRITERS.clear()

    with pytest.raises(SystemExit) as stopped:
        launch(train_loop, num_gpus_per_machine=0, config=config)

    assert stopped.value.code == neus.FOG_EXIT_CODE
    assert not list(tmp_path.rglob("*.ckpt"))


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize(("fog", "code"), [(0.0, neus.SOFT_EXIT_CODE), (neus.FOG, neus.FOG_EXIT_CODE)])
@torch.amp.autocast("cuda", enabled=False)
def test_stop_on_soft_ends_a_weak_training_with_a_checkpoint(monkeypatch, tmp_path, fog, code):
    """A surface that is softer than usual but no fog ends the run with a checkpoint to go on from; `stop_on_fog`
    comes first where the surface is fog."""
    monkeypatch.setattr(neus, "SHARPNESS_STEP", 1)
    monkeypatch.setattr(neus, "FOG", fog)
    config = set_reduced_config(copy.deepcopy(method_configs["neus-grid"]))
    config.machine.num_gpus = 0
    config.pipeline.model.stop_on_fog = True
    config.pipeline.model.stop_on_soft = True
    config.output_dir = tmp_path
    config.experiment_name = "pytest-soft"
    config.timestamp = "test"
    writer.EVENT_WRITERS.clear()

    with pytest.raises(SystemExit) as stopped:
        launch(train_loop, num_gpus_per_machine=0, config=config)

    assert stopped.value.code == code
    saved = [path.name for path in tmp_path.rglob("*.ckpt")]
    assert saved == (["step-000000001.ckpt"] if code == neus.SOFT_EXIT_CODE else [])


if __name__ == "__main__":
    test_train()

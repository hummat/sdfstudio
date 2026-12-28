"""Trainer.train's step range (max_num_iterations counts the whole run, also when it resumes), and a
training with no photo held out for evaluation."""

from __future__ import annotations

import copy
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from scripts.eval import ComputePSNR
from sdfstudio.configs.method_configs import method_configs
from sdfstudio.data.dataparsers.nerfstudio_dataparser import NerfstudioDataParserConfig
from sdfstudio.engine.trainer import Trainer, check_grad_scale
from sdfstudio.utils import writer
from sdfstudio.utils.eval_utils import eval_setup


def test_grad_scale_check_stops_persistent_nan_and_names_the_loss() -> None:
    losses = {"rgb_loss": torch.tensor(0.1), "interlevel_loss": torch.tensor(float("nan"))}
    # a single skipped step only halves the scale: training goes on
    check_grad_scale(2.0**15, losses)
    with pytest.raises(RuntimeError, match="non-finite losses: interlevel_loss$"):
        check_grad_scale(2.0**-17, losses)


@pytest.mark.parametrize(("start", "trained"), [(0, list(range(10))), (7, [7, 8, 9]), (10, [])])
def test_train_ends_at_max_num_iterations(monkeypatch: pytest.MonkeyPatch, start: int, trained: list[int]) -> None:
    steps: list[int] = []
    saved: list[int] = []
    trainer = object.__new__(Trainer)
    vars(trainer).update(
        config=SimpleNamespace(
            is_viewer_enabled=lambda: False,
            trainer=SimpleNamespace(max_num_iterations=10, steps_per_save=1000),
            logging=SimpleNamespace(steps_per_log=1000),
            pipeline=SimpleNamespace(datamanager=SimpleNamespace(train_num_rays_per_batch=1)),
            viewer=SimpleNamespace(quit_on_train_completion=True),
        ),
        _start_step=start,  # what _load_checkpoint sets after loading the checkpoint of step start - 1
        pipeline=SimpleNamespace(
            datamanager=SimpleNamespace(train_dataset=object(), eval_dataset=None), train=lambda: None
        ),
        callbacks=[],
        train_iteration=lambda step: (steps.append(step), (0.0, {}, {}))[1],
        eval_iteration=lambda step: None,
        save_checkpoint=saved.append,
        grad_scaler=SimpleNamespace(get_scale=lambda: 1.0),
    )
    monkeypatch.setattr(writer, "time", itertools.count().__next__)  # nonzero step durations
    monkeypatch.setattr(writer, "put_time", lambda **_: None)
    monkeypatch.setitem(writer.GLOBAL_BUFFER, "max_iter", 10)

    trainer.train()

    assert steps == trained, "a resumed run trains only the steps left to max_num_iterations"
    assert saved[-1] == 9, "the final checkpoint is the run's last step"


def _write_photos(data: Path, count: int) -> None:
    """A nerfstudio dataset of COUNT small photos taken from a circle around the origin."""
    data.mkdir(parents=True)
    frames = []
    for i, angle in enumerate(np.linspace(0, 2 * np.pi, count, endpoint=False)):
        back = np.array([np.cos(angle), np.sin(angle), 0.0])  # the camera looks along -back
        right = np.array([-np.sin(angle), np.cos(angle), 0.0])
        pose = np.eye(4)
        pose[:3, :3] = np.stack([right, np.cross(back, right), back], axis=1)
        pose[:3, 3] = 3 * back
        Image.new("RGB", (16, 16), (i * 20, 90, 90)).save(data / f"{i}.png")
        frames.append({"file_path": f"{i}.png", "transform_matrix": pose.tolist()})
    meta = {"fl_x": 20, "fl_y": 20, "cx": 8, "cy": 8, "w": 16, "h": 16, "frames": frames}
    (data / "transforms.json").write_text(json.dumps(meta))


def test_train_without_held_out_photos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A split of 0.95 holds out none of 8 photos: the training skips every evaluation and finishes."""
    monkeypatch.setattr(writer, "EVENT_WRITERS", [])
    monkeypatch.setattr(writer, "EVENT_STORAGE", [])
    _write_photos(tmp_path / "data", 8)
    config = copy.deepcopy(method_configs["neus"])
    config.output_dir, config.experiment_name, config.timestamp = tmp_path / "train", "few", "run"
    config.vis = "tensorboard"
    config.logging.enable_profiler = config.logging.local_writer.enable = False
    config.trainer.max_num_iterations = 2
    config.trainer.steps_per_eval_batch = config.trainer.steps_per_eval_image = 1
    config.trainer.steps_per_eval_all_images = 1
    manager = config.pipeline.datamanager
    manager.dataparser = NerfstudioDataParserConfig(data=tmp_path / "data", train_split_fraction=0.95)
    manager.train_num_rays_per_batch = 4
    config.pipeline.model.num_samples = config.pipeline.model.num_samples_importance = 4
    config.pipeline.model.eval_num_rays_per_chunk = 512
    config.save_config()

    trainer = Trainer(config, world_size=0)
    trainer.setup()
    trainer.train()

    assert len(trainer.pipeline.datamanager.train_dataset) == 8, "all photos train"
    assert capsys.readouterr().out.count("skipping every evaluation") == 1
    assert (config.get_checkpoint_dir() / "step-000000001.ckpt").exists()

    config_path = config.get_base_dir() / "config.yml"
    _, pipeline, _ = eval_setup(config_path)  # what export and rendering start with
    camera = pipeline.datamanager.first_eval_camera()  # where sdf-render's spiral starts
    assert (camera.height.item(), camera.width.item()) == (8, 8), "at evaluation resolution"
    with pytest.raises(SystemExit, match="nothing to evaluate"):
        ComputePSNR(load_config=config_path, output_path=tmp_path / "eval.json").main()

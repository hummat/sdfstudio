"""eval_setup loads the checkpoint of the run whose config it is given."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from sdfstudio.configs.base_config import Config
from sdfstudio.pipelines.base_pipeline import Pipeline, VanillaPipelineConfig
from sdfstudio.utils.eval_utils import eval_setup


class _Pipeline(Pipeline):
    def load_pipeline(self, loaded_state: dict) -> None:
        self.loaded_state = loaded_state


def test_eval_setup_loads_a_resumed_runs_own_latest_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # a decay branch resumed its main run's step 4000, then saved its own checkpoint at 5000
    config = Config()
    config.trainer.load_dir = tmp_path / "main" / "sdfstudio_models"
    config.trainer.load_step = 4000
    models = tmp_path / "branch" / config.trainer.relative_model_dir
    models.mkdir(parents=True)
    torch.save({"step": 5000, "pipeline": {"weights": 5000}}, models / "step-000005000.ckpt")
    (models / "note.txt").write_text("a file of the user", "utf8")
    config_path = tmp_path / "branch" / "config.yml"
    config_path.write_text(yaml.dump(config), "utf8")
    monkeypatch.setattr(VanillaPipelineConfig, "setup", lambda self, **kwargs: _Pipeline())

    _, pipeline, checkpoint = eval_setup(config_path)

    assert checkpoint == models / "step-000005000.ckpt", "the branch's own checkpoint, not the step it resumed"
    assert pipeline.loaded_state == {"weights": 5000}

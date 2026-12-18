"""Trainer.train's step range: max_num_iterations counts the whole run, also when it resumes."""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import pytest
import torch

from sdfstudio.engine.trainer import Trainer, check_grad_scale
from sdfstudio.utils import writer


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
        pipeline=SimpleNamespace(datamanager=SimpleNamespace(train_dataset=object()), train=lambda: None),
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

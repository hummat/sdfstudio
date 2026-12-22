"""The live preview: what a browser gets, what it costs the training, and that the training is not changed."""

from __future__ import annotations

import json
import socket
import struct
import threading
import time
import zlib
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
import torch
from test_live import _attempt, _config, _records, _train

from sdfstudio.configs.base_config import Config
from sdfstudio.engine import live_preview
from sdfstudio.engine.live_preview import Budget, Preview, undisturbed
from sdfstudio.model_components.ray_samplers import NeuSSampler, ProposalNetworkSampler
from sdfstudio.models.base_model import Model

BALL = 0.5  # the radius of the model below


class Ball(Model):
    """A model that renders a red ball around the origin and behaves like the real ones: it draws random numbers,
    and its sampler counts."""

    device = torch.device("cpu")

    def __init__(self) -> None:
        torch.nn.Module.__init__(self)  # without what a Model sets up from its config
        self.config = SimpleNamespace(eval_num_rays_per_chunk=4096)
        self.sampler = ProposalNetworkSampler()
        self.rays = 0
        self.fail: Exception | None = None

    def forward(self, rays: Any) -> dict[str, torch.Tensor]:
        assert not self.training and not torch.is_grad_enabled()
        self.sampler._steps_since_update = 0
        torch.rand(3)
        if self.fail:
            raise self.fail
        self.rays += len(rays)
        along = -(rays.origins * rays.directions).sum(-1, keepdim=True)
        gap = (rays.origins + along * rays.directions).norm(dim=-1, keepdim=True)
        hit = (gap < BALL).float()
        depth = (along - (BALL**2 - gap**2).clamp_min(0).sqrt()) / rays.directions_norm
        rgb = hit * torch.tensor([1.0, 0.0, 0.0])
        return {"rgb": rgb, "depth": depth, "accumulation": hit, "normal_vis": hit.expand(-1, 3)}


class Browser:
    def __init__(self, path: Path) -> None:
        self.socket = socket.socket(socket.AF_UNIX)
        self.socket.settimeout(60)
        self.socket.connect(str(path))
        self.file = self.socket.makefile("rb")

    def say(self, kind: str, **data: Any) -> None:
        self.socket.sendall(json.dumps({"type": kind, **data}).encode() + b"\n")

    def look(self, rev: int, height: int = 64) -> None:
        """From two units in front of the ball, which is then 0.52 units per unit of focal length wide."""
        pose = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, -2, 0, 0, 0, 1]
        size = {"width": height * 3 // 2, "height": height, "cx": height * 0.75, "cy": height / 2}
        self.say("field.camera", rev=rev, fx=float(height), fy=float(height), c2w=pose, **size)

    def read(self) -> tuple[dict[str, Any], bytes]:
        size, header = struct.unpack("<II", self.file.read(8))
        return json.loads(self.file.read(header)), self.file.read(size - 4 - header)

    def frame(self) -> tuple[dict[str, Any], bytes]:
        while True:
            header, payload = self.read()
            if header["type"] == "field.frame":
                return header, payload


@pytest.fixture
def preview(tmp_path: Path) -> Iterator[Preview]:
    preview = Preview(tmp_path / "live.sock", Ball(), Budget(train_share=0.9))
    yield preview
    preview.close()


def _heard(preview: Preview, view: tuple[int, int] | None, credits: int = 1) -> None:
    """Wait until the preview knows that its browser wants VIEW."""
    for _ in range(6000):
        client = preview.link.client
        if client and client.view == view and client.credits >= credits:
            return
        time.sleep(0.01)
    raise AssertionError("the preview did not hear the browser")


def _steps(preview: Preview, count: int) -> None:
    """COUNT training steps of one second each, as the budget counts them."""
    for step in range(count):
        preview.budget._since -= 1.0
        with preview.budget.spending():
            preview.after_step(step)


def test_the_browser_sees_the_field_from_its_camera(preview: Preview) -> None:
    assert preview.channels == ["rgb", "depth", "normal", "accumulation"]
    browser = Browser(preview.link.path)
    browser.say("field.settings", rev=3, channel="rgb", depth=True)
    browser.look(rev=7)
    browser.say("credit")
    _heard(preview, (7, 3))
    _steps(preview, 1)
    assert browser.read()[0]["state"] == "training"
    header, payload = browser.frame()
    assert (header["cam_rev"], header["settings_rev"], header["w"], header["h"]) == (7, 3, 96, 64)
    colour, depth = header["color"], header["depth"]
    image = cv2.imdecode(np.frombuffer(payload[: colour["length"]], np.uint8), cv2.IMREAD_COLOR)
    assert image[32, 48, 2] > 200 and image[32, 48, 0] < 50 and image[2, 2].max() < 50  # red, on black
    packed = zlib.decompress(payload[depth["offset"] : depth["offset"] + depth["length"]], wbits=-15)
    values = np.frombuffer(packed, "<u2").reshape(64, 96)
    assert values[2, 2] == 65535
    z = depth["near"] + values[32, 48] / 65534 * (depth["far"] - depth["near"])
    assert z == pytest.approx(2 - BALL, abs=0.01)


def test_nothing_is_rendered_without_a_browser_or_a_credit(preview: Preview) -> None:
    rays = preview.model.rays
    _steps(preview, 3)
    browser = Browser(preview.link.path)
    browser.look(rev=1)
    _heard(preview, (1, 0), credits=0)
    _steps(preview, 3)
    assert preview.model.rays == rays
    browser.say("credit")
    _heard(preview, (1, 0))
    _steps(preview, 5)
    assert browser.frame()[0]["cam_rev"] == 1
    assert preview.model.rays == rays + 96 * 64  # one frame for one credit


def test_training_keeps_its_share_of_the_time(preview: Preview, monkeypatch: pytest.MonkeyPatch) -> None:
    """The clock moves by a second for each step and by 10 ms for each thousand rays."""
    now = [0.0]
    monkeypatch.setattr(live_preview.time, "monotonic", lambda: now[0] + preview.model.rays * 1e-5)
    preview.budget._since = live_preview.time.monotonic()
    browser = Browser(preview.link.path)
    browser.look(rev=1, height=720)
    start, frames = preview.model.rays, 0
    for step in range(200):
        client = preview.link.client
        if client is None or client.credits == 0:
            browser.say("credit")
            _heard(preview, (1, 0))
        now[0] += 0.1
        with preview.budget.spending():
            preview.after_step(step)
    spent = (preview.model.rays - start) * 1e-5
    assert 0.5 < spent / (200 * 0.1) * 10 <= 1.1, "about a tenth of the training time, at most a burst more"
    while frames < 3:
        header, _ = browser.frame()
        frames += 1
        assert header["h"] >= live_preview.MIN_HEIGHT


def test_a_held_training_refines_the_view_and_goes_on(preview: Preview) -> None:
    browser = Browser(preview.link.path)
    browser.look(rev=1)
    browser.say("credit")
    browser.say("field.pause", ttl_s=20)
    _heard(preview, (1, 0))
    training = threading.Thread(target=_steps, args=(preview, 1))
    training.start()
    passes = []
    while not passes or passes[-1] < live_preview.PASSES:
        header, payload = browser.frame()
        passes.append(header["passes"])
        browser.say("credit")
    assert passes == sorted(passes) and header["color"]["format"] == "png"
    assert training.is_alive()  # it waits
    browser.look(rev=2)
    assert browser.frame()[0]["cam_rev"] in (1, 2)
    browser.say("field.pause", ttl_s=0)
    training.join(60)
    assert not training.is_alive()


@pytest.mark.parametrize("how", ["leaves", "goes silent"])
def test_a_browser_that_is_gone_holds_no_training(preview: Preview, how: str) -> None:
    browser = Browser(preview.link.path)
    browser.look(rev=1)
    browser.say("field.pause", ttl_s=60 if how == "leaves" else 0.3)
    _heard(preview, (1, 0), credits=0)
    training = threading.Thread(target=_steps, args=(preview, 1))
    training.start()
    if how == "leaves":
        browser.file.close()
        browser.socket.close()
    training.join(60)
    assert not training.is_alive()


def test_a_second_window_takes_over(preview: Preview) -> None:
    first = Browser(preview.link.path)
    first.look(rev=1)
    _heard(preview, (1, 0), credits=0)
    second = Browser(preview.link.path)
    assert first.read()[0] == {"v": 1, "type": "field.bye", "reason": "replaced"}
    assert first.file.read() == b""
    second.look(rev=5)
    second.say("credit")
    _heard(preview, (5, 0))
    _steps(preview, 1)
    assert second.frame()[0]["cam_rev"] == 5


def test_a_full_gpu_makes_frames_smaller_and_then_ends_them(preview: Preview) -> None:
    preview.model.fail = torch.cuda.OutOfMemoryError()
    browser = Browser(preview.link.path)
    browser.look(rev=1)
    browser.say("credit")
    _heard(preview, (1, 0))
    for _ in range(1000):  # each failure costs budget, more on a slow machine
        _steps(preview, 1)
        if preview._problem:
            break
    _steps(preview, 1)  # tells the browser
    states = [browser.read()[0] for _ in range(4)]
    assert [s["max_height"] for s in states] == [1080, 540, 270, 135]
    assert [bool(s["problem"]) for s in states] == [False, False, False, True]


def test_a_failing_render_leaves_the_training_as_it_was(preview: Preview) -> None:
    model = preview.model
    model.train()
    model.sampler._steps_since_update = 4
    before = torch.get_rng_state()
    model.fail = RuntimeError("a bug")
    browser = Browser(preview.link.path)
    browser.look(rev=1)
    browser.say("credit")
    _heard(preview, (1, 0))
    _steps(preview, 2)
    assert model.training and model.sampler._steps_since_update == 4
    assert torch.equal(torch.get_rng_state(), before)
    browser.read()
    assert browser.read()[0]["problem"] == "RuntimeError: a bug"


def test_only_the_still_gets_all_the_samples(preview: Preview, monkeypatch: pytest.MonkeyPatch) -> None:
    model = preview.model
    render, counts = model.forward, []
    model.sampler = NeuSSampler(num_samples=64, num_samples_importance=64)
    monkeypatch.setattr(model, "forward", lambda rays: counts.append(model.sampler.num_samples) or render(rays))
    browser = Browser(preview.link.path)
    browser.look(rev=1)
    browser.say("credit")
    _heard(preview, (1, 0))
    _steps(preview, 1)
    assert counts and set(counts) == {live_preview.DRAFT_SAMPLES[0]} and model.sampler.num_samples == 64
    counts.clear()
    browser.look(rev=2, height=16)
    browser.say("credit")
    browser.say("field.pause", ttl_s=20)
    _heard(preview, (2, 0))
    training = threading.Thread(target=_steps, args=(preview, 1))
    training.start()
    browser.frame()
    while browser.frame()[0]["passes"] < live_preview.PASSES:
        browser.say("credit")
    browser.say("field.pause", ttl_s=0)
    training.join(60)
    assert counts[-live_preview.PASSES :] == [64] * live_preview.PASSES


def _facto(dataset: Path) -> Config:
    """A small model of the kind that mini-mesh trains: hash grid and proposal networks."""
    config = _config(dataset, "neus-facto")
    config.trainer.max_num_iterations = 24
    config.trainer.steps_per_save = config.trainer.steps_per_eval_image = 12
    model = config.pipeline.model
    model.num_proposal_samples_per_ray, model.num_neus_samples_per_ray = (16, 8), 8
    model.sdf_field.log2_hashmap_size = 10
    return config


def test_watching_changes_nothing_in_the_training(tmp_path: Path) -> None:
    """A browser that looks from the first step to the last at a real model, which also gives meshes."""
    _train(_facto(tmp_path / "first"))
    expected, expected_states = _train(_facto(tmp_path / "plain"))
    watched = tmp_path / "watched"
    config = _facto(watched)
    config.live.attempt_dir = _attempt(watched)
    config.live.socket, config.live.train_share = tmp_path / "live.sock", 0.1
    config.live.snapshots, config.live.snapshot_every, config.live.snapshot_resolution = "periodic", 6, 24
    frames: list[dict[str, Any]] = []

    def look() -> None:
        while not config.live.socket.exists():
            time.sleep(0.01)
        browser = Browser(config.live.socket)
        browser.say("credit")
        rev = 1
        browser.look(rev, height=8)
        while (header := browser.read()[0])["type"] != "field.bye":
            if header["type"] == "field.frame":
                frames.append(header)
                rev += 1
                browser.look(rev, height=8)
                browser.say("credit")

    watcher = threading.Thread(target=look, daemon=True)
    watcher.start()
    weights, states = _train(config)
    watcher.join(60)
    assert not watcher.is_alive() and len(frames) > 1, "the browser saw the training and was told that it ended"
    assert states == expected_states
    assert all(torch.equal(weights[name], expected[name]) for name in expected)
    records = _records(config.live.attempt_dir)
    assert any(r["type"] == "artifact" and r["data"]["role"] == "mesh_snapshot" for r in records)
    offer = records[0]["data"]
    assert "rgb" in offer["channels"] and offer["train_share"] == 0.1


def test_the_model_is_as_before_after_a_render() -> None:
    model = Ball().train()
    model.sampler._steps_since_update = 4
    before = torch.get_rng_state()
    with undisturbed(model):
        model.sampler._steps_since_update = 0
        torch.rand(1)
    assert model.training and model.sampler._steps_since_update == 4
    assert torch.equal(torch.get_rng_state(), before)

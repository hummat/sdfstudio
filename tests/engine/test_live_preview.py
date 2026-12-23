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
from sdfstudio.field_components.field_heads import FieldHeadNames
from sdfstudio.model_components.ray_samplers import ProposalNetworkSampler
from sdfstudio.model_components.scene_colliders import ObjectCollider
from sdfstudio.models.neus import NeuSModel

BALL = 0.5  # the radius of the model below


class BallField(torch.nn.Module):
    """A red ball around the origin that is as green as the direction it is seen along points up."""

    spatial_distortion = None

    def __init__(self) -> None:
        super().__init__()
        self.radius = torch.nn.Parameter(torch.tensor(BALL))
        self.deviation_network = SimpleNamespace(get_variance=lambda: torch.tensor(200.0))
        self.points = 0
        self.fail: Exception | None = None

    def forward_geonetwork(self, points: torch.Tensor) -> torch.Tensor:
        assert not self.training and not torch.is_grad_enabled()
        torch.rand(3)
        if self.fail:
            raise self.fail
        return points.norm(dim=-1, keepdim=True) - self.radius

    def forward(self, samples: Any, return_alphas: bool = False) -> dict[Any, torch.Tensor]:
        points = samples.frustums.get_start_positions()
        self.points += points[..., 0].numel()
        sdf = self.forward_geonetwork(points)
        gradients = torch.nn.functional.normalize(points, dim=-1)
        slope = (samples.frustums.directions * gradients).sum(-1, keepdim=True).clamp_max(0)
        ends = [torch.sigmoid(200 * (sdf + sign * slope * samples.deltas / 2)) for sign in (-1, 1)]
        return {
            FieldHeadNames.RGB: torch.tensor([1.0, 0.0, 0.0]).expand_as(points),
            FieldHeadNames.SDF: sdf,
            FieldHeadNames.GRADIENT: gradients,
            FieldHeadNames.NORMAL: gradients,
            FieldHeadNames.ALPHA: ((ends[0] - ends[1] + 1e-5) / (ends[0] + 1e-5)).clamp(0, 1),
            "roughness": torch.full_like(sdf, 0.25),
        }


class Ball(NeuSModel):
    """A model that behaves like the real ones: its field draws random numbers, and its sampler counts."""

    device = torch.device("cpu")

    def __init__(self) -> None:
        torch.nn.Module.__init__(self)  # without what a Model sets up from its config
        self.config = SimpleNamespace(pbr_occlusion=False)
        self.collider = ObjectCollider(torch.eye(3), torch.full((3,), 0.7))
        self.sampler = ProposalNetworkSampler()
        self.field = BallField()

    def get_param_groups(self) -> dict[str, list[torch.nn.Parameter]]:
        return {"fields": list(self.field.parameters())}


class Browser:
    def __init__(self, path: Path, shapes: bool = True) -> None:
        self.socket = socket.socket(socket.AF_UNIX)
        self.socket.settimeout(60)
        self.socket.connect(str(path))
        self.file = self.socket.makefile("rb")
        if shapes:
            self.say("field.settings", rev=0, channel="rgb", depth=False, shapes=True)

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

    def next(self, kind: str) -> tuple[dict[str, Any], bytes]:
        while True:
            header, payload = self.read()
            if header["type"] == kind:
                return header, payload


@pytest.fixture
def preview(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Preview]:
    # On a busy machine the surface alone can cost more than a real advance, and the picture waits for a next step.
    monkeypatch.setattr(live_preview, "DEBT", 60.0)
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
    """COUNT training steps of ten seconds each, as the budget counts them."""
    for step in range(count):
        preview.budget._since -= 10.0
        with preview.budget.spending():
            preview.after_step(step)


def test_the_browser_gets_the_surface_and_then_the_field_from_its_camera(preview: Preview) -> None:
    assert preview.channels == ["rgb", "depth", "normal", "roughness", "accumulation"]
    browser = Browser(preview.link.path)
    browser.look(rev=7)
    for _ in range(2):
        browser.say("credit")
    _heard(preview, (7, 0), credits=2)
    _steps(preview, 5)
    status = browser.read()[0]
    assert (status["state"], status["shapes"], status["share"]) == ("training", True, pytest.approx(0.1))

    shape, payload = browser.next("field.shape")
    data = zlib.decompress(payload, wbits=-15)
    quads = np.frombuffer(data, "<u4", 4 * shape["quads"])
    places = np.frombuffer(data, "<u2", 6 * shape["vertices"], quads.nbytes).reshape(-1, 3)
    colours = np.frombuffer(data, np.uint8, offset=quads.nbytes + places.nbytes).reshape(shape["vertices"], -1)
    vertices = places[: shape["vertices"]] / 65535 * shape["size"] + shape["origin"]
    assert quads.max() < shape["vertices"]
    assert np.linalg.norm(vertices, axis=1) == pytest.approx(BALL, abs=1e-3)
    assert shape["channels"] == ["rgb", "normal", "roughness"]
    assert (colours[:, :3] == [255, 0, 0]).all() and (colours[:, 6] == 64).all()

    header, payload = browser.next("field.frame")
    assert (header["cam_rev"], header["w"], header["h"], header["passes"]) == (7, 96, 64, 1)
    image = _image(header["color"], payload)
    assert image.shape == (64, 96, 4)
    assert image[32, 48, 2] > 200 and image[32, 48, 0] < 50 and image[32, 48, 3] > 250 and image[2, 2, 3] == 0
    assert [layer["name"] for layer in header["layers"]] == ["normal", "material"]
    assert _image(header["layers"][1], payload)[32, 48, 2] == pytest.approx(64, abs=3)
    depth = header["depth"]
    packed = zlib.decompress(payload[depth["offset"] : depth["offset"] + depth["length"]], wbits=-15)
    values = np.frombuffer(packed, "<u2").reshape(64, 96)
    assert values[2, 2] == 65535
    z = depth["near"] + values[32, 48] / 65534 * (depth["far"] - depth["near"])
    assert z == pytest.approx(2 - BALL, abs=0.01)


def _image(place: dict[str, Any], payload: bytes) -> np.ndarray:
    data = payload[place["offset"] : place["offset"] + place["length"]]
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)


def test_a_browser_from_before_the_meshes_gets_pictures_on_black(preview: Preview) -> None:
    browser = Browser(preview.link.path, shapes=False)
    browser.say("field.settings", rev=3, channel="roughness", depth=False)
    browser.look(rev=7)
    browser.say("credit")
    _heard(preview, (7, 3))
    _steps(preview, 1)
    assert browser.read()[0]["type"] == "field.status"
    header, payload = browser.read()
    assert (header["type"], header["color"]["format"], header["depth"]) == ("field.frame", "jpeg", None)
    image = _image(header["color"], payload)
    assert image[32, 48] == pytest.approx(64, abs=3) and image[2, 2] < 5


def test_a_browser_that_asks_late_for_the_surface_gets_it_at_once(preview: Preview) -> None:
    browser = Browser(preview.link.path, shapes=False)
    browser.look(rev=1)
    browser.say("credit")
    _heard(preview, (1, 0))
    _steps(preview, 1)
    browser.next("field.frame")
    browser.say("field.settings", rev=1, channel="rgb", depth=False, shapes=True)
    browser.say("credit")
    _heard(preview, (1, 1))
    preview.budget._since -= 1.0  # too soon for a new look at the model
    with preview.budget.spending():
        preview.after_step(1)
    assert browser.next("field.shape")[0]["step"] == 1


def test_nothing_is_done_without_a_browser_or_a_credit(preview: Preview) -> None:
    points = preview.model.field.points
    _steps(preview, 3)
    browser = Browser(preview.link.path)
    browser.look(rev=1)
    _heard(preview, (1, 0), credits=0)
    _steps(preview, 3)
    assert preview.model.field.points == points
    browser.say("credit")
    _heard(preview, (1, 0))
    _steps(preview, 5)
    assert browser.next("field.shape")[0]["step"] == 0
    assert preview._picture is not None and preview._picture.todo is None, "one message for one credit"


class Clock:
    """Moves when a test says so and by 10 us for every sample of the field."""

    def __init__(self, preview: Preview, monkeypatch: pytest.MonkeyPatch) -> None:
        self.preview, self.now = preview, 1e6
        self.trained = 0.0
        monkeypatch.setattr(live_preview.time, "monotonic", self.read)
        preview.budget._since = self.read()
        self.start = self.live

    @property
    def live(self) -> float:
        return self.preview.model.field.points * 1e-5

    def read(self) -> float:
        return self.now + self.live

    def train(self, steps: int, browser: Browser, view: tuple[int, int] | None) -> float:
        """STEPS of 0.1 s with a browser that shows all it gets; returns the live work's share of the time."""
        live = self.live
        for _ in range(steps):
            client = self.preview.link.client
            if client is None or client.credits < 2:
                browser.say("credit")
                _heard(self.preview, view)
            self.now += 0.1
            self.trained += 0.1
            with self.preview.budget.spending():
                self.preview.after_step(int(self.trained * 10))
        return (self.live - live) / (0.1 * steps + self.live - live)


def test_the_browser_chooses_the_share_of_the_time(preview: Preview, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock(preview, monkeypatch)
    browser = Browser(preview.link.path)
    browser.look(rev=1, height=256)
    assert 0.05 < clock.train(300, browser, (1, 0)) < 0.13, "a tenth, and what a new view gets in advance"
    browser.say("field.budget", share=0.4)
    browser.look(rev=2, height=256)
    _heard(preview, (2, 0), credits=0)
    assert 0.2 < clock.train(300, browser, (2, 0)) < 0.32
    browser.say("field.budget", share=0)
    browser.look(rev=3, height=256)
    _heard(preview, (3, 0), credits=0)
    assert clock.train(100, browser, (3, 0)) == 0


def test_views_in_a_row_get_no_more_than_one_advance(preview: Preview, monkeypatch: pytest.MonkeyPatch) -> None:
    """Someone who stops again and again must not take the training's time for longer than DEBT."""
    clock = Clock(preview, monkeypatch)
    browser = Browser(preview.link.path)
    for rev in range(1, 101):
        browser.look(rev, height=512)
        _heard(preview, (rev, 0), credits=0)
        clock.train(5, browser, (rev, 0))
    live = clock.live - clock.start
    assert live <= 0.1 * clock.trained + live_preview.DEBT + 0.5


def test_a_view_that_moves_gets_meshes_and_no_picture(preview: Preview, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock(preview, monkeypatch)
    browser = Browser(preview.link.path)
    browser.look(rev=1, height=512)
    _heard(preview, (1, 0), credits=0)
    clock.train(2, browser, (1, 0))
    assert preview._picture is not None and preview._picture.todo is not None, "a picture is in the works"
    browser.say("field.move")
    _heard(preview, None, credits=0)
    clock.train(300, browser, None)
    assert preview._picture is None
    browser.say("field.budget", share=0.1)
    preview.link.send(preview.link.client, {"type": "end"})
    kinds = []
    while (header := browser.read()[0])["type"] != "end":
        kinds.append((header["type"], header.get("w")))
    assert [kind for kind, _ in kinds].count("field.shape") >= 5
    assert all(width < 768 for kind, width in kinds if kind == "field.frame"), "the large one was given up"


def test_a_view_at_rest_is_refreshed_with_the_newest_weights(preview: Preview, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock(preview, monkeypatch)
    browser = Browser(preview.link.path)
    browser.look(rev=1)
    _heard(preview, (1, 0), credits=0)
    clock.train(20, browser, (1, 0))
    first = browser.next("field.frame")[0]
    with torch.no_grad():
        preview.model.field.radius -= 0.1
    clock.train(200, browser, (1, 0))
    assert preview.model.field.radius.item() == pytest.approx(BALL - 0.1), "the trained weights are back"
    moved = next(h for h in iter(lambda: browser.next("field.shape")[0], None) if h["moved"] > 0)
    assert moved["moved"] == pytest.approx(0.1, abs=0.02)
    header, payload = browser.next("field.frame")
    assert header["step"] >= moved["step"] > first["step"] and header["passes"] == 1, "an old picture is no help"
    depth = header["depth"]
    assert depth["near"] == pytest.approx(2 - BALL + 0.1, abs=0.01)


def test_a_held_training_refines_the_view_and_goes_on(preview: Preview) -> None:
    browser = Browser(preview.link.path, shapes=False)
    browser.look(rev=1)
    browser.say("credit")
    browser.say("field.pause", ttl_s=20)
    _heard(preview, (1, 0))
    training = threading.Thread(target=_steps, args=(preview, 1))
    training.start()
    passes = []
    while not passes or passes[-1] < live_preview.PASSES:
        passes.append(browser.next("field.frame")[0]["passes"])
        browser.say("credit")
    assert passes == sorted(passes)
    assert training.is_alive()  # it waits
    browser.look(rev=2)
    assert browser.next("field.frame")[0]["cam_rev"] in (1, 2)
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
    for _ in range(2):
        second.say("credit")
    _heard(preview, (5, 0), credits=2)
    _steps(preview, 1)
    assert second.next("field.frame")[0]["cam_rev"] == 5


def test_a_full_gpu_makes_pictures_smaller_and_then_ends_them(preview: Preview) -> None:
    browser = Browser(preview.link.path)
    browser.look(rev=1)
    browser.say("credit")
    _heard(preview, (1, 0))
    preview.model.field.fail = torch.cuda.OutOfMemoryError()
    for _ in range(100):
        _steps(preview, 1)
        if preview._problem:
            break
    _steps(preview, 1)  # tells the browser
    states = [browser.next("field.status")[0] for _ in range(4)]
    assert [s["max_height"] for s in states] == [2160, 1080, 540, 270]
    assert [bool(s["problem"]) for s in states] == [False, False, False, True]


def test_a_failing_render_leaves_the_training_as_it_was(preview: Preview) -> None:
    model = preview.model
    model.train()
    model.sampler._steps_since_update = 4
    before, weight = torch.get_rng_state(), model.field.radius.data
    browser = Browser(preview.link.path)
    browser.look(rev=1)
    for _ in range(2):
        browser.say("credit")
    _heard(preview, (1, 0), credits=2)
    model.field.fail = RuntimeError("a bug")
    _steps(preview, 2)
    assert model.training and model.sampler._steps_since_update == 4
    assert model.field.radius.data is not None and model.field.radius.data.data_ptr() == weight.data_ptr()
    assert torch.equal(torch.get_rng_state(), before)
    browser.next("field.status")
    assert browser.next("field.status")[0]["problem"] == "RuntimeError: a bug"


def _facto(dataset: Path) -> Config:
    """A small model of the kind that mini-mesh trains: hash grid and proposal networks."""
    config = _config(dataset, "neus-facto")
    config.trainer.max_num_iterations = 24
    config.trainer.steps_per_save = config.trainer.steps_per_eval_image = 12
    model = config.pipeline.model
    model.num_proposal_samples_per_ray, model.num_neus_samples_per_ray = (16, 8), 8
    model.sdf_field.log2_hashmap_size = 10
    return config


def test_watching_changes_nothing_in_the_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A browser that looks from the first step to the last at a real model, which also gives meshes."""
    monkeypatch.setattr(live_preview, "RESOLUTION", 24)  # there is no GPU here
    _train(_facto(tmp_path / "first"))
    expected, expected_states = _train(_facto(tmp_path / "plain"))
    watched = tmp_path / "watched"
    config = _facto(watched)
    config.live.attempt_dir = _attempt(watched)
    config.live.socket, config.live.train_share = tmp_path / "live.sock", 0.1
    config.live.snapshots, config.live.snapshot_every, config.live.snapshot_resolution = "periodic", 6, 24
    seen: list[str] = []

    def look() -> None:
        while not config.live.socket.exists():
            time.sleep(0.01)
        browser = Browser(config.live.socket)
        for _ in range(2):
            browser.say("credit")
        rev = 1
        browser.look(rev, height=8)
        while (header := browser.read()[0])["type"] != "field.bye":
            seen.append(header["type"])
            if header["type"] == "field.frame":
                rev += 1
                browser.say("field.move")
                browser.look(rev, height=8)
            if header["type"] != "field.status":
                browser.say("credit")

    watcher = threading.Thread(target=look, daemon=True)
    watcher.start()
    weights, states = _train(config)
    watcher.join(60)
    assert not watcher.is_alive() and seen.count("field.frame") > 1 and "field.shape" in seen, (
        "the browser saw the training and was told that it ended"
    )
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

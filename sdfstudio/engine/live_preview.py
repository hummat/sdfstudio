# Copyright 2022-2026 The Nerfstudio Team. All rights reserved.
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

"""Renders the field that is being trained for mini-mesh's browser viewer.

A thread of its own holds the Unix socket and remembers what the browser asked for last. Only the training thread
renders, between two steps and within a time budget, and it leaves the model's mode, its samplers and the random
states as it found them. Commands come as one JSON object per line. Messages go out as a u32 length, a u32 length
of the JSON header, the header and the payload, all little-endian; mini-mesh's `viewer/protocol/schema.json`
describes both.
"""

from __future__ import annotations

import asyncio
import json
import math
import struct
import threading
import time
import zlib
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from rich.console import Console
from torch import Tensor

from sdfstudio.cameras.cameras import Cameras
from sdfstudio.model_components.ray_samplers import NeuSSampler, ProposalNetworkSampler
from sdfstudio.models.base_model import Model
from sdfstudio.utils import colormaps

CONSOLE = Console(width=120)

BURST = 0.2  # seconds of rendering that can be saved up
MIN_HEIGHT = 120  # below that a frame shows too little
MAX_HEIGHT = 1080
QUICK = 0.1  # seconds for the first frame of a new view while training is held
PASSES = 16  # of a refined still
DRAFT_SAMPLES = (32, 16)  # per ray of NeuS: evenly spread, and added near the surface
MAX_CREDITS = 2
MAX_OOMS = 3
JPEG_QUALITY = 85
OPENCV_TO_OPENGL = torch.tensor([1.0, -1.0, -1.0, 1.0])
# The model's output for each channel of the protocol.
OUTPUTS = {
    "rgb": "rgb",
    "depth": "depth",
    "normal": "normal_vis",
    "accumulation": "accumulation",
    "base_color": "diffuse",
    "roughness": "roughness",
    "metallic": "metallic",
}


class Budget:
    """Seconds that live work may take. They come in with the time that passes, training keeps TRAIN_SHARE of it;
    work that takes longer than what is left has to be made up for before the next."""

    def __init__(self, train_share: float) -> None:
        self.left = 0.0
        self._live_share = 1.0 - train_share
        self._since = time.monotonic()  # what came before is counted

    @contextmanager
    def spending(self) -> Iterator[None]:
        """Everything in here is live work, and the time since the last was training."""
        now = time.monotonic()
        self.left = min(BURST, self.left + self._live_share * (now - self._since))
        self._since = now
        try:
            yield
        finally:
            self.settle()

    def settle(self) -> None:
        """Take what was spent until now from what is left."""
        now = time.monotonic()
        self.left -= now - self._since
        self._since = now

    def forgive(self) -> None:
        """Do not count the time since the last call: training was held on purpose, which is not on the budget."""
        self._since = time.monotonic()


@dataclass(eq=False)
class Client:
    """A connected browser and what it asked for last."""

    writer: asyncio.StreamWriter
    camera: dict[str, Any] | None = None
    settings: dict[str, Any] = field(default_factory=lambda: {"rev": 0, "channel": "rgb", "depth": False})
    credits: int = 0
    hold_until: float = 0.0  # training waits until then
    wants_snapshot: bool = False

    @property
    def view(self) -> tuple[int, int] | None:
        """Tells one view from another."""
        return (self.camera["rev"], self.settings["rev"]) if self.camera else None


class Link:
    """The socket at PATH and its thread. One browser at a time: a new one replaces the last."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.client: Client | None = None
        self.changed = threading.Condition()
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="live-link", daemon=True)
        self._thread.start()
        path.unlink(missing_ok=True)
        started = asyncio.run_coroutine_threadsafe(asyncio.start_unix_server(self._serve, path), self._loop)
        try:
            self._server = started.result()
        except OSError:
            self._loop.call_soon_threadsafe(self._loop.stop)
            raise

    def send(self, client: Client, header: dict[str, Any], payload: bytes = b"") -> None:
        text = json.dumps({"v": 1, **header}).encode()
        size = struct.pack("<II", 4 + len(text) + len(payload), len(text))
        self._loop.call_soon_threadsafe(client.writer.write, size + text + payload)

    def close(self) -> None:
        async def shut() -> None:
            self._server.close()
            if client := self.client:
                await self._dismiss(client, "ended")
                try:
                    await asyncio.wait_for(client.writer.wait_closed(), 2)
                except (asyncio.TimeoutError, ConnectionError):
                    pass  # the browser left without reading the rest
                await asyncio.sleep(0)  # _serve ends

        asyncio.run_coroutine_threadsafe(shut(), self._loop).result()
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join()
        self.path.unlink(missing_ok=True)

    async def _dismiss(self, client: Client, reason: str) -> None:
        self.send(client, {"type": "field.bye", "reason": reason})
        await asyncio.sleep(0)  # until the message is handed to the transport, which closes after sending it
        client.writer.close()

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        client = Client(writer)
        with self.changed:
            last, self.client = self.client, client
            self.changed.notify_all()
        if last:
            await self._dismiss(last, "replaced")
        try:
            async for line in reader:
                command = json.loads(line)
                with self.changed:
                    _obey(client, command)
                    self.changed.notify_all()
        except (ConnectionError, ValueError, LookupError, TypeError) as error:
            CONSOLE.print(f"[bold yellow]The live preview lost its browser: {error}")
        finally:
            with self.changed:
                if self.client is client:
                    self.client = None
                self.changed.notify_all()
            writer.close()


def _obey(client: Client, command: dict[str, Any]) -> None:
    kind = command["type"]
    if kind == "field.camera":
        client.camera = command
    elif kind == "field.settings":
        client.settings = command
    elif kind == "field.pause":
        client.hold_until = time.monotonic() + command["ttl_s"]
    elif kind == "credit":
        client.credits = min(MAX_CREDITS, client.credits + 1)
    elif kind == "field.snapshot":
        client.wants_snapshot = True


@contextmanager
def undisturbed(model: Model) -> Iterator[None]:
    """Renders in evaluation mode, and afterwards MODEL and the random states are as before."""
    samplers = [module for module in model.modules() if isinstance(module, ProposalNetworkSampler)]
    since_update = [sampler._steps_since_update for sampler in samplers]
    training = model.training
    device = torch.device(model.device)
    with torch.random.fork_rng([device] if device.type == "cuda" else []), torch.no_grad():
        model.eval()
        try:
            yield
        finally:
            model.train(training)
            for sampler, steps in zip(samplers, since_update):
                sampler._steps_since_update = steps


@contextmanager
def _draft(model: Model) -> Iterator[None]:
    """Fewer samples per ray: a frame that is soon replaced had better come early."""
    sampler = getattr(model, "sampler", None)
    if not isinstance(sampler, NeuSSampler):
        yield
        return
    counts = sampler.num_samples, sampler.num_samples_importance
    sampler.num_samples, sampler.num_samples_importance = map(min, counts, DRAFT_SAMPLES)
    try:
        yield
    finally:
        sampler.num_samples, sampler.num_samples_importance = counts


class Preview:
    """Answers the browser at the socket PATH with renders of MODEL that BUDGET allows."""

    def __init__(self, path: Path, model: Model, budget: Budget, mixed_precision: bool = False) -> None:
        self.model = model
        self.budget = budget
        self._mixed_precision = mixed_precision
        with undisturbed(model):  # which outputs the model has depends on its options
            rays = _camera(_LOOK, 1, 1).to(model.device).generate_rays(0, keep_shape=True).flatten()
            outputs = model(rays)
        self.channels = [channel for channel, name in OUTPUTS.items() if name in outputs]
        self.link = Link(path)
        self._rate: float | None = None  # rays per second of a draft
        self._chunk = model.config.eval_num_rays_per_chunk
        self._max_height = MAX_HEIGHT
        self._ooms = 0
        self._problem: str | None = None
        self._shown: tuple[Client, tuple[int, int]] | None = None
        self._status: tuple[Any, ...] | None = None

    def after_step(self, step: int) -> None:
        """Render if someone looks and the budget allows it. Returns only when training may go on."""
        client = self.link.client
        if client is None:
            return
        self._tell(client, step, "training")
        held = client.hold_until > time.monotonic()
        height = 0 if held else self._height_in_budget(client)
        if self._problem is not None or not (held or height):
            return
        if torch.cuda.is_initialized():  # what training still computes does not count as rendering
            torch.cuda.synchronize()
        self.budget.settle()
        try:
            with undisturbed(self.model):
                if held:
                    self._hold(step)
                elif picture := self._render(client, height):
                    self._send(client, step, picture, passes=1)
        except Exception as error:  # a preview is not worth a training that ran for hours
            self._suspend(f"{type(error).__name__}: {error}")
        if held:
            self.budget.forgive()

    def close(self) -> None:
        self.link.close()

    def asked_for_snapshot(self) -> bool:
        """Whether the browser asked for a mesh since the last call."""
        client = self.link.client
        if client is None or not client.wants_snapshot:
            return False
        client.wants_snapshot = False
        return True

    def _tell(self, client: Client, step: int, state: str) -> None:
        """Send the status if CLIENT has not seen it yet."""
        status = (client, state, self._max_height, self._problem)
        if status != self._status:
            self._status = status
            message = {"type": "field.status", "step": step, "state": state}
            self.link.send(client, {**message, "max_height": self._max_height, "problem": self._problem})

    def _suspend(self, problem: str) -> None:
        self._problem = problem
        CONSOLE.print(f"[bold yellow]The live preview is off, training goes on: {problem}")

    def _height(self, client: Client, seconds: float | None) -> int:
        """The height of a frame of CLIENT's view that takes SECONDS (None: any time), within the limits."""
        assert client.camera is not None
        full = min(client.camera["height"], self._max_height)
        if seconds is None:
            return full
        if self._rate is None:
            return min(full, MIN_HEIGHT)
        aspect = client.camera["width"] / client.camera["height"]
        return max(1, min(full, int(math.sqrt(max(seconds, 0.0) * self._rate / aspect))))

    def _height_in_budget(self, client: Client) -> int:
        """The height of the frame that CLIENT gets now, 0 for none."""
        view = client.view
        if view is None or client.credits == 0 or self.budget.left <= 0:
            return 0
        # A new view is shown as soon as it can be; the same one again only shows the weights change.
        if self._shown == (client, view) and self.budget.left < BURST:
            return 0
        height = self._height(client, self.budget.left)
        least = min(MIN_HEIGHT, self._height(client, None))
        if height >= least:
            return height
        # No budget pays for the smallest frame: show it now and then, and make up for it afterwards.
        return least if self.budget.left == BURST else 0

    def _hold(self, step: int) -> None:
        """While the browser holds training, show its view larger and larger, then with more and more passes."""
        refined: Refined | None = None
        seconds = QUICK
        while self._problem is None:
            client = self.link.client
            if client is None or client.hold_until <= time.monotonic() or client.wants_snapshot:
                return
            self._tell(client, step, "paused")
            asked, credits = client.view, client.credits
            if asked is None:
                self._wait(client, asked, credits)
                continue
            if refined is None or refined.client is not client or refined.view != asked:
                refined, seconds = Refined(client, asked), QUICK
            height, full = self._height(client, seconds), self._height(client, None)
            if height < full:
                if credits == 0:
                    self._wait(client, asked, credits)
                elif picture := self._render(client, height, held=asked):
                    self._send(client, step, picture, passes=1)
                    seconds *= 4  # twice the height
                continue
            if refined.passes < PASSES:
                index = refined.passes  # the first pass is not shifted: halton(0) = 0
                shift = (_halton(index, 2), _halton(index, 3))
                picture = self._render(client, full, shift, held=asked)
                if picture is None:
                    refined = None
                    continue
                refined.add(picture)
            if refined.passes > refined.sent and client.credits > 0:
                self._send(client, step, refined.picture(), refined.passes)
                refined.sent = refined.passes
            elif refined.passes == PASSES:
                self._wait(client, asked, credits)

    def _wait(self, client: Client, view: tuple[int, int] | None, credits: int) -> None:
        """Until the browser asks for something else than VIEW, gives more than CREDITS or lets training go on."""
        with self.link.changed:
            if self.link.client is client and (client.view, client.credits) == (view, credits):
                self.link.changed.wait(max(0.0, client.hold_until - time.monotonic()))

    def _render(
        self,
        client: Client,
        height: int,
        shift: tuple[float, float] | None = None,
        held: tuple[int, int] | None = None,
    ) -> Picture | None:
        """CLIENT's view at HEIGHT: a draft or, with SHIFT, a pass of the refined still with its pixels moved by that.
        None when memory ran out or, with HELD, when the browser no longer holds training for that view."""
        settings, command = client.settings, client.camera
        assert command is not None
        channel = settings["channel"] if settings["channel"] in self.channels else "rgb"
        names = {OUTPUTS[channel], "accumulation", "depth"}
        start = time.monotonic()
        width = max(1, round(height * command["width"] / command["height"]))
        try:
            camera = _camera(command, height, width, shift or (0.0, 0.0)).to(self.model.device)
            rays = camera.generate_rays(0, keep_shape=True)
            chunks: dict[str, list[Tensor]] = {name: [] for name in names}
            precision = torch.autocast(torch.device(self.model.device).type, enabled=self._mixed_precision)
            with precision, _draft(self.model) if shift is None else nullcontext():
                for first in range(0, height * width, self._chunk):
                    if held and (
                        self.link.client is not client or client.view != held or client.hold_until <= time.monotonic()
                    ):
                        return None
                    outputs = self.model(rays.get_row_major_sliced_ray_bundle(first, first + self._chunk))
                    for name in names:
                        chunks[name].append(outputs[name].float().cpu())
        except torch.cuda.OutOfMemoryError:
            self._ooms += 1
            self._max_height //= 2
            self._chunk = max(1, self._chunk // 2)
            torch.cuda.empty_cache()
            if self._ooms >= MAX_OOMS:
                self._suspend("the GPU has too little memory left")
            return None
        images = {name: torch.cat(parts).view(height, width, -1) for name, parts in chunks.items()}
        seconds = time.monotonic() - start
        if shift is None:
            rate = height * width / seconds
            self._rate = rate if self._rate is None else 0.7 * self._rate + 0.3 * rate
        depth, seen = images["depth"], images["accumulation"]
        colour = images[OUTPUTS[channel]]
        if channel == "depth":
            hit = depth[seen > 0.5]
            near, far = (float(hit.min()), float(hit.max())) if len(hit) else (0.0, 1.0)
            colour = colormaps.apply_depth_colormap(depth, seen, near_plane=near, far_plane=far)
        view = (command["rev"], settings["rev"])
        return Picture(view, colour.clamp(0, 1), depth[..., 0], seen[..., 0], settings["depth"], seconds)

    def _send(self, client: Client, step: int, picture: Picture, passes: int) -> None:
        colour = (255 * picture.colour + 0.5).to(torch.uint8).numpy()
        colour = cv2.cvtColor(colour, cv2.COLOR_RGB2BGR) if colour.shape[-1] == 3 else colour[..., 0]
        still = passes == PASSES
        options = [] if still else [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
        payload = cv2.imencode(".png" if still else ".jpg", colour, options)[1].tobytes()
        header = {
            "type": "field.frame",
            "step": step,
            "cam_rev": picture.view[0],
            "settings_rev": picture.view[1],
            "w": colour.shape[1],
            "h": colour.shape[0],
            "passes": passes,
            "render_ms": round(1000 * picture.seconds, 1),
            "color": {"format": "png" if still else "jpeg", "offset": 0, "length": len(payload)},
            "depth": None,
        }
        if picture.with_depth:
            near, far, packed = _pack_depth(picture.depth.numpy(), picture.seen.numpy() > 0.5)
            header["depth"] = {"near": near, "far": far, "offset": len(payload), "length": len(packed)}
            payload += packed
        with self.link.changed:
            client.credits -= 1
        self._shown = (client, picture.view)
        self.link.send(client, header, payload)


@dataclass
class Picture:
    view: tuple[int, int]
    colour: Tensor  # [H, W, 1 or 3]
    depth: Tensor  # [H, W], along the camera's axis
    seen: Tensor  # [H, W], opacity
    with_depth: bool
    seconds: float


@dataclass
class Refined:
    """The mean of several passes over one view; the depth is the first pass's."""

    client: Client
    view: tuple[int, int]
    passes: int = 0
    sent: int = 0
    first: Picture | None = None
    total: Tensor | None = None
    seconds: float = 0.0

    def add(self, picture: Picture) -> None:
        self.first = self.first or picture
        self.total = picture.colour if self.total is None else self.total + picture.colour
        self.passes += 1
        self.seconds += picture.seconds

    def picture(self) -> Picture:
        assert self.first is not None and self.total is not None
        first = self.first
        mean = self.total / self.passes
        return Picture(first.view, mean, first.depth, first.seen, first.with_depth, self.seconds)


# A camera at the origin, to try the model with.
_LOOK = {"width": 1, "height": 1, "fx": 1.0, "fy": 1.0, "cx": 0.5, "cy": 0.5, "c2w": torch.eye(4).flatten().tolist()}


def _camera(command: dict[str, Any], height: int, width: int, shift: tuple[float, float] = (0.0, 0.0)) -> Cameras:
    """The camera of a `field.camera` COMMAND at another size, its pixel centres moved by SHIFT."""
    x, y = width / command["width"], height / command["height"]
    pose = torch.tensor(command["c2w"]).view(4, 4) * OPENCV_TO_OPENGL
    return Cameras(
        camera_to_worlds=pose[None, :3],
        fx=command["fx"] * x,
        fy=command["fy"] * y,
        cx=command["cx"] * x - shift[0],
        cy=command["cy"] * y - shift[1],
        width=width,
        height=height,
    )


def _pack_depth(depth: np.ndarray, seen: np.ndarray) -> tuple[float, float, bytes]:
    """The nearest and farthest DEPTH that is SEEN, and all as deflated u16 between them; 65535: not seen."""
    near, far = (float(depth[seen].min()), float(depth[seen].max())) if seen.any() else (0.0, 1.0)
    scaled = (depth - near) / max(far - near, 1e-9) * 65534
    values = np.where(seen, scaled.round().clip(0, 65534), 65535).astype("<u2")
    packer = zlib.compressobj(level=1, wbits=-15)
    return near, far, packer.compress(values.tobytes()) + packer.flush()


def _halton(index: int, base: int) -> float:
    """Evenly spread positions in [0, 1), which need no random numbers."""
    value, scale = 0.0, 1.0
    while index:
        scale /= base
        index, digit = divmod(index, base)
        value += digit * scale
    return value

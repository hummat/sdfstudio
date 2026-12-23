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

"""Shows the field that is being trained in mini-mesh's browser viewer.

The browser always has the latest coarse mesh of the surface (live_shape.py) and turns it by itself. Once its camera
rests it gets pictures of the field from there (live_picture.py), larger and larger up to the size of its view, and
from then on refreshed as the model changes. Everything is done in pieces of a few milliseconds between two training
steps, within a share of the time that the browser chooses, and none of it while no browser is connected.

A thread of its own holds the Unix socket and remembers what the browser asked for last, another one packs what is
sent. Only the training thread uses the model, and it leaves the model's weights and mode, its samplers and the random
states as it found them. Commands come as one JSON object per line. Messages go out as a u32 length, a u32 length of
the JSON header, the header and the payload, all little-endian; mini-mesh's `viewer/protocol/schema.json` describes
both.
"""

from __future__ import annotations

import asyncio
import json
import math
import struct
import threading
import time
import traceback
import zlib
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from rich.console import Console
from torch import Tensor

from sdfstudio.cameras.cameras import Cameras
from sdfstudio.cameras.rays import RayBundle
from sdfstudio.engine import live_picture, live_shape
from sdfstudio.engine.live_shape import Grid
from sdfstudio.model_components.ray_samplers import ProposalNetworkSampler
from sdfstudio.models.base_model import Model
from sdfstudio.models.base_surface_model import SurfaceModel
from sdfstudio.utils import colormaps

CONSOLE = Console(width=120)

BURST = 0.2  # seconds of work that can be saved up
DEBT = 1.0  # seconds of work that a view that just came to rest gets in advance
PIECE = 0.02  # seconds of work after which the browser is heard again
REFRESH = 1.0  # seconds between two meshes at least
RESOLUTION = 128  # SDF values along the longest side of the object's box
SAMPLES = 16  # of a ray, near the surface
FIRST = 0.03  # seconds for the first picture of a new view
MIN_HEIGHT = 120  # of a picture; below that it shows too little
MAX_HEIGHT = 2160
PASSES = 16  # of a picture while training is held
RECENT = 8  # passes that count while training goes on, as the model changes under them
MAX_CREDITS = 2
MAX_OOMS = 3
MAX_SHARE = 0.5
QUALITY = 90
OPENCV_TO_OPENGL = torch.tensor([1.0, -1.0, -1.0, 1.0])


class Budget:
    """Seconds that live work may take. They come in with the time that passes, training keeps TRAIN_SHARE of it;
    work that takes longer than what is left has to be made up for before the next. `gap` is how long training had the
    GPU before the last work."""

    def __init__(self, train_share: float) -> None:
        self.left = self.gap = 0.0
        self.share = 1.0 - train_share
        self._since = time.monotonic()  # what came before is counted

    @contextmanager
    def spending(self) -> Iterator[None]:
        """Everything in here is live work, and the time since the last was training."""
        now = time.monotonic()
        self.gap = now - self._since
        self.left = min(BURST, self.left + self.share * self.gap)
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
    moving: bool = False  # since the last camera
    share: float | None = None  # of the time, for live work; None: as the run was started
    settings: dict[str, Any] = field(default_factory=lambda: {"rev": 0, "channel": "rgb", "depth": False})
    credits: int = 0
    hold_until: float = 0.0  # training waits until then
    wants_snapshot: bool = False

    @property
    def view(self) -> tuple[int, int] | None:
        """Tells one view from another; None while there is none to make pictures of."""
        return (self.camera["rev"], self.settings["rev"]) if self.camera and not self.moving else None

    @property
    def shapes(self) -> bool:
        """Whether it draws the mesh itself. A browser that does not gets the pictures alone, on black."""
        return bool(self.settings.get("shapes"))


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
        client.camera, client.moving = command, False
    elif kind == "field.move":
        client.moving = True
    elif kind == "field.budget":
        client.share = min(MAX_SHARE, max(0.0, command["share"]))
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


class Frozen:
    """The weights of MODEL's field as they were at `step`: what is made over several steps shows one model."""

    def __init__(self, model: SurfaceModel) -> None:
        self.step = -1
        self._weights = model.get_param_groups()["fields"]
        self._copies = [weight.detach().clone() for weight in self._weights]

    def take(self, step: int) -> None:
        self.step = step
        with torch.no_grad():
            for copy, weight in zip(self._copies, self._weights):
                copy.copy_(weight)

    @contextmanager
    def used(self) -> Iterator[None]:
        """The model has these weights, and afterwards the trained ones again."""
        trained = [weight.data for weight in self._weights]
        for weight, copy in zip(self._weights, self._copies):
            weight.data = copy
        try:
            yield
        finally:
            for weight, data in zip(self._weights, trained):
                weight.data = data


@dataclass
class Shape:
    """The surface at the step of the frozen weights."""

    grid: Grid
    made: float  # when
    sent: bool = False  # a browser may ask for meshes only after the first look
    moved: float = math.inf  # how far the surface went since the one before, on average


@dataclass
class Picture:
    """VIEW of CLIENT, at first small, then as large as the browser shows it, then as the mean of several passes."""

    client: Client
    view: tuple[int, int]
    height: int
    width: int
    passes: int = 0  # in `mean`
    step: int = -1  # of the model in the last pass
    mean: dict[str, Tensor] = field(default_factory=dict)  # by channel [H * W, 1 or 3], times opacity
    seconds: float = 0.0
    todo: Pass | None = None


@dataclass
class Pass:
    """One look at every pixel, in pieces. `places` [M, S, 2] belong to the pixels `hit` [M] that see the object."""

    rays: RayBundle
    hit: Tensor
    places: Tensor
    done: int = 0
    pieces: list[dict[str, Tensor]] = field(default_factory=list)


class Preview:
    """Shows MODEL to the browser at the socket PATH as far as BUDGET allows."""

    def __init__(self, path: Path, model: SurfaceModel, budget: Budget, mixed_precision: bool = False) -> None:
        self.model = model
        self.budget = budget
        self._share = budget.share
        self._mixed_precision = mixed_precision
        with undisturbed(model):  # which channels the model has depends on its options
            channels = live_shape.channels(model)
        self.channels = ["rgb", "depth", *(name for name in channels if name != "rgb"), "accumulation"]
        self.link = Link(path)
        self._packer = ThreadPoolExecutor(1, thread_name_prefix="live-pack")
        self._rate = 1e6  # samples per second
        self._cover = 1.0  # share of the pixels that see the object
        self._max_height = MAX_HEIGHT
        self._ooms = 0
        self._problem: str | None = None
        self._status: tuple[Any, ...] | None = None
        self._forget(None)

    def after_step(self, step: int) -> None:
        """Do what the browser waits for and the budget allows. Returns only when training may go on."""
        client = self.link.client
        if client is not self._client:
            self._forget(client)
        self.budget.share = self._share if client is None or client.share is None else client.share
        if client is None:
            return
        self._tell(client, step, "training")
        held = client.hold_until > time.monotonic()
        if self._problem is not None or not (held or self._allowed(client)):
            return
        if torch.cuda.is_initialized():  # what training still computes does not count as live work
            torch.cuda.synchronize()
        self.budget.settle()
        try:
            if held:
                self._hold(step)
            else:
                # A view that waits may take turns with the training, the rest only what is left.
                end = time.monotonic() + max(PIECE, self.budget.gap)
                while self._allowed(client) and time.monotonic() < end and self._advance(client, step):
                    self.budget.settle()
        except Exception as error:  # a preview is not worth a training that ran for hours
            traceback.print_exc()
            self._suspend(f"{type(error).__name__}: {error}")
        if held:
            self.budget.forgive()

    def close(self) -> None:
        self._packer.shutdown()
        self.link.close()

    def asked_for_snapshot(self) -> bool:
        """Whether the browser asked for a mesh since the last call."""
        client = self.link.client
        if client is None or not client.wants_snapshot:
            return False
        client.wants_snapshot = False
        return True

    def _forget(self, client: Client | None) -> None:
        """Start anew for CLIENT; without one nothing is kept."""
        self._client = client
        self._frozen: Frozen | None = None
        self._shape: Shape | None = None
        self._picture: Picture | None = None

    def _tell(self, client: Client, step: int, state: str) -> None:
        """Send the status if CLIENT has not seen it yet."""
        status = (client, state, self._max_height, self._problem, self.budget.share)
        if status != self._status:
            self._status = status
            message = {"type": "field.status", "step": step, "state": state, "shapes": True, "share": self.budget.share}
            self.link.send(client, {**message, "max_height": self._max_height, "problem": self._problem})

    def _suspend(self, problem: str) -> None:
        self._problem = problem
        CONSOLE.print(f"[bold yellow]The live preview is off, training goes on: {problem}")

    # ---- what to do next ----

    def _allowed(self, client: Client) -> bool:
        """Whether the budget has time for CLIENT now: a view without a sharp picture is served on credit."""
        if self.budget.share <= 0:
            return False
        view, picture = client.view, self._picture
        sharp = view is None or (picture is not None and picture.view == view and self._full(picture))
        return self.budget.left > (0.0 if sharp and self._shape else -DEBT)

    def _full(self, picture: Picture) -> bool:
        return picture.passes > 0 and picture.height == self._full_height(picture.client)

    def _full_height(self, client: Client) -> int:
        assert client.camera is not None
        return min(client.camera["height"], self._max_height)

    def _advance(self, client: Client, step: int, held: bool = False) -> bool:
        """Do the next piece of work for CLIENT; False when there is none."""
        view, picture = client.view, self._picture
        if picture is not None and picture.view != view:
            picture = self._picture = None  # the browser no longer shows it
        try:
            missing = self._shape is None or (client.shapes and not self._shape.sent)
            if missing or (step > self._frozen.step and self._outdated(self._shape, picture)):
                return self._look(client, step)
            if view is None:
                return False
            if picture is None:
                picture = self._picture = self._begin(client, view)
            elif self._full(picture) and picture.todo is None and picture.step == self._frozen.step and not held:
                return False
            if picture.passes >= PASSES and held:
                return False
            return self._draw(picture)
        except torch.cuda.OutOfMemoryError:
            self._ooms += 1
            self._max_height //= 2
            self._picture = None
            torch.cuda.empty_cache()
            if self._ooms >= MAX_OOMS:
                self._suspend("the GPU has too little memory left")
            return False

    def _outdated(self, shape: Shape, picture: Picture | None) -> bool:
        """Whether the model is to be looked at anew: not before the picture shows it as it was last time, and less
        often once it hardly changes."""
        if picture is not None and (picture.step < self._frozen.step or not self._full(picture)):
            return False
        calm = shape.moved < 0.02 * shape.grid.spacing
        return time.monotonic() - shape.made >= REFRESH * (3 if calm else 1)

    def _hold(self, step: int) -> None:
        """While the browser holds training, do all there is to do for its view."""
        while self._problem is None:
            client = self.link.client
            if client is None or client.hold_until <= time.monotonic() or client.wants_snapshot:
                return
            if client is not self._client:
                self._forget(client)
            self._tell(client, step, "paused")
            asked, credits = client.view, client.credits
            if not self._advance(client, step, held=True):
                self._wait(client, asked, credits)

    def _wait(self, client: Client, view: tuple[int, int] | None, credits: int) -> None:
        """Until the browser asks for something else than VIEW, gives more than CREDITS or lets training go on."""
        with self.link.changed:
            if self.link.client is client and (client.view, client.credits) == (view, credits):
                self.link.changed.wait(max(0.0, client.hold_until - time.monotonic()))

    # ---- the work ----

    @contextmanager
    def _rendering(self) -> Iterator[None]:
        """The model as it is shown."""
        assert self._frozen is not None
        precision = torch.autocast(torch.device(self.model.device).type, enabled=self._mixed_precision)
        with undisturbed(self.model), self._frozen.used(), precision:
            yield

    def _look(self, client: Client, step: int) -> bool:
        """Freeze the model at STEP and send its surface."""
        if client.shapes and client.credits == 0:
            return False
        self._frozen = self._frozen or Frozen(self.model)
        self._frozen.take(step)
        last = self._shape if self._shape is not None and self._shape.sent else None
        with self._rendering():
            grid = live_shape.evaluate(self.model, RESOLUTION)
            self._shape = Shape(grid, time.monotonic(), sent=client.shapes)
            if not client.shapes:
                return True
            place = client.camera["c2w"][3:12:4] if client.camera else _SOMEWHERE
            eye = torch.tensor(place, device=self.model.device, dtype=torch.float32)
            mesh = live_shape.surface(self.model, grid, eye, last.grid if last else None)
        if mesh is None:
            return True
        if last is not None:
            self._shape.moved = mesh.moved
        head, parts = mesh.pack()
        self._post(client, {"type": "field.shape", "step": step, **head}, parts)
        return True

    def _begin(self, client: Client, view: tuple[int, int]) -> Picture:
        """A first picture of VIEW, as large as FIRST seconds allow."""
        assert client.camera is not None
        aspect, full = client.camera["width"] / client.camera["height"], self._full_height(client)
        height = int(math.sqrt(FIRST * self._rate / SAMPLES / self._cover / aspect))
        height = min(full, max(MIN_HEIGHT, height))
        return Picture(client, view, height, max(1, round(height * aspect)))

    def _draw(self, picture: Picture) -> bool:
        """Render a piece of PICTURE, and send it after its last piece."""
        assert self._shape is not None and self._frozen is not None
        client = picture.client
        start = time.monotonic()
        if picture.todo is None:
            if client.credits == 0:
                return False
            full = self._full_height(client)
            if picture.passes and picture.height < full:  # twice as large, unless that is nearly all
                height = 2 * picture.height if 3 * picture.height < full else full
                width = max(1, round(height * client.camera["width"] / client.camera["height"]))
                picture = self._picture = Picture(client, picture.view, height, width)
            with self._rendering():
                picture.todo = self._aim(picture)
        else:
            part = picture.todo
            count = max(256, int(PIECE * self._rate / SAMPLES))
            of = slice(part.done, part.done + count)
            with self._rendering():
                part.pieces.append(live_picture.render(self.model, part.rays[part.hit[of]], part.places[of]))
            part.done += count
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
            samples = SAMPLES * len(part.hit[of])
            if samples:
                self._rate = 0.7 * self._rate + 0.3 * samples / (time.monotonic() - start)
        if picture.todo.done >= len(picture.todo.hit):
            self._finish(picture)
        picture.seconds += time.monotonic() - start
        return True

    def _aim(self, picture: Picture) -> Pass:
        """The next pass of PICTURE: its rays, moved by a part of a pixel, and where along them to sample."""
        assert self._shape is not None
        index = picture.passes  # the first pass is not shifted: halton(0) = 0
        shift = (_halton(index % PASSES, 2), _halton(index % PASSES, 3))
        camera = _camera(picture.client.camera, picture.height, picture.width, shift).to(self.model.device)
        rays = camera.generate_rays(0, keep_shape=True).flatten()
        hits, places = [], []
        for first in range(0, len(rays), RAYS):
            hit, place = live_picture.aim(self.model, self._shape.grid, rays[first : first + RAYS], SAMPLES)
            hits.append(hit + first)
            places.append(place)
        part = Pass(rays, torch.cat(hits), torch.cat(places))
        self._cover = max(0.02, len(part.hit) / len(rays))
        return part

    def _finish(self, picture: Picture) -> None:
        """Blend the pass that is done into PICTURE and send it."""
        assert picture.todo is not None and self._shape is not None and self._frozen is not None
        part, picture.todo = picture.todo, None
        pixels = picture.height * picture.width
        if self._moved(picture) > 0.5:
            picture.passes = 0
        picture.passes += 1
        picture.step = self._frozen.step
        weight = 1 / min(picture.passes, PASSES if picture.client.hold_until > time.monotonic() else RECENT)
        for name in part.pieces[0] if part.pieces else picture.mean:
            values = torch.cat([piece[name] for piece in part.pieces]) if part.pieces else None
            channels = values.shape[-1] if values is not None else picture.mean[name].shape[-1]
            whole = torch.zeros(pixels, channels, device=part.hit.device)
            if values is not None:
                whole[part.hit] = values
            if name == "depth":  # along the camera's axis
                whole = whole / part.rays.directions_norm
            picture.mean[name] = whole if picture.passes == 1 else torch.lerp(picture.mean[name], whole, weight)
        self._send(picture)

    def _moved(self, picture: Picture) -> float:
        """How many pixels the surface went since PICTURE's last pass, about."""
        assert self._shape is not None
        if picture.step == self._frozen.step or picture.passes == 0:
            return 0.0
        camera = picture.client.camera
        distance = math.sqrt(sum(v * v for v in camera["c2w"][3:12:4]))
        return self._shape.moved * camera["fy"] * picture.height / camera["height"] / max(distance, 1e-6)

    # ---- sending ----

    def _post(self, client: Client, header: dict[str, Any], work: Callable[[], tuple[dict[str, Any], bytes]]) -> None:
        """Send HEADER with what WORK, done by the packing thread, adds to it."""
        with self.link.changed:
            client.credits -= 1

        def pack() -> None:
            more, payload = work()
            self.link.send(client, {**header, **more}, payload)

        self._packer.submit(pack)

    def _send(self, picture: Picture) -> None:
        client, size = picture.client, (picture.height, picture.width)
        if not picture.mean:  # nothing of the object is in view
            picture.mean = {name: torch.zeros(size[0] * size[1], 1 if name in _FLAT else 3) for name in self.channels}
        images = {name: values.view(*size, -1) for name, values in picture.mean.items()}
        seen = images["accumulation"]
        depth = (images.pop("depth") / seen.clamp_min(1e-6))[..., 0]
        header = {
            "type": "field.frame",
            "step": self._frozen.step,
            "cam_rev": picture.view[0],
            "settings_rev": picture.view[1],
            "w": size[1],
            "h": size[0],
            "passes": picture.passes,
            "render_ms": round(1000 * picture.seconds, 1),
        }
        picture.seconds = 0.0
        if not client.shapes:
            channel = client.settings["channel"] if client.settings["channel"] in self.channels else "rgb"
            colour = seen if channel == "accumulation" else depth if channel == "depth" else images[channel]
            if channel == "depth":
                hit = depth[seen[..., 0] > 0.5]
                near, far = (float(hit.min()), float(hit.max())) if len(hit) else (0.0, 1.0)
                colour = colormaps.apply_depth_colormap(depth[..., None], seen, near_plane=near, far_plane=far)
            layers = {channel: _bytes(colour)}
        else:
            layers = {"rgb": _bytes(torch.cat([images["rgb"] / seen.clamp_min(1e-6), seen], dim=-1))}
            layers |= {name: _bytes(images[name]) for name in ("normal", "base_color") if name in images}
            if "roughness" in images:  # one picture for both
                both = [images["roughness"], images["metallic"] if "metallic" in images else 0 * seen, 0 * seen]
                layers["material"] = _bytes(torch.cat(both, dim=-1))
        wants_depth = client.shapes or client.settings["depth"]
        z = (depth.cpu().numpy(), seen[..., 0].cpu().numpy() > 0.5) if wants_depth else None
        self._post(client, header, lambda: _encode(layers, z, "webp" if client.shapes else "jpeg"))


RAYS = 1 << 16  # looked up in the grid at once
_SOMEWHERE = [2.0, -2.0, 1.0]  # where the mesh is seen from before the browser says
_FLAT = ("accumulation", "depth", "roughness", "metallic")


def _bytes(image: Tensor) -> np.ndarray:
    return (255 * image.clamp(0, 1) + 0.5).to(torch.uint8).cpu().numpy()


def _encode(
    layers: dict[str, np.ndarray], z: tuple[np.ndarray, np.ndarray] | None, kind: str
) -> tuple[dict[str, Any], bytes]:
    """The LAYERS, the first of which is the picture itself, as images of KIND, and the depth: header and payload."""
    payload, places = b"", []
    for name, image in layers.items():
        order = {1: None, 3: cv2.COLOR_RGB2BGR, 4: cv2.COLOR_RGBA2BGRA}[image.shape[-1]]
        image = image[..., 0] if order is None else cv2.cvtColor(image, order)
        quality = cv2.IMWRITE_WEBP_QUALITY if kind == "webp" else cv2.IMWRITE_JPEG_QUALITY
        data = cv2.imencode(f".{kind}", image, [quality, QUALITY])[1].tobytes()
        places.append({"name": name, "format": kind, "offset": len(payload), "length": len(data)})
        payload += data
    colour, *more = places
    header: dict[str, Any] = {"color": {k: v for k, v in colour.items() if k != "name"}, "layers": more, "depth": None}
    if z is not None:
        near, far, packed = _pack_depth(*z)
        header["depth"] = {"near": near, "far": far, "offset": len(payload), "length": len(packed)}
        payload += packed
    return header, payload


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

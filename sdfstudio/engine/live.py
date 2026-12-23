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

"""Reports a training to mini-mesh's browser viewer while it runs.

The viewer gives each attempt at a run a directory `<dataset>/.mini-mesh/runs/<run>/attempts/<n>`. This process
appends one JSON record per line to a file of its own in the attempt's `producers`: what is being trained, the
scalars, the checkpoints and the evaluation images. mini-mesh's `viewer/protocol/producer.schema.json` describes
the records.

Reporting only reads what the trainer already logs, and the preview (live_preview.py) puts back what it changes, so
the training is the same with and without them. When a
record cannot be written, reporting stops and the training goes on.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Union

from PIL import Image
from rich.console import Console
from torch import Tensor

from sdfstudio.engine.live_preview import Budget, Preview
from sdfstudio.engine.live_snapshots import Snapshots
from sdfstudio.models.base_surface_model import SurfaceModel
from sdfstudio.models.neus import NeuSModel
from sdfstudio.models.volsdf import VolSDFModel
from sdfstudio.utils import writer

if TYPE_CHECKING:
    from sdfstudio.configs.base_config import LiveConfig
    from sdfstudio.engine.trainer import Trainer

CONSOLE = Console(width=120)

SCALAR_INTERVAL = 0.5  # seconds
JPEG_QUALITY = 90


class Producer:
    """The records of this process in the attempt directory ATTEMPT. Any thread may add one."""

    def __init__(self, attempt: Path) -> None:
        self.attempt = attempt.resolve()
        self.dataset = self.attempt.parents[4]
        self._path = self.attempt / "producers" / f"live.{os.getpid()}.jsonl"
        self._count = 0
        self._failed = False
        self._lock = threading.Lock()

    def put(self, kind: str, data: dict[str, Any]) -> None:
        with self._lock:
            if self._failed:
                return
            self._count += 1
            record = {"pv": 1, "producer": "live", "pseq": self._count, "t": int(time.time() * 1000)}
            try:
                with self._path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps({**record, "type": kind, "data": data}) + "\n")
            except OSError as error:
                self.fail(error)

    def fail(self, error: Exception) -> None:
        """Stop reporting: the training matters more."""
        self._failed = True
        CONSOLE.print(f"[bold yellow]The viewer gets no more news of this training: {error}")

    def relative(self, path: Path) -> str:
        """PATH as the viewer names it; ValueError when it lies outside the dataset."""
        return str(path.resolve().relative_to(self.dataset))


class LiveHook(writer.Writer):
    """What the trainer calls, and the event writer that sees everything it logs."""

    def __init__(self, config: LiveConfig, attempt: Path) -> None:
        self.config = config
        self.producer = Producer(attempt)
        self.budget = Budget(config.train_share)
        self.preview: Preview | None = None
        self.snapshots: Snapshots | None = None
        self._steps = 0
        self._scalars: dict[str, tuple[int, Any]] = {}
        self._reported = 0.0
        self._images: dict[int, dict[str, Tensor]] = defaultdict(dict)
        self._checkpoints: set[int] = set()
        self._encoder = ThreadPoolExecutor(1, thread_name_prefix="live-images")

    def start(self, trainer: Trainer) -> None:
        """Say what is being trained."""
        self._steps = trainer.config.trainer.max_num_iterations
        self._checkpoints = _checkpoints(trainer.checkpoint_dir)
        dataset = trainer.pipeline.datamanager.train_dataset
        metadata = getattr(dataset, "metadata", {})
        try:
            run = self.producer.relative(trainer.base_dir)
        except ValueError as error:
            self.producer.fail(error)
            return
        model = trainer.pipeline.model
        if self.config.socket is not None and (
            trainer.world_size > 1 or not isinstance(model, (NeuSModel, VolSDFModel))
        ):
            CONSOLE.print("[bold yellow]No live preview: it needs a NeuS or VolSDF model and one GPU")
        elif self.config.socket is not None:
            try:
                self.preview = Preview(self.config.socket, model, self.budget, trainer.mixed_precision)
            except OSError as error:
                CONSOLE.print(f"[bold yellow]No live preview: {error}")
        if self.config.snapshots != "off":
            self._start_snapshots(trainer)
        offer = {
            "run": run,
            "start_step": trainer._start_step,
            "steps": self._steps,
            "train_share": self.config.train_share if self.preview or self.snapshots else 1.0,
            "channels": self.preview.channels if self.preview else [],
            "snapshots": self.config.snapshots if self.snapshots else "off",
            "snapshot_every": self.config.snapshot_every if self.snapshots else 0,
        }
        if "transform" in metadata:
            offer["transform"] = metadata["transform"][:3].tolist()
            offer["scale_factor"] = float(metadata["scale_factor"])
        self.producer.put("train.config", offer)

    def _start_snapshots(self, trainer: Trainer) -> None:
        model = trainer.pipeline.model
        if trainer.world_size > 1 or not isinstance(model, SurfaceModel):
            CONSOLE.print("[bold yellow]No mesh snapshots: they need an SDF model and one GPU")
            return

        def made(step: int, place: int, path: Path) -> None:
            meta = {"stage": "train", "step": step}
            files = [self.producer.relative(path)]
            offer = {"role": "mesh_snapshot", "files": files, "key": f"snapshot/{place}", "meta": meta}
            self.producer.put("artifact", offer)

        def skipped(step: int, reason: str) -> None:
            self.producer.put("snapshot.skipped", {"step": step, "reason": reason})

        folder = self.producer.attempt / "artifacts" / "snapshots"
        every = self.config.snapshot_every if self.config.snapshots == "periodic" else 0
        self.snapshots = Snapshots(model, folder, self.budget, every, self.config.snapshot_resolution, made, skipped)

    # ---- the event writer ----

    def write_scalar(self, name: str, scalar: Union[float, Tensor], step: int) -> None:
        self._scalars[name] = (step, scalar.detach() if isinstance(scalar, Tensor) else scalar)

    def write_scalar_dict(self, name: str, scalar_dict: dict[str, Any], step: int) -> None:
        for key, scalar in scalar_dict.items():
            self.write_scalar(f"{name}/{key}", scalar, step)

    def write_image(self, name: str, image: Tensor, step: int) -> None:
        self._images[step][name.rsplit("/", 1)[-1]] = image

    def write_config(self, name: str, config_dict: dict[str, Any], step: int) -> None:
        """The viewer reads the run's config.yml."""

    # ---- called by the trainer ----

    def after_step(self, step: int) -> None:
        """Report what was logged up to STEP: scalars in intervals, images at once. Then use what is left of the
        budget for snapshots and the preview."""
        with self.budget.spending():
            for of_step, images in self._images.items():
                self._encoder.submit(self._report_images, of_step, images)
            self._images.clear()
            if time.monotonic() - self._reported >= SCALAR_INTERVAL:
                self._report_scalars(step)
            if self.snapshots:
                asked = self.preview is not None and self.preview.asked_for_snapshot()
                self.snapshots.after_step(step, asked)
            # A snapshot that waits comes first: the frames of a moving camera would use up the budget.
            if self.preview and not (self.snapshots and self.snapshots.due is not None):
                self.preview.after_step(step)

    def after_checkpoint(self, directory: Path) -> None:
        """Report the checkpoints that DIRECTORY gained and lost."""
        with self.budget.spending():
            found = _checkpoints(directory)
            for step in sorted(self._checkpoints ^ found):
                self.producer.put("checkpoint", {"step": step, "present": step in found})
            self._checkpoints = found

    def close(self, step: int) -> None:
        """Training ended with STEP."""
        if self.preview:
            self.preview.close()
        if self.snapshots:
            self.snapshots.close()
        self._report_scalars(step)
        self._encoder.shutdown()

    def _report_scalars(self, step: int) -> None:
        self._reported = time.monotonic()
        by_step: dict[int, dict[str, float | None]] = defaultdict(dict)
        for name, (of_step, scalar) in self._scalars.items():
            value = float(scalar)
            by_step[of_step][name] = value if math.isfinite(value) else None
        self._scalars.clear()
        for of_step in sorted(by_step):
            self.producer.put("scalars", {"step": of_step, "values": by_step[of_step]})
        progress = {"stage": "train", "task": "Training", "done": step + 1, "total": self._steps, "unit": "steps"}
        self.producer.put("progress", progress)

    def _report_images(self, step: int, images: dict[str, Tensor]) -> None:
        folder = self.producer.attempt / "artifacts" / "eval" / f"{step:06d}"
        files = []
        try:
            folder.mkdir(parents=True, exist_ok=True)
            for name, image in images.items():
                path = folder / f"{name}.jpg"
                Image.fromarray(writer.to8b(image).squeeze(-1).numpy()).save(path, quality=JPEG_QUALITY)
                files.append(self.producer.relative(path))
        except (OSError, TypeError, ValueError) as error:
            CONSOLE.print(f"[bold yellow]The viewer does not get the evaluation images of step {step}: {error}")
            return
        meta = {"stage": "train", "step": step}
        self.producer.put("artifact", {"role": "eval_image", "files": files, "key": f"eval/{step}", "meta": meta})


def _checkpoints(directory: Path) -> set[int]:
    """The steps of the checkpoints in DIRECTORY."""
    names = [path.stem.removeprefix("step-") for path in directory.glob("step-*.ckpt")]
    return {int(name) for name in names if name.isdecimal()}

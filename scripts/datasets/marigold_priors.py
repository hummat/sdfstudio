# /// script
# requires-python = ">=3.10"
# dependencies = ["diffusers>=0.43", "transformers", "accelerate", "torch", "numpy", "pillow"]
# ///
"""Marigold priors for every image of a nerfstudio-format data dir, written where the nerfstudio
dataparser reads them.

    uv run scripts/datasets/marigold_priors.py normals|iid DATA_DIR [DATA_DIR ...] [--device cuda|cpu]

The images must be RGBA with the object mask in alpha (as mini-mesh's `process --mask` writes them).
Each image is cropped to a square around its mask plus MARGIN on every side, predicted with a fixed
seed, and pasted into a full-frame map that is 0 outside the crop. Frames whose file exists are
skipped, and transforms.json is replaced once per dir, so a hard-linked copy of a data dir never
edits its source.

normals: Marigold normals (ensemble of ENSEMBLE) to <data>/normals/<image stem>.npz with float16
`normal` (H, W, 3; x right, y up, z towards the camera) and `confidence` (H, W): the mask eroded by
2 px times clip(1 - uncertainty / U_MAX, 0, 1), where the uncertainty is the ensemble's mean angle to
its mean normal divided by pi. Sets `normal_path` per frame; train with
`--pipeline.model.mono-normal-loss-mult`.

iid: Marigold-IID appearance to <data>/iid/<image stem>.npz with float16 `albedo` (H, W, 3; sRGB in
[0, 1] as the model predicts it), `roughness` and `metallic` (H, W; in [0, 1]) and `valid` (H, W; the
mask eroded by 2 px inside the crop). Sets `iid_path` per frame; train with
`--pipeline.model.iid-{albedo,roughness,metallic}-loss-mult`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image, ImageFilter

MARGIN = 0.15  # share of the mask box's longer side
ENSEMBLE = 3
U_MAX = 0.1  # uncertainty with zero confidence: a mean deviation of 18 degrees


def crop_box(alpha: np.ndarray) -> tuple[int, int, int, int]:
    """Square box (x0, y0, x1, y1) around the mask, MARGIN wider on every side, clipped to the image."""
    ys, xs = np.nonzero(alpha > 127)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    half = max(ys.max() - ys.min(), xs.max() - xs.min()) * (0.5 + MARGIN)
    h, w = alpha.shape
    return max(int(cx - half), 0), max(int(cy - half), 0), min(int(cx + half) + 1, w), min(int(cy + half) + 1, h)


def eroded(alpha: np.ndarray) -> np.ndarray:
    """The mask shrunk by 2 px, so prior pixels on the silhouette's mixed edge get no weight."""
    return np.asarray(Image.fromarray(alpha).filter(ImageFilter.MinFilter(5))) > 127


def normals(device: str) -> Callable[[Image.Image, torch.Generator], dict[str, np.ndarray]]:
    from diffusers import MarigoldNormalsPipeline

    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = MarigoldNormalsPipeline.from_pretrained(
        "prs-eth/marigold-normals-v1-1", variant="fp16", torch_dtype=dtype
    ).to(device)
    pipe.set_progress_bar_config(disable=True)

    def predict(crop: Image.Image, generator: torch.Generator) -> dict[str, np.ndarray]:
        out = pipe(crop, ensemble_size=ENSEMBLE, output_uncertainty=True, generator=generator)
        return {"normal": out.prediction[0], "confidence": np.clip(1 - out.uncertainty[0, ..., 0] / U_MAX, 0, 1)}

    return predict


def iid(device: str) -> Callable[[Image.Image, torch.Generator], dict[str, np.ndarray]]:
    from diffusers import MarigoldIntrinsicsPipeline

    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = MarigoldIntrinsicsPipeline.from_pretrained(
        "prs-eth/marigold-iid-appearance-v1-1", variant="fp16", torch_dtype=dtype
    ).to(device)
    pipe.set_progress_bar_config(disable=True)

    def predict(crop: Image.Image, generator: torch.Generator) -> dict[str, np.ndarray]:
        # (2, h, w, 3): [0] albedo, [1] material with roughness in R and metallicity in G
        albedo, material = pipe(crop, generator=generator).prediction.clip(0, 1)
        valid = np.ones(albedo.shape[:2], np.float16)
        return {"albedo": albedo, "roughness": material[..., 0], "metallic": material[..., 1], "valid": valid}

    return predict


# name: (transforms.json key, predictor factory); the maps `confidence` and `valid` get the eroded mask
PRIORS = {"normals": ("normal_path", normals), "iid": ("iid_path", iid)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prior", choices=sorted(PRIORS))
    parser.add_argument("data", type=Path, nargs="+", help="data dirs with transforms.json and RGBA images")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()

    key, factory = PRIORS[args.prior]
    predict = factory(args.device)
    for data in args.data:
        meta = json.loads((data / "transforms.json").read_text())
        (data / args.prior).mkdir(exist_ok=True)
        t0 = time.perf_counter()
        for frame in meta["frames"]:
            rel = f"{args.prior}/{Path(frame['file_path']).stem}.npz"
            if not (data / rel).exists():
                rgba = np.asarray(Image.open(data / frame["file_path"]).convert("RGBA"))
                alpha = rgba[..., 3]
                x0, y0, x1, y1 = crop_box(alpha)
                maps = predict(Image.fromarray(rgba[y0:y1, x0:x1, :3]), torch.Generator(args.device).manual_seed(0))
                full = {}
                for name, crop in maps.items():
                    full[name] = np.zeros((*alpha.shape, *crop.shape[2:]), np.float16)
                    full[name][y0:y1, x0:x1] = crop
                for name in full.keys() & {"confidence", "valid"}:
                    full[name] *= eroded(alpha)
                np.savez(data / rel, **full)
            frame[key] = rel
        tmp = data / "transforms.json.tmp"
        tmp.write_text(json.dumps(meta, indent=2))
        os.replace(tmp, data / "transforms.json")
        print(f"{data}: {len(meta['frames'])} frames, {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

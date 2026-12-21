# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "diffusers>=0.43",
#     "transformers",
#     "accelerate",
#     "torch>=2.4",
#     "torchvision",
#     "numpy>=2",
#     "pillow",
#     "moge @ git+https://github.com/microsoft/MoGe.git@7ff472ddecc2f05fa2efc5396337b3e0de5f7247",
#     "mmengine",
#     "timm",
# ]
# ///
"""Monocular priors for every image of a nerfstudio-format data dir, written where the nerfstudio
dataparser reads them.

    uv run scripts/datasets/mono_priors.py normals DATA_DIR [DATA_DIR ...] [--model moge3|metric3d|marigold]
    uv run scripts/datasets/mono_priors.py iid DATA_DIR [DATA_DIR ...]

The images must be RGBA with the object mask in alpha (as mini-mesh's `process --mask` writes them).
Each image is cropped to a square around its mask plus MARGIN on every side, predicted, and pasted
into a full-frame map that is 0 outside the crop. Frames whose file exists are skipped, and
transforms.json is replaced once per dir, so a hard-linked copy of a data dir never edits its source.

normals: normals to <data>/normals-<model>/<image stem>.npz with float16 `normal` (H, W, 3; x right,
y up, z towards the camera) and `confidence` (H, W), which is 0 off the mask eroded by 2 px and where
the model gives no normal. Sets `normal_path` per frame; train with
`--pipeline.model.mono-normal-loss-mult` (see docs/sdfstudio-methods.md for the weight per model).
- moge3: MoGe-3 ViT-g normals (focal length from transforms.json) with Metric3D's confidence, so it
  writes the metric3d priors first and reads their confidence. The two models do not fit a 12 GB GPU
  together, so they run one after the other.
- metric3d: Metric3D v2 ViT-giant2 normals, confidence kappa / (kappa + 10) from the concentration
  its normal head predicts.
- marigold: Marigold normals (ensemble of ENSEMBLE), confidence clip(1 - uncertainty / U_MAX, 0, 1),
  where the uncertainty is the ensemble's mean angle to its mean normal divided by pi.

iid: Marigold-IID appearance to <data>/iid/<image stem>.npz with float16 `albedo` (H, W, 3; sRGB in
[0, 1] as the model predicts it), `roughness` and `metallic` (H, W; in [0, 1]) and `valid` (H, W; the
mask eroded by 2 px inside the crop). Sets `iid_path` per frame; train with
`--pipeline.model.iid-{albedo,roughness,metallic}-loss-mult`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image, ImageFilter

MARGIN = 0.15  # share of the mask box's longer side
ENSEMBLE = 3
U_MAX = 0.1  # uncertainty with zero confidence: a mean deviation of 18 degrees
OPENCV_TO_PRIOR = np.array([1, -1, -1], np.float32)  # x right, y down, z forward -> x right, y up, z backward
METRIC3D_HUB = "yvanyin/metric3d:eb5b6fac0dc155e4e52f576e304fbf11655ff339"
METRIC3D_INPUT = (616, 1064)  # (h, w) the ViT models were trained at

# (RGB crop, focal length in crop pixels) -> maps of the crop's size
Predict = Callable[[Image.Image, float], dict[str, np.ndarray]]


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


def unit(normal: np.ndarray) -> np.ndarray:
    """Unit normals, 0 where the model gives none (a zero or non-finite vector)."""
    normal = np.nan_to_num(normal.astype(np.float32))
    norm = np.linalg.norm(normal, axis=-1, keepdims=True)
    return np.where(norm > 1e-6, normal / np.maximum(norm, 1e-6), 0)


def marigold_normals(device: str) -> Predict:
    from diffusers import MarigoldNormalsPipeline

    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = MarigoldNormalsPipeline.from_pretrained(
        "prs-eth/marigold-normals-v1-1", variant="fp16", torch_dtype=dtype
    ).to(device)
    pipe.set_progress_bar_config(disable=True)

    def predict(crop: Image.Image, focal: float) -> dict[str, np.ndarray]:
        generator = torch.Generator(device).manual_seed(0)
        out = pipe(crop, ensemble_size=ENSEMBLE, output_uncertainty=True, generator=generator)
        return {"normal": out.prediction[0], "confidence": np.clip(1 - out.uncertainty[0, ..., 0] / U_MAX, 0, 1)}

    return predict


def moge3_normals(device: str) -> Predict:
    from moge.model.v3 import MoGeModel

    model = MoGeModel.from_pretrained("microsoft/moge-3-vitg").to(device).eval()

    def predict(crop: Image.Image, focal: float) -> dict[str, np.ndarray]:
        x = torch.from_numpy(np.asarray(crop, dtype=np.float32) / 255).permute(2, 0, 1).to(device)
        fov_x = math.degrees(2 * math.atan(crop.width / (2 * focal)))
        # The normal head runs before the sparse refiner, which only refines depth; skipping it
        # leaves the normals as they are and needs none of its triton kernels.
        with torch.no_grad():
            out = model.infer(x, fov_x=fov_x, refine_steps=0, use_fp16=device == "cuda")
        # zero where MoGe's mask rejects the pixel
        return {"normal": unit(out["normal"].float().cpu().numpy()) * OPENCV_TO_PRIOR}

    return predict


def metric3d_normals(device: str) -> Predict:
    import torch.nn.functional as F

    # The hub code imports mmcv.utils.collect_env only for logging and otherwise falls back to mmengine.
    if "mmcv" not in sys.modules:
        utils = types.ModuleType("mmcv.utils")
        utils.collect_env = dict  # type: ignore[attr-defined]
        sys.modules["mmcv"] = types.ModuleType("mmcv")
        sys.modules["mmcv.utils"] = utils
    model = torch.hub.load(METRIC3D_HUB, "metric3d_vit_giant2", pretrain=True, trust_repo=True, skip_validation=True)
    model = model.to(device).eval()
    mean = torch.tensor([123.675, 116.28, 103.53], device=device)[:, None, None]
    std = torch.tensor([58.395, 57.12, 57.375], device=device)[:, None, None]
    in_h, in_w = METRIC3D_INPUT

    def predict(crop: Image.Image, focal: float) -> dict[str, np.ndarray]:
        h, w = crop.height, crop.width
        s = min(in_h / h, in_w / w)
        rh, rw = int(h * s), int(w * s)
        x = torch.from_numpy(np.asarray(crop.resize((rw, rh), Image.BILINEAR), dtype=np.float32))
        x = x.to(device).permute(2, 0, 1)
        ph, pw = in_h - rh, in_w - rw
        pad = (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2)
        x = F.pad((x - mean) / std, pad, value=0.0)  # pads with the mean colour, as upstream
        with torch.no_grad():
            _, _, out = model.inference({"input": x[None]})
        n = out["prediction_normal"][0, :, pad[2] : in_h - pad[3], pad[0] : in_w - pad[1]]
        n = F.interpolate(n[None].float(), (h, w), mode="bilinear", align_corners=False)[0]
        kappa = n[3].clamp(min=0)
        return {
            "normal": unit(n[:3].permute(1, 2, 0).cpu().numpy()) * OPENCV_TO_PRIOR,
            "confidence": (kappa / (kappa + 10)).cpu().numpy(),
        }

    return predict


def marigold_iid(device: str) -> Predict:
    from diffusers import MarigoldIntrinsicsPipeline

    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = MarigoldIntrinsicsPipeline.from_pretrained(
        "prs-eth/marigold-iid-appearance-v1-1", variant="fp16", torch_dtype=dtype
    ).to(device)
    pipe.set_progress_bar_config(disable=True)

    def predict(crop: Image.Image, focal: float) -> dict[str, np.ndarray]:
        # (2, h, w, 3): [0] albedo, [1] material with roughness in R and metallicity in G
        albedo, material = pipe(crop, generator=torch.Generator(device).manual_seed(0)).prediction.clip(0, 1)
        valid = np.ones(albedo.shape[:2], np.float16)
        return {"albedo": albedo, "roughness": material[..., 0], "metallic": material[..., 1], "valid": valid}

    return predict


@dataclass(frozen=True)
class Prior:
    out: str  # dir under the data dir
    key: str  # transforms.json key of each frame
    factory: Callable[[str], Predict]
    confidence_from: str | None = None  # prior whose `confidence` this one takes


PRIORS = {
    "normals-moge3": Prior("normals-moge3", "normal_path", moge3_normals, confidence_from="normals-metric3d"),
    "normals-metric3d": Prior("normals-metric3d", "normal_path", metric3d_normals),
    "normals-marigold": Prior("normals-marigold", "normal_path", marigold_normals),
    "iid": Prior("iid", "iid_path", marigold_iid),
}


def focal_length(meta: dict, frame: dict) -> float:
    """The frame's horizontal focal length in pixels; nerfstudio allows it per frame or for all frames."""
    return float(frame.get("fl_x", meta.get("fl_x")))


def predict_dir(data: Path, meta: dict, prior: Prior, predict: Predict, frames: list[dict]) -> None:
    """Writes `prior`'s npz for each of `frames`."""
    (data / prior.out).mkdir(exist_ok=True)
    t0 = time.perf_counter()
    for frame in frames:
        stem = Path(frame["file_path"]).stem
        rgba = np.asarray(Image.open(data / frame["file_path"]).convert("RGBA"))
        alpha = rgba[..., 3]
        x0, y0, x1, y1 = crop_box(alpha)
        maps = predict(Image.fromarray(rgba[y0:y1, x0:x1, :3]), focal_length(meta, frame))
        full = {}
        for name, crop in maps.items():
            full[name] = np.zeros((*alpha.shape, *crop.shape[2:]), np.float16)
            full[name][y0:y1, x0:x1] = crop
        if prior.confidence_from is not None:
            full["confidence"] = np.load(data / prior.confidence_from / f"{stem}.npz")["confidence"]
        for name in full.keys() & {"confidence", "valid"}:
            full[name] *= eroded(alpha)
        if "normal" in full:
            full["confidence"] *= np.any(full["normal"] != 0, axis=-1)
        np.savez(data / prior.out / f"{stem}.npz", **full)
    if frames:
        print(f"{data}/{prior.out}: {len(frames)} frames, {time.perf_counter() - t0:.0f} s", flush=True)


def run(prior: Prior, metas: dict[Path, dict], device: str) -> None:
    """Predicts `prior` for every frame of every data dir that lacks it, loading the model only if one does."""
    missing = {
        data: [f for f in meta["frames"] if not (data / prior.out / f"{Path(f['file_path']).stem}.npz").exists()]
        for data, meta in metas.items()
    }
    if not any(missing.values()):
        return
    predict = prior.factory(device)
    for data, meta in metas.items():
        predict_dir(data, meta, prior, predict, missing[data])
    del predict
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prior", choices=["normals", "iid"])
    parser.add_argument("data", type=Path, nargs="+", help="data dirs with transforms.json and RGBA images")
    parser.add_argument(
        "--model",
        default="marigold",
        choices=["moge3", "metric3d", "marigold"],
        help="normal estimator (normals only); moge3 is the most accurate, see docs/sdfstudio-methods.md",
    )
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()

    prior = PRIORS["iid" if args.prior == "iid" else f"normals-{args.model}"]
    metas = {data: json.loads((data / "transforms.json").read_text()) for data in args.data}
    if prior.confidence_from is not None:
        run(PRIORS[prior.confidence_from], metas, args.device)
    run(prior, metas, args.device)
    for data, meta in metas.items():
        for frame in meta["frames"]:
            frame[prior.key] = f"{prior.out}/{Path(frame['file_path']).stem}.npz"
        tmp = data / "transforms.json.tmp"
        tmp.write_text(json.dumps(meta, indent=2))
        os.replace(tmp, data / "transforms.json")


if __name__ == "__main__":
    main()

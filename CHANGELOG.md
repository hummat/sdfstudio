# Changelog

## [0.13.0](https://github.com/hummat/sdfstudio/compare/v0.12.0..v0.13.0) - 2026-12-23

This release starts NeuS from the visual hull of the masks, textures meshes with millions of triangles, and lets
mini-mesh's viewer watch a training run. Configs saved by 0.12 load unchanged.

### Added

- `--pipeline.model.hull-init`: NeuS starts from the visual hull of the masks instead of a sphere.
- Points on the object from dense RoMa v2 matches (`scripts/datasets/dense_points.py`), and a sparse point SDF loss with
  a decay on nerfstudio data.
- Beta annealing on every NeuS and VolSDF method.
- Focus centering in the `sdfstudio-data` parser.
- A live hook for mini-mesh's viewer: scalars, checkpoints, evaluation images, the field from the browser's camera, and
  coarse meshes of the surface, within a time budget.
- A warning when the surface is still fog at step 2000, or weak, that names what helps.
- The exporter textures meshes with millions of triangles.

### Fixed

- Meshes with fine triangles keep their colours; they came out too dark.
- Normal maps that would be blurrier than the mesh are left out.
- The background model stays opaque behind the object box.
- `dense_points.py` sets the matmul precision RoMa requires.

## [0.12.0](https://github.com/hummat/sdfstudio/compare/v0.11.3..v0.12.0) - 2026-12-21

This release replaces the fork's per-idea training flags with one choice per concern and deletes the options that
lost or never ran. Run configs saved by 0.11 load through a migration in `sdf-train --trainer.load-config` and every
exporter; a config that relied on a removed option fails with a message naming each one.

### Added

- `neus-grid` method: NeuS on a hash grid for object captures (10k steps, background MLP, foreground-weighted rays,
  AdamW at 1e-2 with warmup and cosine decay, mixed precision, `appearance=pbr`, `background=photo`).
- `--pipeline.model.background {cutout,photo}`: `photo` renders the background model behind the object (on
  `neus-facto` from the object box's exit under the object collider) and turns the mask loss off; `cutout` keeps the
  mask loss at 0.01. `--pipeline.model.fg-mask-loss-mult` overrides either default.
- `--pipeline.model.iid-priors {none,roughness,all}` with one weight, `--pipeline.model.iid-loss-mult` (0.1).
- Config migration (`sdfstudio.configs.migration.load_config`).

### Changed (breaking)

- `--pipeline.model.sdf-field.appearance {radiance,reflective,pbr}` replaces `color-model` and the Ref-NeRF flags.
  `color-model mlp` with no flags is `radiance`; `color-model pbr` is `pbr`; the flag set `use-diffuse-color`,
  `use-reflections`, `use-n-dot-v`, `enable-pred-roughness` and `specular-exclude-geo-features` is `reflective`.
  Other flag combinations have no replacement.
- `bakedsdf` and `bakedsdf-mlp` train with `appearance=reflective`: the specular branch no longer has the specular
  tint or the geometry features, and it now predicts roughness. Their configs saved by 0.11 with the tint do not
  migrate.
- The coarse-to-fine hash levels, numerical-gradient step schedule and curvature loss share one implementation on
  every surface model, with each existing method's defaults and step clamps unchanged. `bakedangelo` now saves its
  hash level mask with the checkpoint; older checkpoints load with every level on, as before.
- `--pipeline.model.mono-normal-decay-end` decays the normal prior from step 0.
- `scripts/texture.py --method` is `cpu` or `gpu`.

### Removed

- `background-past-object` (now `background photo`) and `iid-albedo-loss-mult`, `iid-roughness-loss-mult`,
  `iid-metallic-loss-mult` (now `iid-priors`).
- Ref-NeRF extras: specular tint, learned specular scale, Fresnel term, roughness in the colour MLP,
  roughness-gated specular, roughness blend space, and their outputs and texture maps (`tint.png`).
- Losses: `roughness-sparsity-loss-mult`, `pbr-ndf-specular-loss-mult`, the `RelativeL1` RGB loss and
  `rgb-relative-eps`, `mono-normal-dark-gamma`, `mono-normal-decay-start`.
- `encoding-lr` and mixed-batch patch warping (`patch-warp-num-sources`, `patch-warp-start-step`,
  `patch-warp-max-rays`, and `patch-warp-loss-mult` without the Geo-NeuS datamanager). The Geo-NeuS methods keep
  their patch warping.
- Texture export: the `legacy` and `open3d` methods of `scripts/texture.py`, the per-triangle `custom` unwrap of
  the TSDF and Poisson exporters (`px-per-uv-triangle`, `unwrap-method`) and the multiview render-and-project
  export.

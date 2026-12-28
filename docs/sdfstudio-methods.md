# Documentation

This is a short documentation of SDFStudio, organized as follows:

- [Methods](#Methods)
- [Representations](#Representations)
- [Supervision](#Supervision)
- [Opt-in Training Options](#opt-in-training-options)

# Methods

SDF Studio implements multiple neural implicit surface reconstruction methods in one common framework. More specifically, SDF Studio builds on [UniSurf](https://github.com/autonomousvision/unisurf), [VolSDF](https://github.com/lioryariv/volsdf), and [NeuS](https://github.com/Totoro97/NeuS). The main difference of these methods is in how the points along the ray are sampled and how the SDF is used during volume rendering. For more details of these methods, please check the corresponding paper. Here we explain these methods shortly and provide examples on how to use them in the following.

**Note:** All SDFStudio commands use the `sdf-` prefix (e.g., `sdf-train`, `sdf-export`, `sdf-eval`).

## Method Registry Overview

The table below summarizes all methods exposed via `sdf-train` / `method_configs`, with their main implementation file and the original paper or project.

| Method | Code (primary) | Paper / Project |
| --- | --- | --- |
| `bakedangelo` | `sdfstudio/models/bakedangelo.py` | [BakedSDF](https://arxiv.org/abs/2302.14859) + [Neuralangelo](https://arxiv.org/abs/2306.03092) |
| `neuralangelo` | `sdfstudio/models/neuralangelo.py` | [Neuralangelo](https://arxiv.org/abs/2306.03092) |
| `neus2` | `sdfstudio/models/neus2.py` | NeuS2-style: NeuS with hash grids, progressive hash/curvature schedules, and analytic 2nd-order curvature via tcnn double backward |
| `bakedsdf` | `sdfstudio/models/bakedsdf.py` | [BakedSDF](https://arxiv.org/abs/2302.14859) |
| `bakedsdf-mlp` | `sdfstudio/models/bakedsdf.py` | BakedSDF large-MLP variant (no separate paper) |
| `neus-facto-angelo` | `sdfstudio/models/neus_facto.py` | NeuS-facto + Neuralangelo-style schedules (no dedicated paper) |
| `neus-facto` | `sdfstudio/models/neus_facto.py` | NeuS with Nerfacto / mip-NeRF360-style proposal sampling (no dedicated paper) |
| `neus-facto-bigmlp` | `sdfstudio/models/neus_facto.py` | Large-MLP NeuS-facto variant (no dedicated paper) |
| `geo-volsdf` | `sdfstudio/models/volsdf.py` | [VolSDF](https://arxiv.org/abs/2106.12052) + [Geo-NeuS](https://arxiv.org/abs/2205.15848) patch warping |
| `monosdf` | `sdfstudio/models/monosdf.py` | [MonoSDF](https://arxiv.org/abs/2206.00665) |
| `volsdf` | `sdfstudio/models/volsdf.py` | [VolSDF](https://arxiv.org/abs/2106.12052) |
| `geo-neus` | `sdfstudio/models/neus.py` | [Geo-NeuS](https://arxiv.org/abs/2205.15848) |
| `mono-neus` | `sdfstudio/models/neus.py` | MonoSDF-style monocular cues on [NeuS](https://arxiv.org/abs/2106.10689) |
| `neus` | `sdfstudio/models/neus.py` | [NeuS](https://arxiv.org/abs/2106.10689) |
| `neus-grid` | `sdfstudio/models/neus.py` | NeuS on a hash grid, the fork's measured recipe for object captures (no separate paper) |
| `unisurf` | `sdfstudio/models/unisurf.py` | [UniSurf](https://arxiv.org/abs/2104.10078) |
| `mono-unisurf` | `sdfstudio/models/unisurf.py` | MonoSDF-style monocular cues on UniSurf (no separate paper) |
| `geo-unisurf` | `sdfstudio/models/unisurf.py` | Geo-NeuS-style patch warping on UniSurf (no separate paper) |
| `dto` | `sdfstudio/models/dto.py` | Internal occupancy-field method (“density guided sampling”, no external paper) |
| `neusW` | `sdfstudio/models/neuralreconW.py` | [NeuralRecon-W](https://arxiv.org/abs/2205.12955) |
| `neus-acc` | `sdfstudio/models/neus_acc.py` | NeuS with occupancy-grid acceleration (no separate paper) |
| `nerfacto` | `sdfstudio/models/nerfacto.py` | [Nerfstudio / nerfacto](https://arxiv.org/abs/2302.04264) |
| `mipnerf` | `sdfstudio/models/mipnerf.py` | [Mip-NeRF](https://arxiv.org/abs/2103.13415) |
| `semantic-nerfw` | `sdfstudio/models/semantic_nerfw.py` | [Semantic-NeRF](https://shuaifengzhi.com/Semantic-NeRF/) + [NeRF in the Wild](https://nerf-w.github.io/) |
| `vanilla-nerf` | `sdfstudio/models/vanilla_nerf.py` | [NeRF](https://arxiv.org/abs/2003.08934) |
| `tensorf` | `sdfstudio/models/tensorf.py` | [TensoRF](https://arxiv.org/abs/2203.09517) |
| `dnerf` | `sdfstudio/models/dnerf.py` | [D-NeRF](https://arxiv.org/abs/2011.13961) |
| `phototourism` | `sdfstudio/models/nerfacto.py` | Nerfacto on PhotoTourism / NeRF-W-style data (no separate paper) |

## UniSurf

UniSurf first finds the intersection of the surface and sample points around the surface. The sampling range starts from a large range and progressively decreases to a small range during training. When no surface is found for a ray, UniSurf samples uniformly according to the near and far value of the ray. To train a UniSurf model, run the following command:

```
sdf-train unisurf --pipeline.model.sdf-field.inside-outside False sdfstudio-data --data data/sdfstudio-demo-data/dtu-scan65
```

## VolSDF

VolSDF uses an error-bound sampler [see paper for details] and converts the SDF value to a density value and then uses regular volume rendering as in NeRF. To train a VolSDF model, run the following command:

```
sdf-train volsdf --pipeline.model.sdf-field.inside-outside False sdfstudio-data --data data/sdfstudio-demo-data/dtu-scan65
```

## NeuS

NeuS uses hierarchical sampling with multiple steps and converts the SDF value to an alpha value based on a sigmoid function [see paper for details]. To train a NeuS model, run the following command:

```
sdf-train neus --pipeline.model.sdf-field.inside-outside False sdfstudio-data --data data/sdfstudio-demo-data/dtu-scan65
```

## MonoSDF

[MonoSDF](https://github.com/autonomousvision/monosdf) builds on VolSDF and proposes to use monocular depth and normal cues as additional supervision. This is particularly helpful in sparse settings (little views) and in indoor scenes. To train a MonoSDF model for an indoor scene, run the following command:

```
sdf-train monosdf --pipeline.model.sdf-field.inside-outside True sdfstudio-data --data data/sdfstudio-demo-data/replica-room0 --include-mono-prior True
```

## Mono-UniSurf

Similar to MonoSDF, Mono-UniSurf uses monocular depth and normal cues as additional supervision for UniSurf. To train a Mono-UniSurf model, run the following command:

```
sdf-train mono-unisurf --pipeline.model.sdf-field.inside-outside True sdfstudio-data --data data/sdfstudio-demo-data/replica-room0 --include-mono-prior True
```

## Mono-NeuS

Similar to MonoSDF, Mono-NeuS uses monocular depth and normal cues as additional supervision for NeuS. To train a Mono-NeuS model, run the following command:

```
sdf-train mono-neus --pipeline.model.sdf-field.inside-outside True sdfstudio-data --data data/sdfstudio-demo-data/replica-room0 --include-mono-prior True
```

## Geo-NeuS

[Geo-NeuS](https://github.com/GhiXu/Geo-Neus) builds on NeuS and proposes a multi-view photometric consistency loss. To train a Geo-NeuS model on the DTU dataset, run the following command:

```
sdf-train geo-neus --pipeline.model.sdf-field.inside-outside False sdfstudio-data --data data/dtu/scan24 --load-pairs True
```

## Geo-UniSurf

The idea of Geo-NeuS can also be applied to UniSurf, which we call Geo-UniSurf. To train a Geo-UniSurf model on the DTU dataset, run the following command:

```
sdf-train geo-unisurf --pipeline.model.sdf-field.inside-outside False sdfstudio-data --data data/dtu/scan24 --load-pairs True
```

## Geo-VolSDF

Similarly, we can apply the idea of Geo-NeuS to VolSDF, which we call Geo-VolSDF. To train a Geo-VolSDF model on the DTU dataset, run the following command:

```
sdf-train geo-volsdf --pipeline.model.sdf-field.inside-outside False sdfstudio-data --data data/dtu/scan24 --load-pairs True
```

## NeuS-acc

NeuS-acc maintains an occupancy grid for empty space skipping during point sampling along the ray. This significantly reduces the number of samples required during training and hence speeds up training. To train a NeuS-acc model on the DTU dataset, run the following command:

```
sdf-train neus-acc --pipeline.model.sdf-field.inside-outside False sdfstudio-data --data data/dtu/scan65

```

## NeuS-facto

NeuS-facto is inspired by [nerfacto](https://github.com/nerfstudio-project/nerfstudio) in nerfstudio, where the proposal network from [mip-NeRF360](https://jonbarron.info/mipnerf360/) is used for sampling points along the ray. We apply this idea to NeuS to speed up the sampling process and reduce the number of samples for each ray. To train a NeuS-facto model on the DTU dataset, run the following command:

```
sdf-train neus-facto --pipeline.model.sdf-field.inside-outside False sdfstudio-data --data data/dtu/scan65
```

## NeuS-grid

NeuS-grid is NeuS on a multi-resolution hash grid, tuned for object captures (a figure or product photographed all
around, with masks and an object bound in `transforms.json`). It is the recipe that won the fork's geometry
benchmarks; [Opt-in Training Options](#opt-in-training-options) lists what it was measured against.

```
sdf-train neus-grid nerfstudio-data --data data/my-object
```

What it sets on top of `neus`:

- Field: hash grid (16 levels, 2^19 entries, resolution 16 to 2048) plus positional encoding, SDF and colour MLPs of
  2 x 256, geometry features 256, `bias` 0.1, `beta-init` 0.3, a 16-dim appearance embedding (averaged at
  inference), and a background MLP behind the object.
- Training: 10k steps, 2048 rays per batch with 0.75 of them drawn from the object's mask, `anneal-end` 5000,
  eikonal weight 0.1, mixed precision, camera optimiser off, evaluation at full resolution.
- Optimisers: AdamW (weight decay 0.01) at 1e-2 for fields and background, warmup 500 steps, cosine decay to the
  last step.

For a longer run, raise `--max-num-iterations` together with `--optimizers.fields.scheduler.max-steps` and
`--optimizers.field-background.scheduler.max-steps`: 20k steps gained F@0.1 / F@0.05 +0.017 / +0.031 over 10k on 4 of
4 scenes.

### Flag reference

The choices below replace the fork's older per-idea flags (see the changelog for the mapping). All of them work on
every surface model, not only `neus-grid`.

| Flag | Values (default on `neus-grid`) | What it does |
| --- | --- | --- |
| `--pipeline.model.sdf-field.appearance` | `radiance`, `reflective`, `pbr` (`pbr`) | How the field turns geometry features into colour; see [Appearance](#2-appearance). Other methods default to `radiance`. |
| `--pipeline.model.background` | `masked`, `photo` (`photo`) | `masked`: the object on a plain background, mask loss on (0.01). `photo`: the unmasked photo; a background model renders it behind the object and the mask loss is off. See [Background](#background). |
| `--pipeline.model.fg-mask-loss-mult` | float (unset) | Overrides the mask-loss weight that `background` implies. |
| `--pipeline.model.iid-priors` | `none`, `roughness`, `all` (`none`) | Intrinsic-image priors from `iid_path`; see [Intrinsic-Image Priors](#intrinsic-image-priors). |
| `--pipeline.model.iid-loss-mult` | float (0.1) | Weight of each enabled prior. |
| `--pipeline.model.mono-normal-loss-mult` | float (0) | Monocular normal prior; see [Normal Priors for Object Captures](#normal-priors-for-object-captures). |
| `--pipeline.model.mono-normal-decay-end` | int (0) | Step at which the normal prior's weight has fallen linearly to 0; 0 keeps it constant. |
| `--pipeline.model.sparse-points-sdf-loss-mult` | float (0) | Weight of the SDF's absolute value at the 3D points in each frame's `sfm_sparse_points_view`; see [Dense Match Points](#dense-match-points-for-object-captures). |
| `--pipeline.model.sparse-points-sdf-decay-end` | int (0) | Step at which that weight has fallen linearly to 0; 0 keeps it constant. |
| `--pipeline.model.pbr-occlusion` | bool (False) | Traced occlusion under `pbr`; see [Traced Occlusion on NeuS](#traced-occlusion-on-neus). |
| `--pipeline.model.rgb-clip-level` | float (unset) | Clipped-highlight RGB loss; see [RGB Loss](#rgb-loss). |
| `--pipeline.datamanager.train-fg-sample-fraction` | float (0.75) | Share of each batch drawn from the object's mask. |

## NeuralReconW

[NeuralReconW](https://github.com/zju3dv/NeuralRecon-W) is specifically designed for heritage scenes and hence can only be applied to these scenes. Specifically, it uses sparse point clouds from colmap to create a coarse occupancy grid. Using this occupancy grid, the near and far plane for each ray can be determined. Points are sampled uniformly along the ray within the near and far plane. Further, NeuralReconW also uses surface guided sampling, by sampling points in a small range around the predicted surface. To speed up sampling, it uses a high-resolution grid to cache the SDF field such that no network queries are required to find the surface intersection. The SDF cache is regularly updated during training (every 5K iterations). To train a NeuralReconW model on the DTU dataset, run the following command:

```
sdf-train neusW --pipeline.model.sdf-field.inside-outside False heritage-data --data data/heritage/brandenburg_gate
```

# Representations

The representation stores geometry and appearance. The geometric mapping takes a 3D position as input and outputs an SDF value, a normal vector, and a geometric feature vector. The color mapping (implemented as an MLP) takes a 3D position and view direction together with the normal vector and the geometry feature vector from the geometry mapping as input and outputs an RGB color vector.

We support three representations for the geometric mapping: MLPs, Multi-Res. Feature Grids from [iNGP](https://github.com/NVlabs/instant-ngp), and Tri-plane from [ConvONet](https://github.com/autonomousvision/convolutional_occupancy_networks) or [EG3D](https://github.com/NVlabs/eg3d). We now explain these representations in more detail:

## MLPs

The 3D position is encoded using a positional encoding as in NeRF and passed to a multi-layer perceptron (MLP) network to predict an SDF value, normal, and geometry feature. To train VolSDF with an MLP with 8 layers and 512 hidden dimensions, run the following command:

```
sdf-train volsdf --pipeline.model.sdf-field.use-grid-feature False sdfstudio-data --data YOUR_DATA
```

## Multi-res Feature Grids

The 3D position is first mapped to a multi-resolution feature grid, using tri-linear interpolation to retrieve the corresponding feature vector. This feature vector is then used as input to an MLP to predict SDF, normal, and geometry features. To train a VolSDF model with Multi-Res Feature Grid representation with 2 layers and 256 hidden dimensions, run the following command:

```
sdf-train volsdf --pipeline.model.sdf-field.use-grid-feature True --pipeline.model.sdf-field.encoding-type hash sdfstudio-data --data YOUR_DATA
```

## Tri-plane

The 3D position is first mapped to three orthogonal planes, using bi-linear interpolation to retrieve a feature vector for each plane which are concatenated as input to the MLP. To use a tri-plane representation on VolSDF, run the following command:

```
sdf-train volsdf --pipeline.model.sdf-field.use-grid-feature True  --pipeline.model.sdf-field.encoding-type tri-plane sdfstudio-data --data YOUR_DATA
```

## Geometry Initialization

Proper initialization is very important to obtain good results. By default, SDF Studio initializes the SDF as a sphere. For example, for the DTU dataset, you can initialize the network with the following command:

```
sdf-train volsdf  --pipeline.model.sdf-field.geometric-init True --pipeline.model.sdf-field.bias 0.5 --pipeline.model.sdf-field.inside-outside False
```

For indoor scenes, please initialize the model using the following command:

```
sdf-train volsdf --pipeline.model.sdf-field.geometric-init True --pipeline.model.sdf-field.bias 0.8 --pipeline.model.sdf-field.inside-outside True
```

Note that for indoor scenes the cameras are inside the sphere, so we set `inside-outside` to `True` such that the points inside the sphere will have positive SDF values and points outside the sphere will have negative SDF values.

## Color Network

The color network is an MLPs, similar to the geometry MLP. It can be config using the following command:

```
sdf-train volsdf --pipeline.model.sdf-field.num-layers-color 2 --pipeline.model.sdf-field.hidden-dim-color 512
```

## Improving Geometry Under Adverse Conditions

This section summarizes practical knobs that help when geometry quality is poor in challenging scenes (weak texture,
glossy materials, noisy poses). It is intentionally high level; see method papers for theory.

### 1. Fix Poses Before Anything Else

If Structure-from-Motion (SfM) poses are wrong, geometry will be wrong regardless of appearance settings. Use a
stronger SfM pipeline (e.g. exhaustive matching, Glomap, HLoc, VGGSfM) appropriate for your data.

Keep the camera optimiser off (`--pipeline.datamanager.camera-optimizer.mode off`, the default). On the grid recipe,
`SO3xR3` refinement cost 0.18 to 0.25 F@0.1 when started from exact poses, and it made SfM poses worse rather than
better.

### 2. Appearance

`--pipeline.model.sdf-field.appearance` chooses how the field turns geometry features into colour. Every value but
`radiance` also renders `diffuse`, the base colour in sRGB, which the texture export writes and the
[intrinsic-image priors](#intrinsic-image-priors) supervise.

- `radiance` (the default on every method but `neus-grid`): one view-dependent colour MLP over position, view
  direction, normal, geometry features and the appearance embedding.
- `reflective`: a Ref-NeRF-style split. A diffuse head on the geometry features gives the base colour; a specular MLP
  sees the view and reflection directions blended by a predicted roughness, n.v and the appearance embedding, but no
  geometry features, so spatial colour has to go through the base colour. Also renders `specular` and `roughness`.
  `bakedsdf` and `bakedsdf-mlp` use it; their former colour head had a specular tint and fed the geometry features
  to the specular branch, and has neither now.
- `pbr` (the default on `neus-grid`): a metallic-roughness material (base colour, roughness, metallic) lit by one
  learned environment light with split-sum image-based lighting. Renders `diffuse`, `roughness`, `metallic` and
  `specular`; texture export writes the base colour, and roughness and metallic into the ORM map. Two options keep
  lighting out of the base colour: `--pipeline.model.pbr-occlusion` (see
  [Traced Occlusion on NeuS](#traced-occlusion-on-neus)) and `--pipeline.model.rgb-clip-level` (see
  [RGB Loss](#rgb-loss)).

Measured on `neus-grid` at 10k steps (seed 42), F@0.1 / F@0.05 on the ground-truth surface the cameras see, against
the same recipe with `pbr`:

| appearance | tarian | warrior-horseback | glossy plastic figure | steel thermos |
| --- | --- | --- | --- | --- |
| `radiance` | -0.003 / +0.001 | +0.007 / +0.012 | | breaks: normal consistency 0.974 to 0.914, accuracy p90 0.03 to 2.7 mm |
| `reflective` | -0.011 / -0.026 | +0.005 / +0.014 | tie | tie |

Radiance ties or gains slightly on matte figures and breaks on polished metal, so `neus-grid` keeps `pbr`. Reflective
shows no gain beyond seed noise so far and costs fine detail on tarian; a screen on harder scenes (polished metal,
multi-material, self-occlusion) decides whether it stays. On `neus-facto` with masks, PBR also gave the better base
colour on most objects (+2.5, +0.4 and +3.0 dB on a cat statue, a gothic statue and a horse statue; +1.6 and +6.2 dB on
brass goblets and a steel thermos), while radiance won the base colour on a vase and a lighter.


### 3. Turn Up Existing Geometry Priors

Before inventing new losses, consider using the priors that already exist in SDFStudio:

- **Patch warping / Geo-NeuS-style multi-view consistency**  
  For methods that support it (e.g. `geo-neus`, `geo-volsdf`), increase `patch_warp_loss_mult` and use a moderate
  patch size / top-k:

  ```bash
  --pipeline.model.patch-warp-loss-mult 0.1 \
  --pipeline.model.patch-size 11 \
  --pipeline.model.topk 4
  ```

- **Monocular priors (MonoSDF-style)**  
  When you have precomputed mono normals / depth, enable `mono_normal_loss_mult` and/or `mono_depth_loss_mult` to
  stabilize large, weakly textured regions. `bakedsdf` and `bakedangelo` read them too.

- **Sparse SfM point constraints**  
  For scenes with reliable sparse points, use `sparse_points_sdf_loss_mult > 0` so the SDF is directly constrained at
  those locations. `sparse_points_sdf_decay_end` fades the constraint out, so photometry alone refines the surface late.
  `nerfstudio-data` reads the points from the text file (`x y z` per line, in the frame of `transform_matrix`) that
  each frame of `transforms.json` names under `sfm_sparse_points_view`; each step uses the points of one frame.
  `scripts/datasets/dense_points.py` computes such points from learned matches; see
  [Dense Match Points for Object Captures](#dense-match-points-for-object-captures).

Start with small multipliers; over-regularization can flatten real detail.

### 4. Orientation and Distortion Losses

Two additional losses can be useful to stabilize geometry under adverse conditions:

- **Orientation loss (Ref-NeRF-style)**  
  Encourages visible normals to face towards the camera. Available for:
  - `nerfacto` (via `orientation_loss_mult` in `NerfactoModelConfig`).
  - All SDF models inheriting `SurfaceModel` (via `orientation_loss_mult` in `SurfaceModelConfig`).

  This is most helpful when normals are noisy or flipped in low-texture regions.

- **Distortion loss (Mip-NeRF 360-style)**
  Encourages compact, non-overlapping depth distributions along each ray. A small `distortion_loss_mult` can
  reduce "double walls" and smeared geometry. See [Distortion Loss](#distortion-loss) for details and examples.

### 5. When It’s Still Not Enough

If geometry remains poor after the above:

- Adjust the **capture setup**: matte spray or washable paint for transparent/metallic objects, add texture in the
  background, use higher-quality images (less motion blur, better exposure).
- Only then consider **heavier models** (explicit lighting / environment estimation, microfacet BRDF heads, refractive
  components), which typically require research-level effort and are outside the scope of SDFStudio’s default methods.

# Supervision

## Loss Overview

The table below summarizes the most common scalar **losses** used across methods. Each entry corresponds to a key in
`loss_dict` and usually shows up in logs as `Train Loss Dict/<name>`.

| Loss / log key(s) | Purpose | Main config knobs |
| --- | --- | --- |
| `rgb_loss`, `rgb_loss_coarse`, `rgb_loss_fine`, `orgb_loss` | Photometric data term between rendered and ground‑truth RGB (DTO uses `orgb_*`). | Core objective; always enabled. |
| `eikonal_loss` | Enforces SDF behaviour by penalizing `(‖∇SDF‖−1)²` on sampled points. | `--pipeline.model.eikonal-loss-mult` (SDF methods only). |
| `curvature_loss` | Penalizes SDF curvature (second derivatives) to suppress wiggly, high‑frequency surfaces. | `--pipeline.model.curvature-loss-multi`, `--pipeline.model.enable-curvature-loss-schedule`, `--pipeline.model.curvature-loss-warmup-steps` (every surface model). |
| `distortion_loss` | Mip‑NeRF‑style penalty on stretched / multi‑modal depth distributions along a ray. | `--pipeline.model.distortion-loss-mult`. |
| `s3im_loss` | Patch‑level perceptual / structural loss on RGB (S3IM). | `--pipeline.model.s3im-loss-mult`. |
| `normal_smoothness_loss` | Encourages neighbouring normals to be similar (UniSurf / DTO smoothness). | `--pipeline.model.smooth-loss-multi` (UniSurf / DTO). |
| `orientation_loss` | Ref‑NeRF prior that encourages visible normals to roughly face the camera. | `--pipeline.model.orientation-loss-mult`. |
| `fg_mask_loss`, `sky_loss`, `osky_loss` | Aligns accumulated opacity with foreground / sky masks. | `--pipeline.model.background`, `--pipeline.model.fg-mask-loss-mult` (and fixed multipliers in DTO / NeuS‑Acc). |
| `depth_loss` | MonoSDF scale‑and‑shift‑invariant monocular depth consistency. | `--pipeline.model.mono-depth-loss-mult`. |
| `normal_loss` | MonoSDF monocular normal consistency. | `--pipeline.model.mono-normal-loss-mult`. |
| `iid_albedo_loss`, `iid_roughness_loss`, `iid_metallic_loss` | Intrinsic-image priors on base colour, roughness and metallic. | `--pipeline.model.iid-priors`, `--pipeline.model.iid-loss-mult`. |
| `patch_loss` | Geo‑NeuS multi‑view photometric consistency over warped patches (NCC). | `--pipeline.model.patch-warp-loss-mult`, `--pipeline.model.patch-size`, `--pipeline.model.topk` (`geo-*` methods). |
| `sensor_l1_loss`, `sensor_freespace_loss`, `sensor_sdf_loss` | RGB‑D supervision: L1 depth, free‑space loss, and truncated SDF loss from sensor depth. | `--pipeline.model.sensor-depth-*` flags. |
| `sparse_sfm_points_sdf_loss` | Constrains SDF to be near zero at sparse COLMAP points. | `--pipeline.model.sparse-points-sdf-loss-mult`. |
| `tvl_loss` | Total‑variation regularizer on periodic feature volumes. | `--pipeline.model.periodic-tvl-mult`. |

Use this table to quickly map WandB/TensorBoard curves back to their role and the corresponding CLI flags. The
subsections below provide more detailed explanations and example commands.

## RGB Loss

We use the L1 loss for the RGB loss to supervise the volume rendered color at each ray. This is the default for all models.

`--pipeline.model.rgb-clip-level L` (off by default) treats ground-truth channels at or above `L` (sRGB in [0, 1]) as clipped highlights that only bound the radiance from below: there the rgb loss penalises a prediction only while it is below `L`. The rendered colour is clamped to 1, so `L` = 1.0 changes nothing; set it where the camera's highlights start to saturate, e.g. 0.98 (250/255). It targets glossy captures, where a saturated highlight otherwise pulls the specular lobe down to the clip value and the remaining error leaks into geometry or base colour.

## Mask Loss

The (optional) mask loss can be helpful to separate the foreground object from the background. However, it requires additional masks as inputs. For example, in NeuralReconW, a segmentation network can be used to predict the sky region and the sky segmentation can be used as a label for the mask loss. The mask loss is used if masks are provided in the dataset and `--pipeline.model.background` is `masked` (weight 0.01); `photo` turns it off (see [Background](#background)). You can override the weight via:

```
--pipeline.model.fg-mask-loss-mult 0.001
```

## Eikonal Loss

The Eikonal loss is used for all SDF-based methods to regularize the SDF field to properly represent SDFs. It is not used for UniSurf which uses an occupancy field. You can change the weight of eikonal loss with the following command:

```
--pipeline.model.eikonal-loss-mult 0.01
```

## Orientation Loss

The orientation loss (proposed in Ref-NeRF) encourages surface normals to roughly face the camera where there is
non-zero density. It is available in:

- `nerfacto` via `orientation_loss_mult` and predicted normals.
- All SDF models that use `SurfaceModel` via `orientation_loss_mult` in `SurfaceModelConfig`, using SDF-derived normals.

Example:

```bash
sdf-train neus sdfstudio-data --data YOUR_DATA \
  --pipeline.model.orientation-loss-mult 1e-4
```

Use a small multiplier; this is a soft prior, not a hard constraint.

## Distortion Loss

The distortion loss (Mip-NeRF 360 style) penalizes stretched or multi-modal depth distributions along a ray. It helps
avoid “double walls” and smeared geometry, especially in unbounded or cluttered scenes.

It is available for:

- Proposal-based SDF methods such as `neus-facto`, `bakedsdf`, and `bakedangelo` via `distortion_loss_mult`, operating
  on `weights_list` / `ray_samples_list`.
- Default `neus` via `distortion_loss_mult`, using `nerfstudio_distortion_loss` on the main sampling hierarchy.

Example:

```bash
sdf-train neus-facto sdfstudio-data --data YOUR_DATA \
  --pipeline.model.distortion-loss-mult 0.002
```

As with other regularizers, start with a small value and increase only if you see clear benefits.

## Smoothness Loss

The smoothness loss encourages smooth surfaces. This loss is used in UniSurf and encourages the normal of a surface point and the normal of a point sampled in its neighborhood to be similar. The weight for the smoothness loss can be changed with the following command:

```
--pipeline.model.smooth-loss-multi 0.01
```

## Monocular Depth Consistency

The monocular depth consistency loss is proposed in MonoSDF and uses depth predicted by a pretrained monocular depth network as additional constraint per image. This is particularly helpful in sparse settings (little views) and in indoor scenes. The weight for monocular depth consistency loss can be changed with the following command:

```
--pipeline.model.mono-depth-loss-mult 0.1
```

## Monocular Normal Consistency

The monocular normal consistency loss is proposed in MonoSDF and uses normals predicted by a pretrained monocular normal network as additional constraint during training. This is particularly helpful in sparse settings (little views) and in indoor scenes. The weight for monocular normal consistency loss can be changed with the following command:

```
--pipeline.model.mono-normal-loss-mult 0.05
```

`--pipeline.model.mono-normal-decay-end E` lowers the normal loss linearly from its full weight at step 0 to 0 at step E and holds it there (E = 0, the default, keeps the weight constant). The prior then shapes the surface early and photometry alone refines it late. Motivation: a constant 0.05 helped a real scan but cost a synthetic figure its fine detail (F@0.1 0.975 to 0.866) and smoothed small studs, as Marigold normals on such figures are off by a median of 18 to 28 degrees against ground truth, and more where the image shows texture or shading edges. Ending the decay at NeuS's `anneal-end` (e.g. 0 to 5000 of 10000 steps) leaves the sharp phase of training to the photometric loss.

### Normal Priors for Object Captures

`scripts/datasets/mono_priors.py normals DATA_DIR --model MODEL` predicts a normal map and a per-pixel confidence for every image of nerfstudio-format data whose images are RGBA with the object mask in alpha, and sets each frame's `normal_path` (see [the data docs](sdfstudio-data.md)). Each model writes to its own `normals-<model>/` dir, and the confidence is 0 off the object's mask eroded by 2 px. The models:

- `moge3`: [MoGe-3](https://github.com/microsoft/MoGe) ViT-g normals, with the confidence Metric3D v2 predicts for the same pixels. The script writes the `metric3d` priors first and then runs MoGe-3, since the two models do not fit a 12 GB GPU together.
- `metric3d`: [Metric3D v2](https://github.com/YvanYin/Metric3D) ViT-giant2 normals, with confidence kappa / (kappa + 10) from the concentration kappa its normal head predicts.
- `marigold` (the default): [Marigold](https://github.com/prs-eth/Marigold) normals v1.1, with a confidence from the spread of a 3-sample ensemble.

We recommend `moge3` with the decay:

```
uv run scripts/datasets/mono_priors.py normals data/my-object --model moge3
sdf-train ... --pipeline.model.mono-normal-loss-mult 0.064 --pipeline.model.mono-normal-decay-end 5000
```

`metric3d` takes the same weight and decay, `marigold` 0.05 with the same decay. The MoGe-3 and Metric3D confidences average 0.78 of Marigold's, so 0.064 puts about as much weight on them as 0.05 puts on Marigold.

Measured on the grid recipe (NeuS on a hash grid, PBR colour, real photos cropped to the object) with the decay ending at step 5000, F@0.1 / F@0.05 on the ground-truth surface the training cameras see, against the same recipe without a prior:

| prior and weight | steps | tarian | warrior-horseback | glossy plastic figure |
|---|---|---|---|---|
| `moge3`, 0.064 | 10k | +0.011 / +0.014 (seed 7: +0.015 / +0.019) | +0.015 / +0.026 | +0.003 / +0.003 |
| `moge3`, 0.064 | 20k | +0.006 / +0.007, +0.007 / +0.009 | +0.008 / +0.010, +0.007 / +0.012 | |
| `metric3d`, 0.064 | 10k | -0.004 / -0.004 | +0.010 / +0.010 | |
| `marigold`, 0.05 | 10k | +0.000 / +0.000 | +0.010 / +0.015 | |
| `marigold`, 0.05 | 20k | -0.003 (F@0.1) | +0.007 / +0.009 | |
| `marigold`, 0.05, no decay | 10k | -0.024 / -0.060 | -0.088 / -0.180 | |

Rows without a seed use seed 42. The 20k rows hold one comparison each against controls at seeds 42 and 7, and the controls' seed spread is 0.002 to 0.004 F@0.1. The glossy plastic figure is a private capture of black glossy plastic. On warrior-horseback at 10k, `moge3` also raises normal consistency by 0.018 and lowers the 90th-percentile accuracy from 0.283 to 0.126 mm. A weight that followed image texture lost as well.

Against the reference normals on the training frames, MoGe-3 has a median angular error of 17.2, 14.1 and 21.6 degrees (tarian, warrior-horseback, glossy plastic figure) and Marigold 23.2, 18.3 and 22.7. Inside tarian's deep recesses every model we tried is off by 36 to 44 degrees, which we take as the reason a constant weight costs fine detail.

The script lists its dependencies as uv inline metadata (diffusers for Marigold, MoGe at a pinned commit, mmengine and timm for Metric3D's torch.hub code, also at a pinned commit), so `uv run` installs them into an environment of its own. The first run of a model downloads its weights, about 5 GB each. Licences of the weights:

- MoGe-3 (`microsoft/moge-3-vitg`): [CC BY-NC-SA 4.0](https://huggingface.co/microsoft/moge-3-vitg), non-commercial use only. The MoGe code is [MIT](https://github.com/microsoft/MoGe/blob/main/LICENSE), its DINOv2 modules Apache 2.0.
- Metric3D v2 (`JUGGHM/Metric3D` on Hugging Face): the weights repo states no licence. The code is [BSD 2-Clause](https://github.com/YvanYin/Metric3D/blob/main/LICENSE), and the [README](https://github.com/YvanYin/Metric3D#license-and-contact) asks for commercial inquiries to go to the authors. `moge3` uses both models, so its terms are MoGe-3's plus this.
- Marigold (`prs-eth/marigold-normals-v1-1`, also `prs-eth/marigold-iid-appearance-v1-1` for `iid`): [CreativeML Open RAIL++-M](https://huggingface.co/prs-eth/marigold-normals-v1-1), which allows commercial use under its use restrictions. The code is [Apache 2.0](https://github.com/prs-eth/Marigold/blob/main/LICENSE.txt). Marigold is the choice where the MoGe-3 terms rule a use out.

### Dense Match Points for Object Captures

`scripts/datasets/dense_points.py DATA_DIR` turns learned image matches into 3D points on the object and names them in each frame's `sfm_sparse_points_view`. It reads the same data as `mono_priors.py`: nerfstudio format, RGBA images with the object mask in alpha. Training then pulls the SDF to zero at the points:

```
uv run scripts/datasets/dense_points.py data/my-object --train-split-fraction 0.95
sdf-train neus-grid --pipeline.model.sparse-points-sdf-loss-mult 0.1 nerfstudio-data --data data/my-object --train-split-fraction 0.95
```

Pass the same split fraction to both (0.9 is the default of both), so that no held-out image contributes points. [RoMa v2](https://github.com/Parskatt/RoMaV2) matches each training image with the eight others closest in viewing direction. A pixel becomes a point when at least three of them agree on its depth to within a pixel and their rays meet at 15 degrees or more. A match has to lead back to its pixel and land on the other image's mask. The points are averaged in voxels of 1/375 of the `object_bound` radius, or 1/2000 of the median camera distance where transforms.json has no bound. OpenCV lens distortion is accounted for; fisheye images need undistorting first.

Motivation: with the photometric loss alone, the surface can end up a millimetre off in recesses that few cameras see into. On warrior-horseback the default recipe leaves 4.1% of the visible surface more than 0.25 mm off (median 0.46 mm), and the points on those parts are off by a median of 0.05 mm.

Measured on the grid recipe (`neus-grid`, 10k steps, two rendered figures with ground truth), F@0.1 / F@0.05 mm on the surface the training cameras see:

| scene, seed | weight | points | without | change |
|---|---|---|---|---|
| warrior-horseback, 42 | 0.1 | 0.931 / 0.826 | 0.918 / 0.819 | +0.013 / +0.007 |
| warrior-horseback, 7 | 0.1 | 0.930 / 0.811 | 0.919 / 0.822 | +0.011 / -0.011 |
| warrior-horseback, 42 | 0.1, decayed to 0 by step 5000 | 0.923 / 0.818 | 0.918 / 0.819 | +0.005 / -0.001 |
| tarian, 42 | 0.1 | 0.893 / 0.833 | 0.889 / 0.825 | +0.004 / +0.008 |

Five runs of the warrior-horseback control with seed 42 spread over 0.003 at 0.1 mm and 0.021 at 0.05 mm, and three of the tarian control over 0.003 at 0.1 mm. The gain at 0.1 mm on warrior-horseback is therefore real, tarian's is about the size of the noise, and at 0.05 mm no gain is shown. The controls for seed 7 and for tarian come from separate runs of the same recipe on slightly older code.

The gain sits in recesses and folds. On warrior-horseback the share of recessed surface off by more than 0.25 mm fell from 24.8% to 20.9% and 20.5% (seeds 42 and 7, both against the seed 42 control), and on concave parts from 10.0% to 6.5% and 6.3%. Open surface, 70% of the figure, had 0.5% off before and 0.3% and 0.2% after. Areas with little image contrast gain no more than the rest: there the default surface is already closer to the truth than the points are.

Keep the weight constant. The decayed run gained less, on one seed. In runs of 3k steps a weight of 1 scored higher than 0.1 at 0.1 mm (0.877 against 0.871) but lower at 0.05 mm (0.677 against 0.691), and its 90th-percentile accuracy error was 0.89 mm against 0.22.

Matching 84 images of 0.6 megapixels takes about 4 minutes on an RTX 4070 and 7.6 GB of its memory. The first run downloads 1.1 GB of weights. A data dir whose images, cameras, bound and split are unchanged keeps its points.

RoMa's code is [MIT](https://github.com/Parskatt/RoMaV2/blob/main/LICENSE), but its weights contain Meta's DINOv3 backbone, and it runs DINOv3's code, both under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). That licence allows commercial use. It forbids military, nuclear and espionage uses, work on guns or illegal weapons, and anything subject to ITAR, bars users who are targets of trade sanctions, and forbids reverse engineering. If you publish research that used it you must acknowledge DINOv3, and if you pass on the model or a derivative you must do so under the same licence with a copy of it. The script downloads both; this repository contains neither.

## Intrinsic-Image Priors

With `iid_path` in the frames (`scripts/datasets/mono_priors.py iid`), the nerfstudio dataparser loads Marigold-IID albedo, roughness and metallic maps. `--pipeline.model.iid-priors` chooses which of them supervise the field, each with the weight `--pipeline.model.iid-loss-mult` (0.1), as an L1 over the pixels the prior marks valid:

- `none` (default): no prior.
- `roughness` (needs `appearance` `reflective` or `pbr`): pulls the rendered roughness towards the prior's.
- `all` (needs `appearance` `pbr`): also pulls the rendered metallic towards the prior's, and the rendered base colour towards the albedo after matching its per-channel gain, since the base colour's scale is tied to the unknown light.

Measured with IDArb roughness and metallic priors at 0.1 each under `pbr` with traced occlusion, in one run: the roughness error on a vase, brass goblets and a steel thermos fell from 0.136, 0.314 and 0.069 to 0.074, 0.073 and 0.041. The metallic error fell on the vase and the goblets (0.042 and 0.136 to 0.011 and 0.003) but rose on the thermos (0.250 to 0.330), and the goblets lost 2 dB of base colour as their hue moved into the specular lobe. We therefore recommend `roughness`; the metallic prior hurts wherever the estimator is wrong, and the albedo prior has not been run on its own.

## Multi-view Photometric Consistency

Encouraging multi-view photometric consistency is proposed in Geo-NeuS. For each ray, we seek the intersection with the surface and use the corresponding homography to warp patches from the source views to the target views and comparing those patches using normalized cross correlation (NCC). The weight for the multi-view photometric consistency loss can be changed with the following command:

```
--pipeline.model.patch-size 11 --pipeline.model.patch-warp-loss-mult 0.1 --pipeline.model.topk 4
```

where topk denotes the number of nearby views which have the smallest NCC error. Only those patches are used for supervision, effectively ignoring outliers, e.g., due to occlusion.

## Sensor Depth Loss

RGBD data is useful for high-quality surface reconstruction. [Neural RGB-D Surface Reconstruction](https://github.com/dazinovic/neural-rgbd-surface-reconstruction) propose two different loss functions: free space loss and sdf loss. Free space loss enforces the network to predict large SDF values between the camera origin and the truncation region of the observed surface. SDF loss enforces the network to predict approximate SDF values converted from depth observations. We further support L1 loss which enforce the consistency between volume rendered depth and sensor depth. The truncation value and the weights for sensor depth loss can be changed with the following command:

```bash
# truncation is set to 5cm with a rough scale value 0.3 (0.015 = 0.05 * 0.3)
--pipeline.model.sensor-depth-truncation 0.015 --pipeline.model.sensor-depth-l1-loss-mult 0.1 --pipeline.model.sensor-depth-freespace-loss-mult 10.0 --pipeline.model.sensor-depth-sdf-loss-mult 6000.0
```

## NeuS / VolSDF Scale and Sharpness (``bias``, ``beta_init``, ``s_val``)

For SDF-based NeuS/VolSDF-style models, a few global parameters control how “thick” or “sharp” the transition band
around the surface is:

- ``bias`` (in ``SDFFieldConfig``) offsets the geometric SDF initialization. With ``geometric-init=True`` and
  ``inside-outside=False`` the SDF MLP starts near ``|x| - bias`` plus a positive offset, because its Softplus(β=100)
  hidden activations are positive at zero (``inside-outside=True`` flips the sign). With two 256-wide hidden layers
  the offset is about 0.22 at the centre: ``bias`` 0.1 starts with no zero crossing, only soft opacity around the
  centre, while 0.3 and 0.5 start with spheres of radius about 0.2 and 0.45.
- ``beta-init`` seeds two different quantities. The VolSDF Laplace density takes it as ``beta``, a width, so smaller
  values start sharper. The NeuS variance network takes it as a log sharpness, ``s_val = exp(10 * beta-init)``, so
  larger values start sharper: 0.1 gives ``s_val`` 2.7 (a band about 0.37 units wide), 0.3 gives 20 (0.05 units). The
  examples in ``sdfstudio-examples.md`` use 0.1 for VolSDF-style models and 0.3 for NeuS-style ones.
- ``s_val`` (logged as a metric in NeuS/DTO models) is the learned NeuS sharpness scalar; it roughly controls how thin
  the NeuS transition band around the zero level set is (thickness ≈ ``1 / s_val`` in SDF units). In a healthy run
  ``s_val`` typically rises from its initialization and then plateaus. Treat it as a diagnostic (is training doing
  something sensible?) rather than a target — a higher ``s_val`` is only better if the rendered images and geometry
  also improve.

## Dataparser-Derived Near/Far Bounds

The Nerfstudio dataparser logs camera-distance bounds after orientation, centering, pose auto-scaling, and
``scale-factor`` have been applied. It also stores those values in ``DataparserOutputs.metadata`` as
``camera_distance_bounds``:

```text
Near plane: <min camera distance>, Far plane: <max camera distance>
```

Surface models can opt into these bounds with:

```bash
--pipeline.model.auto-near-far-plane True
```

When enabled, SDFStudio uses a ``NearFarCollider`` with:

```text
near = max(auto_near_plane_min, metadata_near * auto_near_plane_margin)
far  = max(metadata_far * auto_far_plane_margin, near + 1e-6)
```

The defaults are ``auto-near-plane-margin=0.8``, ``auto-far-plane-margin=1.2``, and
``auto-near-plane-min=0.01``. Explicit near/far overrides still have highest priority: if
``--pipeline.model.overwrite-near-far-plane True`` is set, ``near-plane`` and ``far-plane`` are used instead of
auto bounds.

# Opt-in Training Options

This fork adds the options below to every surface model. `neus-grid` sets the ones its recipe uses; elsewhere each is
off unless set (the object bound: unless the data carries one), so a run without them trains as before. Each entry
gives the flag, what it does, why it exists and what it measured. Unless an entry says otherwise, the measurement is
[mini-mesh](https://github.com/hummat/mini-mesh)'s benchmark on the Blender GT renders `tarian` and
`warrior-horseback`: `neus-grid` on unmasked photos cropped to the object (seed 42), scored in the GT frame against
a control on the same fork. "F@0.1 / F@0.05" is the change in F-score at 0.1 mm / 0.05 mm on the GT surface the
cameras see.

## Object Bound

``nerfstudio-data --object-radius R`` (default 0.8; 0 ignores the bound). Only acts when ``transforms.json`` carries
an ``object_bound`` (centre, half extents and radius in the frames' world coordinates; mini-mesh's
``scripts/object_bound.py`` writes it from the mask hull). The dataparser then centres the object and scales its
radius to ``R`` of the unit sphere the SDF owns, replacing ``scale-factor`` and ``auto-scale-poses``. The ``object``
collider clips each ray to the object's box (padded by 0.05) and the unit sphere, replacing the camera-distance
near/far planes and ``auto-near-far-plane``. ``neus-facto`` draws its first proposal samples uniformly on these short
intervals, and ``extract_mesh.py`` clips the SDF to the bound, since no ray trains the field outside it.

Why: captures put the object at scales up to 2.6x apart in the SDF's sphere, a close capture can leave part of it
outside the sphere, and camera-distance near planes cut visible surface when cameras come close.

Measured (``neus-facto``, 10k steps, foreground fraction 0.75, against the same runs without the bound): ties on
the glossy plastic figure (F@0.1 0.389 vs 0.390), the knight (0.739, inside the control's two-seed range 0.719 to
0.745), gothic_statue (0.779 vs 0.775), figures B and C (held-out mask IoU within 0.001). It wins where the old near
plane cut surface: the plastic typewriter model F@0.1 0.155 vs 0.131 (the old near plane cut 8.7% of its visible
surface), and the knight at 2x
resolution accuracy 0.190 vs 7.216 mm, F@0.1 0.768 vs 0.694. Dropping it on warrior-horseback, a centaur and a
thermos gained 0.4 to 0.6 dB scaled PSNR and no visible geometry. With photo backgrounds on ``neus-facto`` the run
fills the box, since the background field only replaces samples outside the unit sphere; see [Background](#background).

## Background

``--pipeline.model.background {masked,photo}`` (default ``masked``; ``photo`` on ``neus-grid``).

- ``masked``: the object on a plain background (``background-color``). With ``fg_mask`` in the data, the mask loss
  (0.01) pulls the object's rendered opacity onto the mask.
- ``photo``: the unmasked photo. A background model (``background-model mlp`` or ``grid``) renders it behind the
  object and the mask loss is off. ``neus`` renders the background from where each ray leaves the object's box;
  ``neus-facto`` does the same under the object collider, weighted by the transmittance the SDF leaves, and
  otherwise merges background samples outside the unit sphere.

``--pipeline.model.fg-mask-loss-mult`` overrides the mask-loss weight either choice implies.

Where the background is rendered behind the box, it is always opaque: its last sample takes whatever light its density
lets through. Before, the field could become transparent (at a learning rate of 1e-2 its density can collapse within
a few steps, at 5e-4 it grows too slowly), and the SDF then painted the backdrop on walls around the object. On photos
of one miniature on white this happened in 4 of 8 finished runs, and with the opaque background in none of 11.
Tarian and figure B score as before (F@0.1 visible 0.889 in both, held-out mask IoU 0.945 and 0.946). The guarantee
does not cover ``neus-facto`` without the object collider, which merges the background into samples
outside the unit sphere.

Why: under the object bound a ``neus-facto`` background field never saw a sample, so a run on photo backgrounds
painted the background with object density and filled the box.

Measured: on ``neus-grid``, photo backgrounds beat masked photos by F@0.1 +0.033, +0.036 and +0.011 on three GT scenes
(one seed each). On ``neus-facto`` (10k steps, PBR, foreground fraction 0.75, against runs on masked photos), figure C
kept its geometry (held-out mask IoU 0.938 vs 0.944) and gained 0.7 dB scaled PSNR, figure B collapsed (the SDF filled
the box under a tilted sheet, IoU 0.08) and the glossy plastic figure lost geometry (F@0.1 visible 0.418 vs 0.475, IoU
0.794 vs 0.939), so use
``photo`` with ``neus-grid``, not with ``neus-facto``.

## Hull Start

``--pipeline.model.stop-on-fog True`` (default False) ends a training whose surface is still a soft fog at step 2000,
where the warning appears (hash-grid NeuS with ``anneal-end`` of at most 5000), with exit code 86 and without saving.
A script can then start it again with ``hull-init``, as mini-mesh does: a surface that is fog that late tends to stay
one. ``--pipeline.model.stop-on-soft True`` (default False) does the same for every surface the warning is about, fog or
not, with exit code 87 and after saving a checkpoint: mini-mesh then trains again with a normal prior, or goes on from
the checkpoint if it cannot compute one. With both, ``stop-on-fog`` decides about fog.

``--pipeline.model.hull-init True`` (default False) on ``neus-grid``, ``neus`` and ``neus-facto``, with
``hull-mask-tolerance`` (0.1) and ``hull-hold-steps`` (0). Needs ``fg_mask`` in the data and
``sdf-field.inside-outside False``. Before the first step the model carves the object's visual hull from the training
images' masks on a 256^3 grid, turns it into signed distances and fits the SDF to them (1000 Adam steps). The recipe
then runs as usual, and nothing holds the surface to the hull, so concavities can form.

- ``hull-mask-tolerance``: a point leaves the hull when more than this share of the photos, and at least two photos,
  show it outside the mask. A photo whose mask runs into the image border has no say about points outside its frame.
- ``hull-hold-steps N``: in the first ``N`` steps the photos train only the colour and the background, while a loss
  holds the SDF to the hull. Not recommended: in its one test (``tarian``, 8 photos, ``N`` = 2000) the figure was
  lost within 2000 steps after the phase.

Why: from the sphere, the first steps have to find the object's rough shape. With few photos that can fail: the
sharpness falls instead of rising and the object stays fog, or a part of it never appears. SDFleap
([arXiv:2612.08739](https://arxiv.org/abs/2612.08739)) starts from a closed coarse mesh of predicted depths for the
same reason; the hull needs only the masks.

Measured without training: on ``tarian`` and ``warrior-horseback`` at 80, 16 and 8 photos, over 99.9% of the true
surface lies inside the hull or within half a grid cell of it, also with one wrong mask among 8 or 16 photos and four
among 80. The true surface lies 0.5 to 1.5 mm under the hull (median).

Measured on ``neus-grid`` at 16 photos, where the sphere can fail: after 2000 steps ``tarian`` was lost (F@0.1 below
0.3) in 8 of 13 runs from the sphere and in none of 7 from the hull, though one of the 7 lacked the waist. One pair over
10k steps gave F@0.1 0.86 from the hull and 0.03 from the sphere; an older sphere run that found the figure had 0.64.
On ``warrior-horseback`` the gain is not certain: after 2000 steps 0.58 and 0.48 from the hull against 0.42 and 0.52
from the sphere, where the 0.48 lacks the rider's upper body, and after 10k steps 0.86 against 0.80 and 0.87. At 80
photos it brings nothing: 0.913 against 0.917, and no higher score earlier in the training. At 8 photos both figures
are lost from either start.

## Foreground Ray Sampling

``--pipeline.datamanager.train-fg-sample-fraction F`` (default 0) and ``train-fg-sample-band`` (default 0.02 of the
image's longer side). Draws ``F`` of each training batch from the ``fg_mask`` pixels dilated by the band; the rest
stays uniform over the frame, so the mask loss still sees empty space.

Why: a small object in a large frame gets a few percent of the rays (figure B at 1080x1920: 131 to 156 object rays of
4096 per step).

Measured (``neus-facto``, 10k steps, PBR, object bound, 0.75 against uniform rays, F@0.1 visible): warrior-horseback
0.697 vs 0.641 (two seeds), gothic_statue 0.888 vs 0.834 (two seeds), tarian 0.855 vs 0.781. On a thermos it left a
hollow internal shell (chamfer 0.540 vs 0.037 mm); the ``neus`` sampler with fraction 0.75 does not (0.029 and
0.031 mm).

## Error-Weighted Ray Sampling

``--pipeline.datamanager.train-error-sample-fraction F`` (default 0; needs ``train-fg-sample-fraction`` above 0).
Draws ``F`` of the foreground rays from 8x8-pixel cells of the foreground band in proportion to each cell's running
colour error, cells not yet hit first; the rest stay uniform over the band.

Why: rays then gather where the fit is still poor, at edges and fine relief.

Measured: 0.5 at 10k steps, F@0.1 / F@0.05 +0.008 / +0.009 (mean of both scenes); at 20k steps over two seeds
+0.002 / -0.000, normal consistency +0.003. Not a default.

## Warmup-Stable-Decay Schedule

``--optimizers.fields.scheduler.decay-start N`` (default None: the cosine decay starts at ``warm-up-end``); set it on
each optimizer whose scheduler is ``NeuSSchedulerConfig``. The rate holds at full from ``warm-up-end`` to ``N`` and
decays to ``max-steps`` only after it (Hägele et al. 2024, [arXiv:2405.18392](https://arxiv.org/abs/2405.18392)).

Why: one run can branch into several lengths. A run resumed from a checkpoint of the constant phase with
``decay-start`` at that step ends as a run of ``max-steps``.

Measured: a 100k branch matched a plain 100k cosine run on tarian, F@0.1 0.925 vs 0.923.

## Coarse-to-Fine Schedules

One schedule for every surface model (on by default in ``neuralangelo``, ``bakedangelo``, ``neus2`` and
``neus-facto-angelo``, as before):

- ``--pipeline.model.enable-progressive-hash-encoding True`` with ``level-init`` (default 4) and ``steps-per-level``
  (default 5000; 10000 on ``neus-facto`` and ``neus-facto-angelo``). Training starts with the first ``level-init`` hash levels and
  switches level ``l`` on at step ``(l - 1) * steps-per-level``; switched-off levels feed zeros to the SDF network.
  The level mask is saved with the checkpoint, so a run that stops before its last level is evaluated and exported
  with the levels it trained. Needs ``sdf-field.encoding-type hash``.
- ``--pipeline.model.enable-numerical-gradients-schedule True`` (needs ``sdf-field.use-numerical-gradients``): the
  finite-difference step follows the finest active level's cell size (``neuralangelo`` and ``neus2`` keep their
  published step and clamps, which differ from the other models').
- ``--pipeline.model.curvature-loss-multi W`` with ``enable-curvature-loss-schedule`` and
  ``curvature-loss-warmup-steps`` (default 5000; 20000 on ``neus-facto`` and ``neus-facto-angelo``): a curvature penalty that warms up
  linearly and then shrinks with the finest active cell size.

Why: Neuralangelo's coarse-to-fine optimization (Li et al. 2023).

Measured at 10k steps on ``neus-grid``, ``level-init 4``, F@0.1 / F@0.05: 100 steps per level tarian -0.011 / -0.015,
warrior-horseback -0.006 / -0.000; 300 steps per level tarian -0.024 / -0.037, warrior-horseback -0.019 / -0.031. On
``neuralangelo`` (a knight, 20k steps), plain numerical gradients reached F@0.1 0.975 and the coarse-to-fine schedule
0.883, and the curvature loss changed nothing measurable (0.885 vs 0.883). Not recommended for object captures.

## Beta Annealing

``--pipeline.model.use-anneal-beta True`` (default False; True in ``bakedsdf``, ``bakedsdf-mlp``, ``bakedangelo`` and
``neus-facto-angelo``, as before) with ``beta-anneal-init`` (0.05), ``beta-anneal-end`` (0.0002) and
``beta-anneal-max-num-iters`` (1000000; the BakedSDF methods set their own values). ``beta`` is the width of the
SDF-to-opacity conversion: the Laplace scale of the VolSDF methods and ``1 / s_val`` of the NeuS methods. By default it
is learned. With this option it follows BakedSDF's schedule from ``beta-anneal-init`` to ``beta-anneal-end`` and the
optimizer leaves it alone. Set ``beta-anneal-max-num-iters`` to the length of your run: under the default of one
million steps, a 10k run ends at a ``beta`` of 0.007. The UniSurf methods refuse the option, since their slope is fixed.

Why: a learned ``beta`` can stall at a soft surface, and BakedSDF ([arXiv:2302.14859](https://arxiv.org/abs/2302.14859))
schedules it instead.

Leave it off for ``neus-grid``. We ran the schedule over the full 10k steps on two rendered figures with ground truth
(one seed, F-score on the visible surface at 0.1 / 0.05 mm):

| ``beta`` | tarian | warrior-horseback |
| --- | --- | --- |
| learned (default) | 0.889 / 0.824 | 0.917 / 0.814 |
| annealed to 0.001 | 0.878 / 0.800 | 0.903 / 0.758 |
| annealed to 0.0002 | no surface | no surface |

With the default ``beta-anneal-end`` of 0.0002 both runs lost the object, and marching cubes returned an empty mesh. If
you anneal a short run, set a larger end value.

## Traced Occlusion on NeuS

``--pipeline.model.pbr-occlusion True`` (default False; needs ``--pipeline.model.sdf-field.appearance pbr``), with
``pbr-occlusion-diffuse-directions`` (4), ``pbr-occlusion-steps`` (16), ``pbr-occlusion-offset`` (0.02) and
``pbr-occlusion-hit-eps`` (0.005). NeRO-style deferred shading on ``neus``, ``neus-grid`` and ``neus-facto``: the SDF is
sphere traced from each ray's surface point along the reflection and a few hemisphere directions, and occluded
fractions take light from an indirect-light MLP. With an object bound, a traced ray stops where the bound ends,
since the SDF is not fitted outside it, and a step that leaves the region no longer counts as a hit.

Why: without occlusion, cavities and self-shadowing can only be explained by a darker base colour or by moving the
surface (NeRO, Liu et al. 2023).

Measured at 10k steps on ``neus-grid``, F@0.1 / F@0.05: tarian +0.000 / +0.002; warrior-horseback
+0.001 / +0.011, normal consistency +0.010, accuracy p90 0.283 to 0.167 mm (horseback's F@0.05 moves up to 0.02
between seeds, so the F gain is within noise); the glossy plastic figure, against its own same-seed control, -0.007 / -0.005, beyond its
seed spread of about 0.001. Ties or mixed results.

## Clipped-Highlight RGB Loss

``--pipeline.model.rgb-clip-level L`` (default None, every surface model). Ground-truth channels at or above ``L``
count as clipped: the rgb loss there penalises a prediction only while it is below ``L``. See
[RGB Loss](#rgb-loss).

Why: on glossy captures a saturated highlight otherwise pulls the specular lobe down to the clip value, and the
remaining error leaks into geometry or base colour.

Measured at 10k steps with ``L`` 0.98, F@0.1 / F@0.05: glossy plastic figure -0.001 / +0.001 against its own same-seed control, a tie.
Not run on tarian or warrior-horseback, where no object pixel clips.

# Metrics

During training and evaluation, SDFStudio logs several scalar **metrics** alongside the losses. They are populated via
`metrics_dict` / `get_image_metrics_and_images` and typically appear as `Train Metrics Dict/<name>` and
`Eval Metrics Dict/<name>`.

## Image Quality Metrics

These measure agreement between rendered images and ground truth but are not added directly to the optimization loss.

| Metric / log key(s) | Role | Interpretation |
| --- | --- | --- |
| `psnr`, `opsnr` | Peak signal‑to‑noise ratio between rendered and ground‑truth RGB (`opsnr` for DTO occupancy RGB). | Higher is better. In a healthy run PSNR increases and then plateaus; further training past the plateau has diminishing returns. |
| `ssim` | Structural Similarity Index between rendered and ground‑truth images. | In `[0,1]`; closer to 1 is better and more sensitive to structural artefacts than PSNR. |
| `lpips`, `olpips` | Learned Perceptual Image Patch Similarity (`olpips` for DTO occupancy RGB). | Lower is better. Complements PSNR/SSIM, especially in textured or glossy scenes. |

Prefer PSNR / SSIM / LPIPS over raw training losses when comparing methods or hyperparameters.

## NeuS / VolSDF / DTO Internal Scalars

NeuS‑ and VolSDF‑style methods expose additional scalars that help diagnose whether the SDF and sampling behave
sensibly.

| Metric / log key(s) | Role | Interpretation / healthy trend |
| --- | --- | --- |
| `s_val` | NeuS / DTO sharpness scalar from the deviation network. | Approximate inverse thickness of the NeuS transition band; should rise from its initialization and then plateau. See the scale/sharpness section above. |
| `inv_s` | Reciprocal of `s_val` (transition‑band thickness). | Mirrors `s_val`: typically decays quickly and then flattens at a small positive value. |
| `curvature_loss_multi` | Effective curvature‑loss multiplier after scheduling. | Starts near zero, warms up, and may slowly decay. Explains trends in `curvature_loss`. |
| `numerical_gradients_delta` | Finite‑difference step size used for numerical gradients / curvature. | Scheduled to decrease over training: larger early (robust gradients), smaller later (sharper detail). |
| `activated_encoding` | Mean of the hash‑encoding mask ∈ `[0,1]` (fraction of active grid features). | With progressive hash encoding enabled it should step up as more levels are activated; a flat line means the schedule has finished or is disabled. |
| `distortion` | Raw distortion metric backing `distortion_loss`. | If `distortion_loss` is enabled but `distortion` remains very high, ray sampling is still multi‑modal or smeared. |
| `delta` | UniSurf sampler band width (`sampler.delta`). | Shrinks as training focuses more tightly around the surface; large, non‑decreasing values indicate difficulty localizing the surface. |
| `beta`, `alpha` | VolSDF / DTO Laplace density scale (`beta`) and its inverse (`alpha = 1 / beta`). | Control how “soft” the SDF→density mapping is. Very large `beta` means a thick transition band; extremely small `beta` can make training brittle. |
| `eikonal_loss_mult` | Current eikonal‑loss multiplier (for BakedSDF schedules). | Grows from `eikonal_loss_mult_start` to `*_end`; distinguishes real eikonal spikes from changes in weighting. |

In practice:

- Use `psnr` / `ssim` / `lpips` together with qualitative renders to decide whether a run is “good”.
-, When geometry looks noisy despite good image metrics, inspect `eikonal_loss`, `curvature_loss`, `distortion_loss`
  and their associated metrics above before inventing new losses.

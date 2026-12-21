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

If Structure-from-Motion (SfM) poses are wrong, geometry will be wrong regardless of BRDF settings.

- Use a stronger SfM pipeline (e.g. exhaustive matching, Glomap, HLoc, VGGSfM) appropriate for your data.
- Where available, enable camera optimization in the SDFStudio config to refine poses during training, e.g.:

```bash
sdf-train neus sdfstudio-data --data YOUR_DATA \
  --pipeline.datamanager.camera-optimizer.mode SO3xR3 \
  --pipeline.datamanager.camera-optimizer.optimizer.lr 1e-4 \
  --pipeline.datamanager.camera-optimizer.scheduler.lr-final 1e-5 \
  --pipeline.datamanager.camera-optimizer.scheduler.max-steps 5000
```

### 2. Robust BRDF Settings for SDF Fields

For SDF-based methods (`neus`, `neus-facto`, `volsdf`, `geo-neus`, etc.), the following `SDFFieldConfig` flags
improve geometry on reflective or weakly textured surfaces by giving the color MLP better cues.

#### BRDF Flag Reference

All flags are set via `--pipeline.model.sdf-field.<flag-name>`.

| Flag | Default | Description |
|------|---------|-------------|
| `use-diffuse-color` | False | Separates view-independent diffuse (albedo) from view-dependent specular. Adds a diffuse head that sees only geometry features. |
| `use-specular-tint` | False | Learns RGB tint for specular component. Needed for colored reflections (metals). Plastic/dielectric should leave this off. |
| `use-reflections` | False | Encodes reflection direction (not just view direction) for the color MLP. Improves specular highlight placement. |
| `use-n-dot-v` | False | Provides cos(angle) between normal and view as explicit input. Helps with Fresnel-like rim effects. Cheap, almost always beneficial. |
| `enable-pred-roughness` | False | Predicts per-point roughness in [0,1]. Used to blend view/reflection encodings (rough=view, smooth=reflection). |
| `roughness-blend-space` | "encoding" | How to blend view/reflection when roughness is enabled. "encoding" blends encoded features; "direction" blends raw directions then encodes. |
| `use-roughness-in-color-mlp` | False | Pass roughness as extra input to color MLP. Useful for mixed-material scenes where specular behavior varies. |
| `use-fresnel-term` | False | Computes Schlick Fresnel and passes to color MLP. Alternative to `use-n-dot-v` with more physical basis. |
| `specular-exclude-geo-features` | False | Removes geometry features from specular MLP input. Forces specular to be purely view-dependent; all spatial color goes through diffuse. |
| `use-roughness-gated-specular` | False | Multiplies specular by (1 - roughness). Rough surfaces get less specular contribution. Requires `enable-pred-roughness` and `use-diffuse-color`. |
| `learned-specular-scale` | False | Learns per-point specular intensity instead of fixed 0.5. Requires `use-diffuse-color`. |
| `color-model` | "mlp" | "pbr" replaces the colour MLP and the flags above with a metallic-roughness material (base colour, roughness, metallic) lit by one learned environment light (split-sum image-based lighting). Texture export then writes the base colour, and roughness and metallic into the ORM map. |

With `color-model pbr`, two model options (`--pipeline.model.<flag-name>`) keep lighting out of the base colour. `pbr-ndf-specular-loss-mult` (neus-facto) is the PBR-NeRF specular loss (Wu et al., CVPR 2025); with this shading it reduces to a penalty on the diffuse lobe, and the paper's settings correspond to about 6e-4 (synthetic) and 1.2e-5 (DTU). `pbr-occlusion` (neus and neus-facto) re-shades each ray's surface point NeRO-style: the SDF is sphere traced along the reflection and a few hemisphere directions, and occluded fractions take light from an indirect-light MLP, so cavities and self-shadowing need no darker base colour. With an object bound, a traced ray stops where the bound ends, since the SDF is not fitted outside it. It follows NeRO (Liu et al., SIGGRAPH 2023) and targets recesses and self-shadowed surface that plain PBR shading can only explain with a darker base colour or dented geometry.

#### Recommended Configurations (Copy/Paste)

The full command recipes (including a few practical “proxy PBR” BRDF flag sets) live in `docs/sdfstudio-examples.md`.
This page focuses on what each flag does and how the losses behave.

#### Roughness Regularization (Ref-NeRF-style)

When using `enable-pred-roughness`, these regularizers can help the network learn sensible roughness values:

| Loss | Flag | Description | Suggested Value |
|------|------|-------------|-----------------|
| Orientation | `--pipeline.model.orientation-loss-mult` | Penalizes backfacing normals on visible surfaces (Ref-NeRF-style). | `1e-4` (start) |
| Roughness sparsity | `--pipeline.model.roughness-sparsity-loss-mult` | L1 penalty on the *rendered* roughness mean. See warning below. | `0` (default); try `1e-4`–`1e-3` |

**Warning: Roughness sparsity conflicts with roughness gating.**

`roughness-sparsity-loss-mult` should NOT be used with `use-roughness-gated-specular=True` (which most
recommended configs above use). With roughness gating, the formula is `specular * (1 - roughness)`, so
roughness=0 means **full** specular. The L1 penalty drives roughness to zero everywhere (satisfies the
penalty while keeping full specular), collapsing roughness. If you see roughness go to 0 and ORM maps
turn solid red, this is why.

**When to use each:**
- `use-roughness-gated-specular=True` (recommended for most scenes): Use orientation loss only. The gating
  itself provides regularization by giving roughness a structural role.
- `use-roughness-gated-specular=False` (e.g., metals with `use-specular-tint`): Roughness sparsity loss
  can help prevent the network from setting roughness=1 everywhere to disable the reflection encoding.

Example for configs using roughness gating (plastic, glossy, mixed):

```bash
--pipeline.model.orientation-loss-mult 1e-4
```

Example for configs NOT using roughness gating (metals):

```bash
--pipeline.model.orientation-loss-mult 1e-4 \
--pipeline.model.roughness-sparsity-loss-mult 1e-4
```

Note: Ref-NeRF also uses a roughness smoothness prior (TV loss on roughness). This is not implemented here
because SDFStudio uses random ray sampling, making spatial neighbor computation non-trivial.

#### Notes

- These flags only affect the *appearance* model; SDF geometry is still learned from color + regularizers, but the
  gradient signal is often more geometry-friendly when view-dependent effects are properly modeled.
- `use-n-dot-v` is cheap and generally safe to keep enabled whenever you care about good geometry.
- `specular-exclude-geo-features` is recommended for scenes with uniform specular behavior (single material). It
  forces all color variation through the diffuse branch, preventing albedo from leaking into specular.
- `use-roughness-gated-specular` provides a clean physical prior: rough surfaces should have less specular. This
  helps the network converge to sensible roughness values. See the Roughness Regularization section for which
  losses to combine with it.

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

  Any surface model takes it with the default datamanager too, whose batches mix rays from many images. The model
  then keeps the grayscale training images on the GPU and warps each ray's patch into the
  `--pipeline.model.patch-warp-num-sources` (6) views nearest to its own around the scene's focus, starting at step
  `--pipeline.model.patch-warp-start-step` (2000), once a surface has formed. `--pipeline.model.patch-warp-max-rays`
  caps the rays per batch it scores. Distortion is ignored: the warp assumes pinhole cameras.

- **Monocular priors (MonoSDF-style)**  
  When you have precomputed mono normals / depth, enable `mono_normal_loss_mult` and/or `mono_depth_loss_mult` to
  stabilize large, weakly textured regions. `bakedsdf` and `bakedangelo` read them too.

- **Sparse SfM point constraints**  
  For scenes with reliable sparse points, use `sparse_points_sdf_loss_mult > 0` so the SDF is directly constrained at
  those locations.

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
| `curvature_loss` | Penalizes SDF curvature (second derivatives) to suppress wiggly, high‑frequency surfaces. | `--pipeline.model.curvature-loss-multi`, plus schedules in NeuS‑facto / Neuralangelo configs. |
| `distortion_loss` | Mip‑NeRF‑style penalty on stretched / multi‑modal depth distributions along a ray. | `--pipeline.model.distortion-loss-mult`. |
| `s3im_loss` | Patch‑level perceptual / structural loss on RGB (S3IM). | `--pipeline.model.s3im-loss-mult`. |
| `normal_smoothness_loss` | Encourages neighbouring normals to be similar (UniSurf / DTO smoothness). | `--pipeline.model.smooth-loss-multi` (UniSurf / DTO). |
| `orientation_loss` | Ref‑NeRF prior that encourages visible normals to roughly face the camera. | `--pipeline.model.orientation-loss-mult`. |
| `fg_mask_loss`, `sky_loss`, `osky_loss` | Aligns accumulated opacity with foreground / sky masks. | `--pipeline.model.fg-mask-loss-mult` (and fixed multipliers in DTO / NeuS‑Acc). |
| `depth_loss` | MonoSDF scale‑and‑shift‑invariant monocular depth consistency. | `--pipeline.model.mono-depth-loss-mult`. |
| `normal_loss` | MonoSDF monocular normal consistency. | `--pipeline.model.mono-normal-loss-mult`. |
| `patch_loss` | Geo‑NeuS multi‑view photometric consistency over warped patches (NCC). | `--pipeline.model.patch-warp-loss-mult`, `--pipeline.model.patch-size`, `--pipeline.model.topk`, `--pipeline.model.patch-warp-num-sources`, `--pipeline.model.patch-warp-start-step`, `--pipeline.model.patch-warp-max-rays`. |
| `sensor_l1_loss`, `sensor_freespace_loss`, `sensor_sdf_loss` | RGB‑D supervision: L1 depth, free‑space loss, and truncated SDF loss from sensor depth. | `--pipeline.model.sensor-depth-*` flags. |
| `sparse_sfm_points_sdf_loss` | Constrains SDF to be near zero at sparse COLMAP points. | `--pipeline.model.sparse-points-sdf-loss-mult`. |
| `tvl_loss` | Total‑variation regularizer on periodic feature volumes. | `--pipeline.model.periodic-tvl-mult`. |

Use this table to quickly map WandB/TensorBoard curves back to their role and the corresponding CLI flags. The
subsections below provide more detailed explanations and example commands.

## RGB Loss

We use the L1 loss for the RGB loss to supervise the volume rendered color at each ray. This is the default for all models.

For dark or black surfaces that come out with holes, `--pipeline.model.rgb-loss-type RelativeL1` divides each error by the detached prediction plus `rgb-relative-eps` (RawNeRF), so dark pixels weigh more.

`--pipeline.model.rgb-clip-level L` (off by default) treats ground-truth channels at or above `L` (sRGB in [0, 1]) as clipped highlights that only bound the radiance from below: there the rgb loss penalises a prediction only while it is below `L`. The rendered colour is clamped to 1, so `L` = 1.0 changes nothing; set it where the camera's highlights start to saturate, e.g. 0.98 (250/255). It targets glossy captures, where a saturated highlight otherwise pulls the specular lobe down to the clip value and the remaining error leaks into geometry or base colour.

## Mask Loss

The (optional) mask loss can be helpful to separate the foreground object from the background. However, it requires additional masks as inputs. For example, in NeuralReconW, a segmentation network can be used to predict the sky region and the sky segmentation can be used as a label for the mask loss. The mask loss is used by default if masks are provided in the dataset. You can change the weight for the mask loss via:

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

`--pipeline.model.mono-normal-dark-gamma` (try 1 to 2) scales the prior's weight by (1 - Y)^gamma, with Y the luminance of the pixel, so the prior leads on dark surfaces and photometry on bright ones.

`--pipeline.model.mono-normal-decay-start S --pipeline.model.mono-normal-decay-end E` keeps the normal loss at its full weight up to step S, then lowers it linearly to 0 at step E and holds it there (E = 0, the default, keeps the weight constant). The prior then shapes the surface early and photometry alone refines it late. Motivation: a constant 0.05 helped a real scan but cost a synthetic figure its fine detail (F@0.1 0.975 to 0.866) and smoothed small studs, as Marigold normals on such figures are off by a median of 18 to 28 degrees against ground truth, and more where the image shows texture or shading edges. Ending the decay at NeuS's `anneal-end` (e.g. 0 to 5000 of 10000 steps) leaves the sharp phase of training to the photometric loss.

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

| prior and weight | steps | tarian | warrior-horseback | c3po |
|---|---|---|---|---|
| `moge3`, 0.064 | 10k | +0.011 / +0.014 (seed 7: +0.015 / +0.019) | +0.015 / +0.026 | +0.003 / +0.003 |
| `moge3`, 0.064 | 20k | +0.006 / +0.007, +0.007 / +0.009 | +0.008 / +0.010, +0.007 / +0.012 | |
| `metric3d`, 0.064 | 10k | -0.004 / -0.004 | +0.010 / +0.010 | |
| `marigold`, 0.05 | 10k | +0.000 / +0.000 | +0.010 / +0.015 | |
| `marigold`, 0.05 | 20k | -0.003 (F@0.1) | +0.007 / +0.009 | |
| `marigold`, 0.05, no decay | 10k | -0.024 / -0.060 | -0.088 / -0.180 | |

Rows without a seed use seed 42. The 20k rows hold one comparison each against controls at seeds 42 and 7, and the controls' seed spread is 0.002 to 0.004 F@0.1. c3po is a real capture of black glossy plastic. On warrior-horseback at 10k, `moge3` also raises normal consistency by 0.018 and lowers the 90th-percentile accuracy from 0.283 to 0.126 mm. A weight that followed image texture lost as well.

Against the reference normals on the training frames, MoGe-3 has a median angular error of 17.2, 14.1 and 21.6 degrees (tarian, warrior-horseback, c3po) and Marigold 23.2, 18.3 and 22.7. Inside tarian's deep recesses every model we tried is off by 36 to 44 degrees, which we take as the reason a constant weight costs fine detail.

The script lists its dependencies as uv inline metadata (diffusers for Marigold, MoGe at a pinned commit, mmengine and timm for Metric3D's torch.hub code, also at a pinned commit), so `uv run` installs them into an environment of its own. The first run of a model downloads its weights, about 5 GB each. Licences of the weights:

- MoGe-3 (`microsoft/moge-3-vitg`): [CC BY-NC-SA 4.0](https://huggingface.co/microsoft/moge-3-vitg), non-commercial use only. The MoGe code is [MIT](https://github.com/microsoft/MoGe/blob/main/LICENSE), its DINOv2 modules Apache 2.0.
- Metric3D v2 (`JUGGHM/Metric3D` on Hugging Face): the weights repo states no licence. The code is [BSD 2-Clause](https://github.com/YvanYin/Metric3D/blob/main/LICENSE), and the [README](https://github.com/YvanYin/Metric3D#license-and-contact) asks for commercial inquiries to go to the authors. `moge3` uses both models, so its terms are MoGe-3's plus this.
- Marigold (`prs-eth/marigold-normals-v1-1`, also `prs-eth/marigold-iid-appearance-v1-1` for `iid`): [CreativeML Open RAIL++-M](https://huggingface.co/prs-eth/marigold-normals-v1-1), which allows commercial use under its use restrictions. The code is [Apache 2.0](https://github.com/prs-eth/Marigold/blob/main/LICENSE.txt). Marigold is the choice where the MoGe-3 terms rule a use out.

## Intrinsic-Image Priors

With `iid_path` in the frames (`scripts/datasets/mono_priors.py iid`), the nerfstudio dataparser loads Marigold-IID albedo, roughness and metallic maps. `--pipeline.model.iid-albedo-loss-mult` pulls the rendered base colour (the field's `diffuse` output) towards the albedo after matching its per-channel gain, since the base colour's scale is tied to the unknown light; `iid-roughness-loss-mult` and `iid-metallic-loss-mult` pull the rendered roughness and metallic towards theirs. Each is an L1 over the pixels the prior marks valid.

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

This fork adds the options below. Each is off unless set (the object bound: unless the data carries one), so a run
without them trains as before. Each entry gives the flag, what it does, why it exists and what it measured. Unless an
entry says otherwise, the measurement is
[mini-mesh](https://github.com/hummat/mini-mesh)'s benchmark on the Blender GT renders `tarian` and
`warrior-horseback`: the grid photo recipe (`neus` with mini-mesh's `neus-grid-fast` config, foreground fraction
0.75, unmasked photos, seed 42), scored in the GT frame against a control on the same fork. "F@0.1 / F@0.05" is the
change in F-score at 0.1 mm / 0.05 mm on the GT surface the cameras see.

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
c3po (F@0.1 0.389 vs 0.390), the knight (0.739, inside the control's two-seed range 0.719 to 0.745), gothic_statue
(0.779 vs 0.775), Gandalf and Guard (held-out mask IoU within 0.001). It wins where the old near plane cut surface:
the typewriter F@0.1 0.155 vs 0.131 (the old near plane cut 8.7% of its visible surface), and the knight at 2x
resolution accuracy 0.190 vs 7.216 mm, F@0.1 0.768 vs 0.694. Dropping it on warrior-horseback, a centaur and a
thermos gained 0.4 to 0.6 dB scaled PSNR and no visible geometry. With photo backgrounds on ``neus-facto`` the run
fills the box, since the background field only replaces samples outside the unit sphere; see the next entry.

## Background Past the Object Box

``--pipeline.model.background-past-object True`` (``neus-facto``; needs the object collider and a background model).
Rays end at the object's box; the background field renders from where each ray leaves the box to ``far-plane-bg``,
weighted by the transmittance the SDF leaves. Off, the remainder is ``background-color``, which suits cut-outs.

Why: under the object bound the background field never sees a sample, so a run on photo backgrounds paints the
background with object density and fills the box.

Measured (``neus-facto``, 10k steps, PBR, foreground fraction 0.75, photo backgrounds with mask loss off, against
cut-out runs): Guard kept its geometry (held-out mask IoU 0.938 vs 0.944) and gained 0.7 dB scaled PSNR; Gandalf
collapsed (the SDF filled the box under a tilted sheet, IoU 0.08); c3po lost geometry (F@0.1 visible 0.418 vs 0.475,
IoU 0.794 vs 0.939). Nothing isolates the flag from the photo-background recipe, which lost to the grid recipe:
the ``neus`` model already renders the background from each ray's exit from the box.

## Foreground Ray Sampling

``--pipeline.datamanager.train-fg-sample-fraction F`` (default 0) and ``train-fg-sample-band`` (default 0.02 of the
image's longer side). Draws ``F`` of each training batch from the ``fg_mask`` pixels dilated by the band; the rest
stays uniform over the frame, so the mask loss still sees empty space.

Why: a small object in a large frame gets a few percent of the rays (Gandalf at 1080x1920: 131 to 156 object rays of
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

## Coarse-to-Fine Hash Levels

``--pipeline.model.enable-progressive-hash-encoding True`` with ``--pipeline.model.level-init`` (default 4) and
``--pipeline.model.steps-per-level`` (default 5000), now on every NeuS model (on by default in ``neuralangelo``,
``neus2`` and ``neus-facto-angelo``, as before). Training starts with the first ``level-init`` hash levels and
switches level ``l`` on at step ``(l - 1) * steps-per-level``; switched-off levels feed zeros to the SDF network.
The level mask is saved with the checkpoint, so a run that stops before its last level is evaluated and exported
with the levels it trained. Needs ``sdf-field.encoding-type hash``.

Why: Neuralangelo's coarse-to-fine optimization (Li et al. 2023).

Measured at 10k steps, ``level-init 4``, F@0.1 / F@0.05: 100 steps per level tarian -0.011 / -0.015,
warrior-horseback -0.006 / -0.000; 300 steps per level tarian -0.024 / -0.037, warrior-horseback -0.019 / -0.031.

## Grid Encoding Learning Rate

``--pipeline.model.encoding-lr LR`` (default None, every NeuS model). The SDF field's grid encoding trains at
``LR``, the rest of the field at the fields optimizer's rate; both are param groups of that optimizer, so its
scheduler scales both.

Why: the grid recipe trains the whole field at 1e-2, a hash grid's rate, which may be too fast for the SDF and colour
MLPs; this lets them run slower while the grid keeps its rate.

Measured at 10k steps, grid at 1e-2, F@0.1 / F@0.05: MLPs at 1e-3, tarian -0.006 / -0.009, warrior-horseback
-0.011 / -0.023; MLPs at 3e-3, tarian -0.007 / -0.008, warrior-horseback -0.002 / -0.004.

## Multi-View Patch Warping on Mixed Batches

``--pipeline.model.patch-warp-loss-mult W`` (default 0) on any surface model with the default datamanager, with
``--pipeline.model.patch-warp-num-sources`` (6), ``--pipeline.model.patch-warp-start-step`` (2000),
``--pipeline.model.patch-warp-max-rays`` (0, all), ``patch-size`` and ``topk``. The Geo-NeuS NCC loss (see
[Multi-view Photometric Consistency](#multi-view-photometric-consistency)) for batches that mix rays from many
images: each ray's patch is warped from its own image into its nearest source views through the plane tangent to
the surface it hits, and the ``topk`` best NCC scores per patch enter the loss.

Why: photometric consistency across views should pull the surface onto the image detail that colour alone fits
with a shifted surface. A check against the GT says it cannot here: on the GT's own tangent plane shifted along its
normal, the NCC minimum sits at the true surface for only 5% (recess), 8% (concave), 12% (relief) and 23% (open
textured) of samples. In concavities it falls outward, and on warrior-horseback's open surface it is flat within
0.025 mm, where one pixel is 0.091 mm. A 5x5 patch does not move the minimum.

Measured at 10k steps, against the same recipe with every option off, F@0.1 / F@0.05: weight 0.03, tarian -0.021 /
-0.023, warrior-horseback -0.009 / -0.013 (normal consistency +0.009, accuracy p90 0.283 to 0.239 mm, a gain on
surface no camera sees); weight 0.1, tarian -0.040 / -0.055, warrior-horseback -0.041 / -0.106. Untested: a later
start (``--pipeline.model.patch-warp-start-step 8000``).

## Traced Occlusion on NeuS

``--pipeline.model.pbr-occlusion True`` (default False; needs ``--pipeline.model.sdf-field.color-model pbr``), with
``pbr-occlusion-diffuse-directions`` (4), ``pbr-occlusion-steps`` (16), ``pbr-occlusion-offset`` (0.02) and
``pbr-occlusion-hit-eps`` (0.005). The NeRO-style deferred shading described under
[Robust BRDF Settings](#2-robust-brdf-settings-for-sdf-fields), now on ``neus`` as well as ``neus-facto``: the SDF is
sphere traced from each ray's surface point along the reflection and a few hemisphere directions, and occluded
fractions take light from an indirect-light MLP. With an object bound, a traced ray stops where the bound ends,
since the SDF is not fitted outside it, and a step that leaves the region no longer counts as a hit.

Why: without occlusion, cavities and self-shadowing can only be explained by a darker base colour or by moving the
surface (NeRO, Liu et al. 2023).

Measured at 10k steps on the ``neus`` grid recipe, F@0.1 / F@0.05: tarian +0.000 / +0.002; warrior-horseback
+0.001 / +0.011, normal consistency +0.010, accuracy p90 0.283 to 0.167 mm (horseback's F@0.05 moves up to 0.02
between seeds, so the F gain is within noise); c3po, against its own same-seed control, -0.007 / -0.005, beyond its
seed spread of about 0.001. Ties or mixed results.

## Clipped-Highlight RGB Loss

``--pipeline.model.rgb-clip-level L`` (default None, every surface model). Ground-truth channels at or above ``L``
count as clipped: the rgb loss there penalises a prediction only while it is below ``L``. See
[RGB Loss](#rgb-loss).

Why: on glossy captures a saturated highlight otherwise pulls the specular lobe down to the clip value, and the
remaining error leaks into geometry or base colour.

Measured at 10k steps with ``L`` 0.98, F@0.1 / F@0.05: c3po -0.001 / +0.001 against its own same-seed control, a tie.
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

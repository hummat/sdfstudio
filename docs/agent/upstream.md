# Upstream Branch Audit

What the upstream (`autonomousvision/sdfstudio`) branches `angelo` and `speedup` hold, compared with this fork at
v0.12.0 ([#14](https://github.com/hummat/sdfstudio/issues/14)). Upstream's `master` (370902a) is part of our history.

## `angelo`

Nothing to port. Upstream squashed all 29 commits into its master as 0dff7bd (#134), which we have; the branch tip and
that commit differ only in nine lines of the methods docs. The table shows where each commit lives now.

| Commit | Change | Status here |
| --- | --- | --- |
| d904cbb | Empty the CUDA cache before eval | Have, `pipelines/base_pipeline.py` |
| 605ba6f | Load high-res DTU images | Have, `sdfstudio_dataparser.py`, plus high-res masks |
| 9059b2f | AdamW | Have, `engine/optimizers.py` |
| f50d2b1 | Multi-step schedule with warmup | Have, `engine/schedulers.py` |
| b9b6dfd | Background model for BakedSDF | Have, `models/bakedsdf.py` |
| e34a959 | Configurable beta annealing for BakedSDF | Superseded: one schedule in `models/base_surface_model.py` for every surface model (#11) |
| c54652a | `accumulate_grad_steps` | Have, `engine/trainer.py` |
| 1de246e | Numerical gradients | Have, `fields/sdf_field.py` |
| 8866927 | Configurable hash encoding | Have, `fields/sdf_field.py` |
| a7f79c6 | Optional position encoding | Have, `fields/sdf_field.py` |
| 898120b | Mask over the hash levels | Have, and saved with the checkpoint since 0.12.0 |
| cef4794 | `neuralangelo` | Have; its schedules moved to the base surface model |
| 08f0971 | `bakedangelo` | Have; its schedules moved to the base surface model |
| cd84a24 | Typo | Have |
| ee27d99 | Defaults of `neuralangelo` and `bakedangelo` | Have, `configs/method_configs.py` |
| c940c4b | Multi-GPU memory leak | Have, `scripts/train.py` and `fields/nerfacto_field.py` |
| 8cc5a9c | Disable the nuScenes dataparser | Have |
| 6208733 | Proposal network shared with the background model | Have; ours also keeps the object's own opacity for the mask loss |
| 6faa96f | Use all images, return transform and scale | Have, `nerfstudio_dataparser.py` |
| a2afb8a | Zip-NeRF interlevel loss | Have, `model_components/losses.py` |
| 89c1e04 | Use it in `neus-facto` | Have, `models/neus_facto.py` |
| 6ebedce | Proposal samples for the background in `neus-facto` | Have, `models/neus_facto.py` |
| 6662fbd | No uniform initial sampler in `neus-facto` | Have; uniform only under the object bound |
| 40d6f4a | Beta annealing for `neus-facto` | Superseded, same as e34a959 |
| 4c06a8c | `neus-facto-angelo` | Have; its schedules moved to the base surface model |
| c2b3e79 | Defaults of `bakedangelo` | Have |
| ff5b02c | Typo | Have |
| 23ff136 | Defaults of `neus-facto-angelo` | Have |
| 373dbe2 | README news | Have |

## `speedup`

One commit on top of upstream's master, 9c2b739 "forward foreground/background field when necessary", never merged.
It holds five separate changes:

| Change | Verdict | Reason |
| --- | --- | --- |
| Evaluate the SDF field only inside the unit sphere in BakedSDF with a background model | Worth doing, but not as written | See below |
| `sampled_sdf`: `permute(1, 2, 0)` becomes `transpose(0, -1)` | Do not port | Right only for the flat samples of the change above. On our (6, rays, samples) tensor it swaps rays with samples and scrambles the curvature loss |
| `bakedangelo` at half the steps (500k) and 32 surface samples | Not worth it | A change of defaults without a measurement; flags reach the same settings |
| Detach outputs in chunked eval | Have | Our chunked eval runs under `torch.no_grad()` and moves the outputs to the CPU |
| Metric for the share of samples inside the sphere | Not worth it alone | Only useful together with the first change |

The first change saves real work, since with a background model the SDF of every sample outside the sphere is computed
and then replaced. The upstream version fills all field outputs outside the sphere with ones, gradients included, so
the eikonal loss averages in a constant for each skipped sample and its effective weight drifts with their share. It
also covers BakedSDF only. A port needs losses that ignore the skipped samples, the same path in `neus-facto`, and a
benchmark, since it removes the eikonal regularisation outside the sphere.

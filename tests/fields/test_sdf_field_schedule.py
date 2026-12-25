"""Coarse-to-fine hash levels on the PyTorch hash grid (CPU)."""

from __future__ import annotations

import torch

from sdfstudio.fields.sdf_field import SDFField, SDFFieldConfig, active_hash_levels

LEVEL_INIT = 2
STEPS_PER_LEVEL = 100
FEATURES_PER_LEVEL = 2


def make_field() -> SDFField:
    config = SDFFieldConfig(
        use_grid_feature=True,
        num_levels=4,
        base_res=4,
        max_res=32,
        log2_hashmap_size=10,
        hash_features_per_level=FEATURES_PER_LEVEL,
        num_layers=2,
        hidden_dim=16,
        geo_feat_dim=8,
        geometric_init=False,  # geometric init zeroes the grid features' weights
    )
    aabb = torch.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]])
    return SDFField(config=config, aabb=aabb, num_images=1, spatial_distortion=None, device="cpu")


def test_a_hash_level_feeds_the_sdf_network_from_its_step_on() -> None:
    torch.manual_seed(0)
    field = make_field()
    field.save_hash_level_mask(LEVEL_INIT)
    points = torch.rand(64, 3) * 2.0 - 1.0
    third_level = slice(2 * FEATURES_PER_LEVEL, 3 * FEATURES_PER_LEVEL)
    noise = torch.randn(64, FEATURES_PER_LEVEL)

    def sdf_at(step: int, perturb_third_level: bool) -> torch.Tensor:
        field.update_mask(active_hash_levels(step, LEVEL_INIT, STEPS_PER_LEVEL))

        def perturb(module, inputs, output):
            if perturb_third_level:
                output = output.clone()
                output[:, third_level] += noise
            return output

        handle = field.encoding.register_forward_hook(perturb)
        try:
            return field.forward_geonetwork(points).detach()
        finally:
            handle.remove()

    # level 3 switches on at step (3 - 1) * STEPS_PER_LEVEL
    assert torch.equal(sdf_at(199, False), sdf_at(199, True)), "a switched-off level fed the network"
    assert not torch.allclose(sdf_at(200, False), sdf_at(200, True)), "a switched-on level fed nothing"


def test_an_untrained_appearance_embedding_colours_nothing_in_exports() -> None:
    field = make_field()  # use_appearance_embedding is off: training fed the colour network zeros
    field.use_average_appearance_embedding = True
    camera_indices = torch.zeros(4, dtype=torch.long)

    for training in (True, False):
        field.train(training)
        assert not field.get_appearance_embedding(camera_indices, camera_indices.shape).any()


def test_a_checkpoint_keeps_the_hash_levels_its_run_trained() -> None:
    trained = make_field()
    trained.save_hash_level_mask(LEVEL_INIT)
    trained.update_mask(3)
    loaded = make_field()
    loaded.save_hash_level_mask(LEVEL_INIT)

    loaded.load_state_dict(trained.state_dict())
    assert loaded.hash_encoding_mask.tolist() == [1.0] * 6 + [0.0] * 2

    without_mask = {k: v for k, v in trained.state_dict().items() if k != "hash_encoding_mask"}
    loaded.load_state_dict(without_mask)
    assert bool(loaded.hash_encoding_mask.all()), "a checkpoint from before the mask was saved loads every level"

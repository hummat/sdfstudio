"""Which triangle owns each texel of the UV atlas, and where in it the texel's centre lies."""

from __future__ import annotations

import torch

from sdfstudio.exporter.texture_utils_v2 import interpolate_uv, rasterize_uv

SIZE = 8


def _uv(*texels: tuple[float, float]) -> torch.Tensor:
    """UV coordinates of points given in texels (column, row); texel centres are at halves."""
    return torch.tensor(texels, dtype=torch.float32) / SIZE


def test_apart_charts_keep_their_texels_and_interpolate_to_their_centres():
    # two right triangles well apart, the second wound the other way
    uv = _uv((0, 0), (4.2, 0), (0, 4.2), (8, 8), (3.8, 8), (8, 3.8))
    faces = torch.tensor([[0, 1, 2], [3, 5, 4]])
    ids, bary = rasterize_uv(uv, faces, SIZE)

    rows, columns = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
    x, y = columns + 0.5, rows + 0.5
    assert torch.equal(ids == 0, x + y < 4.2)
    assert torch.equal(ids == 1, x + y > 11.8)
    centres = interpolate_uv(uv, faces, ids, bary) * SIZE
    covered = ids >= 0
    torch.testing.assert_close(centres[covered], torch.stack([x, y], dim=-1)[covered])
    assert not centres[~covered].any()


def test_triangles_that_share_an_edge_through_texel_centres_take_each_texel_once():
    # A square cut along both diagonals in turn, and into halves by an upright edge: the cuts run through centres.
    square = [(0.5, 0.5), (6.5, 0.5), (6.5, 6.5), (0.5, 6.5), (3.5, 0.5), (3.5, 6.5)]
    uv = _uv(*square)
    for faces in (
        [[0, 1, 2], [0, 2, 3]],
        [[0, 1, 3], [1, 2, 3]],
        [[0, 4, 5], [0, 5, 3], [4, 1, 2], [4, 2, 5]],
    ):
        faces = torch.tensor(faces)
        owners = torch.stack([rasterize_uv(uv, face[None], SIZE)[0] >= 0 for face in faces]).sum(dim=0)
        ids, _ = rasterize_uv(uv, faces, SIZE)
        assert owners.max() == 1
        assert torch.equal(owners == 1, ids >= 0)
        assert (ids[1:6, 1:6] >= 0).all()  # no crack along the cuts
        assert int((ids >= 0).sum()) == 36  # the square's side length squared: half its border is its own


def test_a_triangle_smaller_than_a_texel_takes_only_a_centre_it_covers():
    uv = _uv((2.3, 2.3), (2.8, 2.4), (2.4, 2.8), (5.6, 5.6), (5.9, 5.6), (5.6, 5.9), (1, 1), (2, 2), (3, 3))
    faces = torch.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8]])  # over a centre, between centres, no area
    ids, bary = rasterize_uv(uv, faces, SIZE)

    assert (ids >= 0).nonzero().tolist() == [[2, 2]]
    assert ids[2, 2] == 0
    assert (bary[2, 2] >= 0).all() and torch.isclose(bary[2, 2].sum(), torch.tensor(1.0))


def test_more_texels_than_one_batch_holds(monkeypatch):
    uv = _uv((0, 0), (8, 0), (0, 8), (8, 8))
    faces = torch.tensor([[0, 1, 2], [1, 3, 2]])
    whole = rasterize_uv(uv, faces, SIZE)
    monkeypatch.setattr("sdfstudio.exporter.texture_utils_v2.RASTER_BATCH", 5)
    batched = rasterize_uv(uv, faces, SIZE)

    assert (whole[0] >= 0).all()
    assert torch.equal(whole[0], batched[0]) and torch.equal(whole[1], batched[1])

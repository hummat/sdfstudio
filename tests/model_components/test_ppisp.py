import pytest
import torch

from sdfstudio.data.scene_box import SceneBox
from sdfstudio.model_components.lib_ppisp import PPISP
from sdfstudio.models.bakedangelo import BakedAngeloModelConfig
from sdfstudio.models.bakedsdf import BakedSDFModelConfig


@pytest.mark.parametrize("config_class", [BakedSDFModelConfig, BakedAngeloModelConfig])
def test_a_model_that_would_not_train_ppisp_refuses_it(config_class):
    scene_box = SceneBox(aabb=torch.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]))
    with pytest.raises(ValueError, match="use_ppisp"):
        config_class(use_ppisp=True).setup(scene_box=scene_box, num_train_data=1, device="cpu")


def test_recovers_exposures_and_white_balance_around_the_average_photo():
    """Rays from photos of one scene at known exposures, one of them warm: training finds the gains and leaves the
    plain scene at the average exposure, which is what gets exported."""
    generator = torch.Generator().manual_seed(0)
    scene = 0.05 + 0.5 * torch.rand(192, 3, generator=generator)
    stops = torch.tensor([-0.5, 0.1, 0.6, 0.1])  # mean 0.075, so the average photo is not one of them
    gains = 2.0 ** stops[:, None] * torch.tensor([[1.0, 1.0, 1.0]] * 3 + [[1.1, 1.0, 0.9]])
    photos = scene * gains[:, None]  # (photos, rays, 3)
    photo = torch.arange(len(stops)).repeat_interleave(len(scene))  # of each ray

    ppisp = PPISP(len(stops))
    assert torch.allclose(ppisp(scene.repeat(len(stops), 1), photo), scene.repeat(len(stops), 1), atol=1e-4)

    ppisp.exposure.data += 0.5  # half a stop off for all photos alike, which only the regularisation can undo
    learned = torch.nn.Parameter(torch.full_like(scene, 0.5))
    optimizer = torch.optim.Adam([{"params": [learned], "lr": 0.01}, {"params": ppisp.parameters()}], lr=0.002)
    for _ in range(1000):
        optimizer.zero_grad()
        rendered = ppisp(learned.repeat(len(stops), 1), photo)
        (torch.abs(rendered - photos.flatten(0, 1)).mean() + ppisp.regularization_loss()).backward()
        optimizer.step()

    assert torch.abs(rendered - photos.flatten(0, 1)).mean() < 0.01
    average = scene * 2.0 ** stops.mean()
    assert abs((learned / average).log2().mean()) < 0.1
    # The response curve is learned too, so the gains are compared by what they do to a grey.
    grey = torch.full((len(stops), 3), 0.3)
    found = ppisp(grey, torch.arange(len(stops))) / grey
    assert torch.allclose(found.log2().mean(-1)[:3], stops[:3] - stops.mean(), atol=0.1)
    assert found[3, 0] / found[3, 2] > 1.1 * found[0, 0] / found[0, 2]

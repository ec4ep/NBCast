"""Earthformer baseline (D-71): wiring of the vendored model into the shared loop and the forecaster contract.

CPU only: a 64² grid with base_units 16 keeps the vendored cuboid Transformer small; the 512² configuration is
the same code with other sizes (its memory and speed were measured on the GPU host, 13/11).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nhabe.forecasters.base import check_output
from nhabe.models.earthformer import DOWNSCALE, Earthformer, FullFrames, downscale_list
from nhabe.train.api import TrainConfig
from nhabe.train.registry import TRAIN_MODELS

SIZE = 64


def model(lr: float = 3e-3) -> Earthformer:
    torch.manual_seed(0)
    return Earthformer(TrainConfig(run="ef", model="earthformer", lr=lr, weight_decay=0.0), size=SIZE,
                       base_units=16)


def batch(n: int = 1) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(1)
    x = torch.rand(n, 9, SIZE, SIZE, generator=g) * 20
    y = torch.roll(x[:, -1:], 2, dims=-1).repeat(1, 20, 1, 1)
    mask = torch.ones(n, 20, SIZE, SIZE, dtype=torch.bool)
    mask[..., :4] = False
    return {"x": x, "y": y, "mask": mask}


def test_every_known_grid_reaches_the_32_latent_grid():
    for size, factors in DOWNSCALE.items():
        assert size // int(np.prod(factors)) == 32
    assert downscale_list(512) == [4, 2, 2] and downscale_list(384) == [3, 2, 2]  # 384: cfg_sevir.yaml itself
    with pytest.raises(ValueError):
        downscale_list(500)


def test_forward_maps_9_frames_to_20_and_refuses_another_grid():
    m = model().eval()
    with torch.no_grad():
        assert m.forward_t(batch()["x"]).shape == (1, 20, SIZE, SIZE)
        with pytest.raises(ValueError):
            m.forward_t(torch.zeros(1, 9, SIZE // 2, SIZE // 2))


def test_training_reduces_the_masked_mse():
    m = model()
    opt = {"main": torch.optim.AdamW(m.param_groups(m.cfg)["main"], lr=m.cfg.lr, weight_decay=0.0)}
    b = batch()
    m.train()
    first = m.training_step(b, opt, 0)["loss"]
    for step in range(1, 15):
        last = m.training_step(b, opt, step)["loss"]
    assert np.isfinite(first) and last < first


def test_masked_pixels_do_not_change_the_loss():
    m = model().eval()
    b = batch()
    b2 = {**b, "y": b["y"].clone()}
    b2["y"][..., :4] = 1e3  # masked columns
    with torch.no_grad():
        assert m.losses(b)["loss"].item() == pytest.approx(m.losses(b2)["loss"].item(), rel=1e-6)


def test_forecaster_meets_the_contract():
    f = model().eval().forecaster()
    x = np.random.default_rng(0).random((9, SIZE, SIZE), dtype=np.float32) * 10
    x[0, :3, :3] = np.nan  # no data -> 0 at the input
    y = f.predict(x, event_id="20220101T0000", seed=0)
    check_output("ef", "20220101T0000", y, n_members=1, shape_hw=(SIZE, SIZE))


def test_full_frames_keep_the_windows_and_average_their_crop_weights():
    ev = SimpleNamespace(event_id="w1", x=np.full((9, SIZE, SIZE), np.nan, np.float32),
                         y=np.ones((20, SIZE, SIZE), np.float32), loss_mask=np.ones((20, SIZE, SIZE), bool))
    crops = SimpleNamespace(reader=SimpleNamespace(load=lambda wid: ev), ids=["w0", "w1"], seed=0,
                            sample_weights=np.array([1.0, 3.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0]))
    ff = FullFrames(crops)
    assert len(ff) == 2
    np.testing.assert_allclose(ff.sample_weights, [1.0, 2.0])
    item = ff[1]
    assert item["x"].shape == (9, SIZE, SIZE) and not np.isnan(item["x"]).any()
    assert item["y"].shape == item["mask"].shape == (20, SIZE, SIZE)


def test_registered_for_training():
    assert "earthformer" in TRAIN_MODELS
    assert Earthformer.full_frame

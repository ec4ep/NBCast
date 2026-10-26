"""SimVP-v2 (vendored, one-shot 9 -> 20) and model B0/B1 (TASKS M1-02, M2-01 first part)."""

from __future__ import annotations

import pytest
import torch

from nhabe.models.model_b import ModelB, weighted_l1
from nhabe.models.simvp import SimVP
from nhabe.train.api import TrainConfig

SMALL = {"hid_s": 8, "hid_t": 16, "n_s": 2, "n_t": 2}


def test_shapes_nine_to_twenty():
    net = SimVP(t_in=9, t_out=20, **SMALL)
    assert net(torch.zeros(2, 9, 1, 32, 32)).shape == (2, 20, 1, 32, 32)


def test_every_input_frame_reaches_the_output():
    net = SimVP(t_in=9, t_out=20, **SMALL).eval()
    x = torch.randn(1, 9, 1, 32, 32, requires_grad=True)
    net(x).sum().backward()
    assert torch.all(x.grad.abs().sum(dim=(2, 3, 4)) > 0)


def test_decoder_features_for_the_exceedance_head():
    net = SimVP(t_in=9, t_out=20, **SMALL).eval()
    x = torch.randn(2, 9, 1, 32, 32)
    with torch.no_grad():
        out, feat = net(x, return_features=True)
        assert torch.equal(out, net(x))
    assert feat.shape == (2, 20, SMALL["hid_s"], 32, 32)


def test_fully_convolutional_runs_on_a_larger_grid():
    net = SimVP(t_in=9, t_out=20, **SMALL).eval()
    with torch.no_grad():
        assert net(torch.zeros(1, 9, 1, 64, 64)).shape == (1, 20, 1, 64, 64)


def test_weighted_l1_known_value():
    y = torch.tensor([5.0, 100.0])
    mask = torch.ones(2, dtype=torch.bool)
    assert weighted_l1(torch.tensor([6.0, 100.0]), y, mask) == pytest.approx(6.0 / 2)  # w(5) = 6
    assert weighted_l1(torch.tensor([5.0, 101.0]), y, mask) == pytest.approx(24.0 / 2)  # w capped at 24


def test_weighted_l1_weight_comes_from_truth_not_forecast():
    mask = torch.ones(1, dtype=torch.bool)
    assert weighted_l1(torch.tensor([50.0]), torch.tensor([0.0]), mask) == pytest.approx(50.0)  # w(0) = 1


def test_l1_all_masked_not_nan():
    assert weighted_l1(torch.ones(4), torch.zeros(4), torch.zeros(4, dtype=torch.bool)) == 0.0


@pytest.mark.parametrize("loss, pcpsd", [("mse_T", 0.0), ("wl1", 0.0), ("wl1", 0.1)])
def test_model_b_step_reduces_loss(loss, pcpsd):
    torch.manual_seed(0)
    cfg = TrainConfig(run="b", model="b", lr=3e-3)
    m = ModelB(cfg, loss=loss, pcpsd=pcpsd, **SMALL)
    x = torch.rand(2, 9, 32, 32) * 20
    batch = {"x": x, "y": x[:, -1:].repeat(1, 20, 1, 1), "mask": torch.ones(2, 20, 32, 32, dtype=torch.bool)}
    opt = {"main": torch.optim.AdamW(m.parameters(), lr=cfg.lr)}
    first = m.training_step(batch, opt, 0)["loss"]
    for step in range(1, 30):
        last = m.training_step(batch, opt, step)["loss"]
    assert last < first


def test_model_b_forecast_contract():
    m = ModelB(TrainConfig(run="b", model="b"), **SMALL).eval()
    import numpy as np

    x = np.full((9, 32, 32), np.nan, np.float32)
    y = m.forecaster().predict(x, event_id="c", seed=0)
    assert y.shape == (1, 20, 32, 32) and y.dtype == np.float32 and np.isfinite(y).all() and y.min() >= 0


def test_pcpsd_only_on_top_of_weighted_l1():
    with pytest.raises(ValueError):
        ModelB(TrainConfig(run="b", model="b"), loss="mse_T", pcpsd=0.1, **SMALL)

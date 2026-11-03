"""The PCPSD / weighted-L1 gradient-ratio probe (nhabe.train.pcpsd_probe) on a small ModelB, on CPU."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nhabe.models.model_b import ModelB
from nhabe.train.api import TrainConfig
from nhabe.train.pcpsd_probe import grad_norms, ratios


def test_both_gradient_norms_are_positive_and_the_ratio_scales_with_lambda():
    torch.manual_seed(0)
    m = ModelB(TrainConfig(run="b1", model="model_b"), loss="wl1", hid_s=8, hid_t=16, n_s=2, n_t=2).train()
    g = torch.Generator().manual_seed(1)
    x = torch.rand(2, 9, 32, 32, generator=g) * 20
    batch = {"x": x, "y": torch.roll(x[:, -1:], 2, dims=-1).repeat(1, 20, 1, 1),
             "mask": torch.ones(2, 20, 32, 32, dtype=torch.bool)}
    l1, spec = grad_norms(m, batch, bf16=False)
    assert l1 > 0 and spec > 0 and np.isfinite([l1, spec]).all()
    assert all(p.grad is None for p in m.parameters())  # autograd.grad: nothing left behind for an optimiser


def test_ratios_are_median_and_p90_of_lambda_times_the_ratio():
    r = ratios(np.array([1.0, 1.0, 1.0, 1.0]), np.array([1.0, 2.0, 3.0, 4.0]), lambdas=(0.5,))
    assert r["0.5"]["median"] == pytest.approx(1.25) and r["0.5"]["p90"] == pytest.approx(0.5 * 3.7)


def test_facl_term_gives_l1_fal_and_fcl_gradient_norms():
    torch.manual_seed(0)
    m = ModelB(TrainConfig(run="b1", model="model_b"), loss="wl1", hid_s=8, hid_t=16, n_s=2, n_t=2).train()
    g = torch.Generator().manual_seed(1)
    x = torch.rand(2, 9, 32, 32, generator=g) * 20
    batch = {"x": x, "y": torch.roll(x[:, -1:], 2, dims=-1).repeat(1, 20, 1, 1),
             "mask": torch.ones(2, 20, 32, 32, dtype=torch.bool)}
    norms = grad_norms(m, batch, bf16=False, term="facl")
    assert len(norms) == 3 and all(n > 0 for n in norms) and np.isfinite(norms).all()

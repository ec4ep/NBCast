"""CONSTRAINTS C9: the warp of nhabe.models.evolution (M1-04)."""

import numpy as np
import pytest
import torch

from nhabe.models.evolution import evolve, warp


def ramp(h=12, w=14, dtype=torch.float64):
    return torch.arange(h * w, dtype=dtype).reshape(1, 1, h, w)


@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
def test_zero_motion_is_identity(mode):
    f = torch.rand(2, 1, 16, 16, dtype=torch.float64)
    assert torch.allclose(warp(f, torch.zeros(2, 2, 16, 16, dtype=torch.float64), mode), f, rtol=0, atol=1e-12)


@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
def test_integer_motion_shifts_exactly(mode):
    f = ramp()
    m = torch.zeros(1, 2, 12, 14, dtype=torch.float64)
    m[:, 0], m[:, 1] = 2, -1  # sample 2 columns right and 1 row up: content moves left 2 and down 1
    out = warp(f, m, mode)
    assert torch.allclose(out[..., 1:, :-2], f[..., :-1, 2:], rtol=0, atol=1e-9)


def test_matches_pysteps_one_step():
    """pysteps moves content by +V; the evolution operator samples at +motion, so motion = −V."""
    from pysteps.extrapolation.semilagrangian import extrapolate

    rng = np.random.default_rng(0)
    f = rng.random((24, 30))
    u, v = 1.3, -0.7  # px/step, uniform: the midpoint rule is exact
    ref = extrapolate(f, np.stack([np.full_like(f, u), np.full_like(f, v)]), 1)[0]
    m = torch.zeros(1, 2, 24, 30, dtype=torch.float64)
    m[:, 0], m[:, 1] = -u, -v
    got = warp(torch.from_numpy(f)[None, None], m)[0, 0].numpy()
    inside = np.isfinite(ref)
    assert inside.sum() > 500 and np.abs(got[inside] - ref[inside]).max() <= 1e-6


def test_gradcheck_small():
    torch.manual_seed(0)
    f = torch.rand(1, 1, 8, 8, dtype=torch.float64, requires_grad=True)
    m = (0.3 + 0.4 * torch.rand(1, 2, 8, 8, dtype=torch.float64)).requires_grad_()  # off integer kinks
    assert torch.autograd.gradcheck(lambda a, b: warp(a, b, "bilinear", "zeros"), (f, m))


def test_nearest_carries_no_motion_gradient_and_steps_are_detached():
    torch.manual_seed(0)
    last = torch.rand(1, 1, 8, 8)
    motion = (0.3 * torch.randn(1, 3, 2, 8, 8)).requires_grad_()
    inten = torch.zeros(1, 3, 1, 8, 8, requires_grad=True)
    out = evolve(last, motion, inten)
    out["bilinear"][:, 2].sum().backward(retain_graph=True)
    assert motion.grad[:, 2].abs().sum() > 0 and motion.grad[:, :2].abs().sum() == 0  # detached history
    motion.grad = None
    out["nearest"].sum().backward()
    assert motion.grad is None or motion.grad.abs().sum() == 0
    assert inten.grad[:, 0].abs().sum() > 0


@pytest.mark.gpu
def test_nearest_path_matches_nowcastnet_operator():
    """With the same motion and intensity, `evolve(...)["nearest"]` equals the rewrite's evolution loop."""
    from nowcastnet.model.modules.evolution.evolution_operator import EvolutionOperator

    torch.manual_seed(1)
    b, t, h, w = 2, 4, 32, 32
    last = torch.rand(b, 1, h, w) * 10
    motion, inten = 2 * torch.randn(b, t, 2, h, w), 0.5 * torch.randn(b, t, 1, h, w)
    op = EvolutionOperator((b, 1, h, w), "cpu")
    x, ref = last, []
    for i in range(t):
        x = op(x, motion[:, i], inten[:, i], interpolation_mode="nearest", padding_mode="border")
        ref.append(x)
    assert torch.equal(evolve(last, motion, inten)["nearest"], torch.cat(ref, 1))

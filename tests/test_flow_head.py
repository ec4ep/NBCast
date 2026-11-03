"""Flow-matching head of model A (M3-01): Euler with the oracle velocity, member noise, size, loss, bf16."""

import pytest
import torch
from torch import nn

from nhabe.models.flow_head import FlowHead, cfm_loss, member_noise, sample


class Oracle(nn.Module):
    """The exact straight-path velocity towards a known residual r: v = (r − z) / (1 − t)."""

    t_out = 20

    def __init__(self, r: torch.Tensor):
        super().__init__()
        self.r = r

    def forward(self, z, t, cond):
        return (self.r - z) / (1 - t)[:, None, None, None]


@pytest.mark.parametrize("k", [1, 8])
def test_oracle_velocity_reaches_r(k):
    r = torch.randn(2, 20, 8, 8, dtype=torch.float64)
    out = sample(Oracle(r), torch.zeros(2, 3, 8, 8, dtype=torch.float64), k=k, members=[0, 1], seed=5)
    assert out.shape == (2, 2, 20, 8, 8) and torch.allclose(out, r.expand_as(out), atol=1e-10)


def test_tau_scales_the_starting_noise():
    class Still(nn.Module):
        t_out = 20

        def forward(self, z, t, cond):
            return torch.zeros_like(z)

    cond = torch.zeros(1, 3, 8, 8)
    eps = sample(Still(), cond, k=2, members=[0, 1], seed=4)
    assert torch.equal(eps[1, 0], member_noise(1, 4, (1, 20, 8, 8))[0])
    assert torch.allclose(sample(Still(), cond, k=2, members=[0, 1], seed=4, tau=0.7), 0.7 * eps)
    assert not sample(Still(), cond, k=2, members=[0], seed=4, tau=0.0).any()


def test_member_noise_is_shared_across_ensemble_sizes_and_seeded():
    head = FlowHead(c_cond=3, base=8, mults=(1, 2))
    cond = torch.randn(1, 3, 16, 16)
    m4 = sample(head, cond, k=2, members=range(4), seed=11)
    m8 = sample(head, cond, k=2, members=range(8), seed=11)
    assert torch.equal(m4, m8[:4]) and torch.equal(m8, sample(head, cond, k=2, members=range(8), seed=11))
    assert not torch.equal(m8[0], m8[1])
    assert not torch.equal(m8, sample(head, cond, k=2, members=range(8), seed=12))
    assert torch.equal(member_noise(3, 11, (1, 2)), member_noise(3, 11, (1, 2)))


def test_default_size_is_5_to_20_million_parameters():
    for c in (49, 29):
        n = sum(p.numel() for p in FlowHead(c_cond=c).parameters())
        assert 5e6 <= n <= 20e6, n


def test_shapes_and_divisibility():
    head = FlowHead(c_cond=49, base=8)
    v = head(torch.randn(2, 20, 32, 32), torch.rand(2), torch.randn(2, 49, 32, 32))
    assert v.shape == (2, 20, 32, 32)
    with pytest.raises(ValueError):
        head(torch.randn(1, 20, 36, 36), torch.rand(1), torch.randn(1, 49, 36, 36))


def test_loss_decreases_on_a_toy_problem():
    torch.manual_seed(0)
    head = FlowHead(c_cond=1, base=8, mults=(1, 2))
    opt = torch.optim.Adam(head.parameters(), lr=3e-3)
    cond = torch.randn(4, 1, 16, 16)
    r = cond.repeat(1, 20, 1, 1) * 0.5  # the residual is a function of the conditioning
    mask = torch.ones_like(r, dtype=torch.bool)
    losses = []
    for _ in range(150):
        loss = cfm_loss(head, r, cond, mask)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    # CFM keeps an irreducible part near t = 1; a clear drop is the check (1.15 -> 0.78 seen at seed 0)
    assert sum(losses[-20:]) / 20 < 0.75 * sum(losses[:20]) / 20


def test_loss_ignores_values_outside_the_mask():
    head = FlowHead(c_cond=1, base=8, mults=(1, 2))
    cond = torch.randn(2, 1, 16, 16)
    r = torch.randn(2, 20, 16, 16)
    mask = torch.zeros_like(r, dtype=torch.bool)
    mask[..., 4:12, 4:12] = True
    r2 = r.clone()
    r2[~mask] = 1e3
    torch.manual_seed(1)
    a = cfm_loss(head, r, cond, mask)
    torch.manual_seed(1)
    b = cfm_loss(head, r2, cond, mask)
    assert a.dtype == torch.float32 and torch.equal(a, b)
    with pytest.raises(TypeError):
        cfm_loss(head, r, cond, mask.to(torch.uint8))


def test_weight_scales_each_pixel_over_the_unweighted_pixel_count():
    head = FlowHead(c_cond=1, base=8, mults=(1, 2))
    cond, r = torch.randn(2, 1, 16, 16), torch.randn(2, 20, 16, 16)
    mask = torch.ones_like(r, dtype=torch.bool)
    losses = []
    for w in (None, torch.ones_like(r), torch.full_like(r, 3.0)):
        torch.manual_seed(1)
        losses.append(cfm_loss(head, r, cond, mask, w))
    assert torch.equal(losses[0], losses[1]) and torch.allclose(losses[2], 3 * losses[0])
    half = torch.zeros_like(r)
    half[..., :8] = 2.0  # weight 2 on half the pixels = half-mask loss, still divided by every pixel
    left = mask.clone()
    left[..., 8:] = False
    torch.manual_seed(1)
    a = cfm_loss(head, r, cond, mask, half)
    torch.manual_seed(1)
    assert torch.allclose(a, cfm_loss(head, r, cond, left))


def test_runs_under_bf16_autocast():
    head = FlowHead(c_cond=49, base=8)
    r, cond = torch.randn(1, 20, 32, 32), torch.randn(1, 49, 32, 32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = cfm_loss(head, r, cond, torch.ones_like(r, dtype=torch.bool))
        out = sample(head, cond, k=2, members=[0], seed=0)
    loss.backward()
    assert loss.dtype == torch.float32 and torch.isfinite(loss) and torch.isfinite(out).all()

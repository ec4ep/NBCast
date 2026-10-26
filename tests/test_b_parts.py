"""B3/B4 building blocks (M2-04, M2-05). Evolution-prior tests need the MRMS weights (GPU host); CPU only."""

import pytest
import torch

from nhabe.data.codec import T
from nhabe.models.b_parts import (
    EvolutionPrior,
    ExceedanceHead,
    compose,
    exceedance_loss,
    prior_loss,
    residual_input,
)
from nhabe.models.evolution import evolve

S = 64


def x_batch(b=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(b, 9, S, S, generator=g) * 20


@pytest.mark.gpu
def test_eval_prior_is_the_nowcastnet_evolved_field():
    from nhabe.models.nowcastnet_ft import build_nowcastnet, evolution_fields

    prior = EvolutionPrior().eval()
    x = x_batch()
    net = build_nowcastnet(S, 2).eval()
    with torch.no_grad():
        intensity, motion = evolution_fields(net, x)
        want = evolve(x[:, -1:], motion, intensity)["nearest"]
        assert torch.equal(prior(x)["x_evo"], want)


@pytest.mark.gpu
def test_training_prior_is_differentiable_and_norms_stay_frozen():
    prior = EvolutionPrior().train()
    assert not prior.net.training  # BN / spectral norm in eval mode
    buffers = {k: v.clone() for k, v in prior.net.named_buffers()}
    x, y = x_batch(), torch.rand(2, 20, S, S) * 20
    out = prior(x)
    mask = torch.ones_like(y, dtype=torch.bool)
    ((out["x_evo"] - y).abs().mean() + prior_loss(y, out, mask)).backward()
    grads = [p.grad for p in prior.net.parameters() if p.grad is not None]
    assert grads and any(g.abs().sum() > 0 for g in grads)
    assert all(torch.equal(v, dict(prior.net.named_buffers())[k]) for k, v in buffers.items())
    assert out["x_evo"].shape == (2, 20, S, S) and torch.isfinite(out["x_evo"]).all()


def test_random_init_for_axis_d():
    prior = EvolutionPrior(weights=None).eval()
    with torch.no_grad():
        assert prior(x_batch(1))["x_evo"].shape == (1, 20, S, S)


def test_residual_input_and_compose():
    x, x_evo = x_batch(1), torch.rand(1, 20, S, S) * 10 - 1  # the prior can dip below 0
    inp = residual_input(x, x_evo)
    assert inp.shape == (1, 29, 1, S, S) and torch.equal(inp[:, 20:, 0], T(x))  # observations last: the skip
    assert torch.equal(inp[:, :20, 0], T(x_evo.clamp(min=0)))
    assert torch.equal(inp[:, -1, 0], T(x[:, -1]))
    assert torch.allclose(compose(x_evo, torch.zeros_like(x_evo)), x_evo.clamp(min=0), atol=1e-5)
    assert (compose(x_evo, torch.full_like(x_evo, -10.0)) >= 0).all()


def test_exceedance_head_shares_the_conv_across_leads():
    head = ExceedanceHead(c_feat=8)
    feat = torch.randn(2, 1, 8, 16, 16).repeat(1, 20, 1, 1, 1)
    logits = head(feat)
    assert logits.shape == (2, 3, 20, 16, 16) and torch.equal(logits[:, :, 0], logits[:, :, 19])


def test_exceedance_loss_perfect_empty_masked_and_threshold_inclusive():
    y = torch.zeros(1, 20, 8, 8)
    y[0, :, 2:4, 2:4] = 5.0  # exactly the 5 mm/h threshold: an event
    y[0, :, 5, 5] = 25.0
    mask = torch.ones_like(y, dtype=torch.bool)
    thr = torch.tensor([5.0, 10.0, 20.0])[None, :, None, None, None]
    perfect = torch.where(y[:, None] >= thr, 50.0, -50.0)
    assert exceedance_loss(perfect, y, mask).item() < 1e-6
    dry = torch.zeros_like(y)
    assert exceedance_loss(torch.full_like(perfect, -50.0), dry, mask).item() < 1e-6  # no events: finite, ~0
    wrong = -perfect
    assert exceedance_loss(wrong, y, mask).item() > 1
    mask[..., 5, 5] = False
    shifted = perfect.clone()
    shifted[..., 5, 5] = -50.0  # wrong only where the mask is off
    assert exceedance_loss(shifted, y, mask).item() < 1e-6
    with pytest.raises(TypeError):
        exceedance_loss(perfect, y, mask.to(torch.uint8))


def test_exceedance_loss_is_float32_under_bf16():
    head = ExceedanceHead(c_feat=8)
    feat = torch.randn(1, 20, 8, 8, 8)
    y = torch.rand(1, 20, 8, 8) * 30
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = exceedance_loss(head(feat), y, torch.ones_like(y, dtype=torch.bool))
    loss.backward()
    assert loss.dtype == torch.float32 and torch.isfinite(loss)


@pytest.mark.gpu
def test_freshly_built_prior_already_has_frozen_norms():
    prior = EvolutionPrior()  # no .train() / .eval() call
    assert not prior.net.training
    buffers = {k: v.clone() for k, v in prior.net.named_buffers()}
    with torch.no_grad():
        prior(x_batch())
    assert all(torch.equal(v, dict(prior.net.named_buffers())[k]) for k, v in buffers.items())



@pytest.mark.gpu
def test_prior_value_is_the_same_in_train_and_eval():
    """Straight-through: training sees the nearest field that is scored; only the gradient is bilinear."""
    prior = EvolutionPrior()
    x = x_batch()
    with torch.no_grad():
        v_eval = prior.eval()(x)["x_evo"]
        v_train = prior.train()(x)["x_evo"]
    assert torch.allclose(v_train, v_eval, atol=1e-5)
    out = prior.train()(x)
    out["x_evo"].sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in prior.net.parameters())

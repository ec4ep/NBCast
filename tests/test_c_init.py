"""Direction C starts from the trained model (M4-02, Handoff decision 26/10): zero-initialised expansion."""

import pytest
import torch

from nhabe.models.c_init import N_VEL, expand_conv_in, expand_simvp
from nhabe.models.flow_head import FlowHead
from nhabe.models.simvp import SimVP

ARGS = {"hid_s": 8, "hid_t": 16, "n_s": 2, "n_t": 2}
S = 16


def pair(t_in=29):
    torch.manual_seed(0)
    base = SimVP(t_in=t_in, t_out=20, c_in=1, **ARGS).eval()
    c = SimVP(t_in=t_in + N_VEL, t_out=20, c_in=1, **ARGS).eval()
    return base, c


def test_prepended_velocity_starts_as_the_base_simvp_and_learns():
    base, c = pair()
    c.load_state_dict(expand_simvp(base.state_dict(), c.state_dict(), "", hid_s=8))
    x, vel = torch.randn(2, 29, 1, S, S), torch.randn(2, N_VEL, 1, S, S)
    with torch.no_grad():
        assert torch.allclose(c(torch.cat((vel, x), 1)), base(x), atol=1e-5)
    c.train()
    c(torch.cat((vel, x), 1)).square().mean().backward()
    new_cols = c.hid.enc[0].reduction.weight.grad[:, :N_VEL * 8]
    assert new_cols.abs().sum() > 0  # the zero weights of the velocity channels still learn


def test_appended_velocity_changes_the_decoder_skip():
    """Why the velocity frames go first: SimVP's skip comes from the last input frame."""
    base, c = pair()
    c.load_state_dict(expand_simvp(base.state_dict(), c.state_dict(), "", hid_s=8, position="append"))
    x, vel = torch.randn(1, 29, 1, S, S), torch.randn(1, N_VEL, 1, S, S)
    with torch.no_grad():
        assert not torch.allclose(c(torch.cat((x, vel), 1)), base(x), atol=1e-5)


def test_projected_simvp_gains_zero_velocity_columns():
    """ModelB's SimVP (change 5): source with projection (B3/B4/A) or without (t_in = t_mid = 9)."""
    torch.manual_seed(2)
    for t_src in (29, 9):
        src = SimVP(t_in=t_src, t_out=20, c_in=1, t_mid=9, **ARGS).eval()
        c = SimVP(t_in=t_src + N_VEL, t_out=20, c_in=1, t_mid=9, **ARGS).eval()
        assert (src.proj is None) == (t_src == 9) and c.proj is not None
        state = expand_simvp(src.state_dict(), c.state_dict(), "", hid_s=8)
        assert set(state) == set(c.state_dict())
        c.load_state_dict(state)
        x, vel = torch.randn(2, t_src, 1, S, S), torch.randn(2, N_VEL, 1, S, S)
        with torch.no_grad():
            torch.testing.assert_close(c(torch.cat((vel, x), 1)), src(x), rtol=1e-5, atol=1e-5)
        c.train()
        c(torch.cat((vel, x), 1)).square().mean().backward()
        assert c.proj.weight.grad[:, :N_VEL * 8].abs().sum() > 0


def test_wrong_channel_count_is_refused():
    base, _ = pair()
    other = SimVP(t_in=29 + 5, t_out=20, c_in=1, **ARGS)
    with pytest.raises(ValueError):
        expand_simvp(base.state_dict(), other.state_dict(), "", hid_s=8)


def test_head_with_more_conditioning_starts_as_the_base_head():
    torch.manual_seed(1)
    h0, h1 = FlowHead(c_cond=29, base=8, mults=(1, 2)), FlowHead(c_cond=29 + N_VEL, base=8, mults=(1, 2))
    torch.nn.init.normal_(h0.out[-1].weight)  # a trained head, not the zero-init output layer
    state = h0.state_dict()
    state["inp.weight"] = expand_conv_in(state["inp.weight"], h1.state_dict()["inp.weight"])
    h1.load_state_dict(state)
    z, t, cond, vel = torch.randn(1, 20, S, S), torch.rand(1), torch.randn(1, 29, S, S), torch.randn(1, N_VEL, S, S)
    with torch.no_grad():
        assert torch.allclose(h1(z, t, torch.cat((cond, vel), 1)), h0(z, t, cond), atol=1e-5)


def test_model_c_starts_as_model_a():
    from nhabe.models.model_a import ModelA
    from nhabe.train.api import TrainConfig

    cfg = TrainConfig(run="c", model="model_a", crop=32, batch_size=1)
    tiny_b = {"loss": "wl1", "hid_s": 8, "hid_t": 16, "n_s": 2, "n_t": 2}
    head = {"base": 8, "mults": (1, 2)}
    a = ModelA(cfg, b_args=tiny_b, head_args=head).eval()
    torch.nn.init.normal_(a.head.out[-1].weight)
    c = ModelA(cfg, b_args=tiny_b | {"velocity": True}, head_args=head, velocity=True)
    c.load_init(a.state_dict())
    c.eval()
    x, vel = torch.rand(1, 9, 32, 32) * 10, torch.randn(1, N_VEL, 32, 32)
    ya = a.predict_members(x, members=[0, 1], seed=4, k=2)
    yc = c.predict_members(x, members=[0, 1], seed=4, k=2, vel=vel)
    torch.testing.assert_close(yc, ya, rtol=1e-4, atol=1e-4)  # float32 rounding at ~100 mm/h

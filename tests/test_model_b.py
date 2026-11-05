"""ModelB rows B3 (evolution prior + residual) and B4 (+ exceedance branch) (TASKS M2-04, M2-05, ADR-0004).

The building blocks are tested in tests/test_b_parts.py; here: how ModelB wires them. A random-init prior keeps the
tests on CPU without the NowcastNet weights (that the eval-mode prior equals NowcastNet's evolved field is a
@gpu test of b_parts).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nhabe.models.model_b import ModelB
from nhabe.models.simvp import SimVP
from nhabe.train.api import TrainConfig

SMALL = {"hid_s": 8, "hid_t": 16, "n_s": 2, "n_t": 2}


def model(lr: float = 3e-3, **kw) -> ModelB:
    torch.manual_seed(0)
    return ModelB(TrainConfig(run="b", model="model_b", lr=lr), loss="wl1", **SMALL, **kw)


def batch(n: int = 2, size: int = 32) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(1)
    x = torch.rand(n, 9, size, size, generator=g) * 20
    y = torch.roll(x[:, -1:], 2, dims=-1).repeat(1, 20, 1, 1) + torch.rand(n, 20, size, size, generator=g)
    return {"x": x, "y": y, "mask": torch.ones(n, 20, size, size, dtype=torch.bool)}


def test_prior_with_zero_residual_returns_the_prior():
    m = model(prior="random").eval()
    torch.nn.init.zeros_(m.net.dec.readout.weight)
    torch.nn.init.zeros_(m.net.dec.readout.bias)
    x = batch()["x"]
    with torch.no_grad():
        np.testing.assert_allclose(m.predict_mm(x).numpy(), m.prior(x)["x_evo"].clamp(min=0).numpy(), rtol=1e-5,
                                   atol=1e-5)


def test_prior_rows_read_29_frames():
    assert model(prior="random").net.t_in == 29 and model().net.t_in == 9


@pytest.mark.parametrize("kw", [{"prior": "random"}, {"prior": "random", "exceedance": True},
                                {"exceedance": True}])
def test_training_reduces_the_loss(kw):
    # a small lr and few steps: the prior's training warp is straight-through (nearest value, bilinear gradient),
    # so at 3e-3 the loss oscillated and its value at step 25 depended on the CPU thread count (26/10: 96.5 > 95.5)
    m = model(lr=1e-5, **kw)
    b = batch()
    opt = {"main": torch.optim.AdamW([g for g in m.param_groups(m.cfg)["main"]], lr=m.cfg.lr)}
    first = m.training_step(b, opt, 0)["loss"]
    for step in range(1, 6):
        last = m.training_step(b, opt, step)["loss"]
    assert np.isfinite(last) and last < first


def test_loss_terms_are_logged_separately():
    m = model(prior="random", exceedance=True)
    logs = m.training_step(batch(), {"main": torch.optim.SGD(m.parameters(), lr=0.0)}, 0)
    assert {"loss", "loss_pixel", "loss_evo", "loss_cls"} <= set(logs)
    assert logs["loss"] == pytest.approx(logs["loss_pixel"] + 0.1 * logs["loss_evo"] + 0.1 * logs["loss_cls"],
                                         rel=1e-5)


def test_pretrained_prior_learns_at_a_tenth_of_the_lr():
    m = model(prior="random")
    groups = m.param_groups(m.cfg)["main"]
    prior_ids = {id(p) for p in m.prior.parameters()}
    prior_group = next(g for g in groups if id(g["params"][0]) in prior_ids)
    assert prior_group["lr"] == pytest.approx(0.1 * m.cfg.lr) and prior_group["weight_decay"] == 0.0
    assert sum(len(g["params"]) for g in groups) == len(list(m.parameters()))


def test_exceedance_forecaster_exposes_probabilities():
    m = model(prior="random", exceedance=True).eval()
    f = m.forecaster()
    x = np.full((9, 32, 32), 3.0, np.float32)
    x[:, :2] = np.nan
    y = f.predict(x, event_id="c", seed=0)
    assert y.shape == (1, 20, 32, 32) and np.isfinite(y).all() and y.min() >= 0
    assert f.exceedance_thresholds == (5.0, 10.0, 20.0)
    p = f.exceedance_probs
    assert p.shape == (3, 20, 32, 32) and p.dtype == np.float32 and 0 <= p.min() and p.max() <= 1


def test_deterministic_rows_have_no_probabilities():
    f = model().eval().forecaster()
    f.predict(np.zeros((9, 32, 32), np.float32), event_id="c", seed=0)
    assert f.exceedance_probs is None


def test_gradient_checkpointing_changes_nothing_but_memory():
    # float64: the chunks (simvp.CKPT_FRAMES) sum the weight gradients in another order, which float32 shows at ~1e-4
    torch.manual_seed(0)
    a = SimVP(t_in=9, t_out=20, **SMALL).double()
    b = SimVP(t_in=9, t_out=20, grad_checkpoint=True, **SMALL).double()
    b.load_state_dict(a.state_dict())
    x = torch.randn(2, 9, 1, 32, 32, dtype=torch.float64)  # 18 encoder and 40 decoder frames: several chunks
    # the same seed before each pass: the translator's first block has DropPath 0.01 (OpenSTL's linspace(1e-2, ...)),
    # and the checkpointed recompute must replay the same masks (preserve_rng_state)
    torch.manual_seed(1)
    out_a = a(x)
    torch.manual_seed(1)
    out_b = b(x)
    out_a.square().sum().backward()
    out_b.square().sum().backward()
    torch.testing.assert_close(out_a, out_b)
    for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
        torch.testing.assert_close(pa.grad, pb.grad, rtol=1e-9, atol=1e-11)
    a.eval(), b.eval()  # forecasts: the same chunks, without checkpointing
    with torch.no_grad():
        torch.testing.assert_close(a(x, return_features=True), b(x, return_features=True), rtol=1e-12, atol=1e-12)


def test_forecasts_of_every_model_run_in_frame_chunks_with_the_same_result(monkeypatch):
    import nhabe.models.simvp as simvp

    torch.manual_seed(0)
    m = SimVP(t_in=9, t_out=20, **SMALL).double().eval()  # no grad_checkpoint: B0-B2
    x = torch.randn(2, 9, 1, 32, 32, dtype=torch.float64)
    with torch.no_grad():
        chunked = m(x, return_features=True)  # 18 encoder, 40 decoder frames in chunks of 8
        monkeypatch.setattr(simvp, "CKPT_FRAMES", 10**6)  # one chunk = the whole batch, as before 28/10
        whole = m(x, return_features=True)
    torch.testing.assert_close(chunked, whole, rtol=1e-12, atol=1e-12)


def test_checkpointing_the_prior_changes_nothing_but_memory():
    grads = []
    for ckpt_prior in (False, True):
        m = model(prior="random", exceedance=True, ckpt_prior=ckpt_prior).train()
        torch.manual_seed(1)  # the translator's DropPath draws from the global RNG
        terms = m.losses(batch())
        terms["loss"].backward()
        grads.append((float(terms["loss"]), [p.grad.clone() for p in m.parameters() if p.grad is not None]))
    (l0, g0), (l1, g1) = grads
    assert l0 == l1 and len(g0) == len(g1)
    for a, b in zip(g0, g1, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-7)


def test_losses_can_return_the_parts_of_the_same_forward_pass():
    m = model(prior="random")
    terms, parts = m.losses(batch(), return_parts=True)
    assert {"pred_t", "prior"} <= set(parts) and parts["pred_t"].requires_grad
    torch.testing.assert_close(terms["loss"], m.losses(batch())["loss"])


def test_prior_normalisation_is_frozen_from_construction():
    m = model(prior="random")
    assert not m.prior.net.training
    before = {k: v.clone() for k, v in m.prior.state_dict().items()}
    m.losses(batch())
    for k, v in m.prior.state_dict().items():
        torch.testing.assert_close(v, before[k], msg=k)


def test_velocity_rows_read_13_more_frames_and_use_them():
    m = model(prior="random", velocity=True).eval()
    assert m.net.t_in == 29 + 13
    x = batch()["x"]
    vel = torch.randn(2, 13, 32, 32)
    with torch.no_grad():
        assert not torch.equal(m.predict_mm(x, vel=vel), m.predict_mm(x, vel=torch.zeros_like(vel)))
    with pytest.raises(ValueError):
        m.predict_mm(x)


def test_velocity_batch_trains():
    m = model(velocity=True)
    b = batch() | {"vel": torch.randn(2, 13, 32, 32)}
    logs = m.training_step(b, {"main": torch.optim.AdamW(m.parameters(), lr=1e-3)}, 0)
    assert np.isfinite(logs["loss"])


class FakeVelocityReader:
    def __init__(self):
        self.calls = []

    def load(self, event_id):
        from nhabe.data.velocity import VelocityArrays

        self.calls.append(event_id)
        z = np.zeros((3, 32, 32), np.float32)
        return VelocityArrays(event_id, z + 5.0, z, z, np.full(3, 15.8, np.float32))


def test_velocity_forecaster_reads_the_case_velocity():
    m = model(velocity=True).eval()
    vr = FakeVelocityReader()
    y = m.forecaster(velocity_reader=vr).predict(np.zeros((9, 32, 32), np.float32), event_id="202108011200", seed=0)
    assert y.shape == (1, 20, 32, 32) and vr.calls == ["202108011200"]
    with pytest.raises(ValueError):
        m.forecaster()


def test_eval_forecaster_rebuilds_the_trained_model(tmp_path):
    from nhabe.models.model_b import eval_forecaster

    toml = tmp_path / "b.toml"
    toml.write_text('run = "bx"\nmodel = "model_b"\n[model_args]\nloss = "wl1"\nexceedance = true\n'
                    + "".join(f"{k} = {v}\n" for k, v in SMALL.items()))
    m = ModelB(TrainConfig(run="bx", model="model_b"), loss="wl1", exceedance=True, **SMALL)
    torch.save({"model": m.state_dict()}, tmp_path / "ckpt.pt")
    f = eval_forecaster({"train_config": str(toml), "ckpt": str(tmp_path / "ckpt.pt"), "device": "cpu"})
    x = np.random.default_rng(0).random((9, 32, 32), dtype=np.float32) * 10
    np.testing.assert_array_equal(f.predict(x, event_id="c", seed=0), m.eval().forecaster().predict(x, event_id="c",
                                                                                                    seed=0))
    assert f.name == "bx" and f.exceedance_probs is not None


def seed_runs(tmp_path, n=3):
    """n trained-looking B4 runs (different seeds): train TOMLs and checkpoints under tmp_path."""
    tomls, ckpts, models = [], [], []
    for s in range(n):
        toml = tmp_path / f"b{s}.toml"
        toml.write_text(f'run = "b{s}"\nmodel = "model_b"\n[model_args]\nloss = "wl1"\nexceedance = true\n'
                        + "".join(f"{k} = {v}\n" for k, v in SMALL.items()))
        torch.manual_seed(s)
        m = ModelB(TrainConfig(run=f"b{s}", model="model_b"), loss="wl1", exceedance=True, **SMALL)
        torch.save({"model": m.state_dict()}, tmp_path / f"ckpt{s}.pt")
        tomls.append(str(toml)), ckpts.append(str(tmp_path / f"ckpt{s}.pt")), models.append(m.eval())
    return tomls, ckpts, models


def test_seed_ensemble_stacks_the_members_and_averages_their_probabilities(tmp_path):
    """B4-ens (D-58): one member per seed, scored as an ensemble (PMM, D-32); the exceedance probability is the
    mean of the members' heads."""
    from nhabe.models.model_b import ensemble_forecaster

    tomls, ckpts, models = seed_runs(tmp_path)
    f = ensemble_forecaster({"train_configs": tomls, "ckpts": ckpts, "name": "b_ens", "device": "cpu"})
    assert f.n_members == 3 and f.name == "b_ens" and f.exceedance_thresholds == models[0].exceedance_thresholds
    x = np.random.default_rng(0).random((9, 32, 32), dtype=np.float32) * 10
    y = f.predict(x, event_id="c", seed=0)
    singles = [m.forecaster() for m in models]
    want = np.concatenate([s.predict(x, event_id="c", seed=0) for s in singles])
    np.testing.assert_allclose(y, want, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(f.exceedance_probs, np.mean([s.exceedance_probs for s in singles], axis=0),
                               rtol=1e-6, atol=1e-7)
    assert [str(p) for p in f.checkpoints] == ckpts


def test_seed_ensemble_needs_two_members_with_the_same_thresholds(tmp_path):
    from nhabe.models.model_b import ensemble_forecaster

    tomls, ckpts, _ = seed_runs(tmp_path, n=1)
    with pytest.raises(ValueError, match="at least 2"):
        ensemble_forecaster({"train_configs": tomls, "ckpts": ckpts, "device": "cpu"})


def test_velocity_model_starts_from_the_main_model():
    """C = main model + 13 zero-initialised velocity inputs (M4-02 option b): same output as the source at init."""
    src = model(prior="random").eval()
    c = model(prior="random", velocity=True)
    c.load_init(src.state_dict())
    c.eval()
    x = batch()["x"]
    with torch.no_grad():
        torch.testing.assert_close(c.predict_mm(x, vel=torch.randn(2, 13, 32, 32)), src.predict_mm(x),
                                   rtol=1e-4, atol=1e-4)


def test_velocity_model_starts_from_b4():
    """C on B4 (D-52): the exceedance head keeps its weights and the probabilities start equal too."""
    src = model(prior="random", exceedance=True).eval()
    c = model(prior="random", exceedance=True, velocity=True)
    c.load_init(src.state_dict())
    c.eval()
    x = batch()["x"]
    with torch.no_grad():
        y_c, p_c = c.predict_mm(x, with_probs=True, vel=torch.randn(2, 13, 32, 32))
        y_s, p_s = src.predict_mm(x, with_probs=True)
    torch.testing.assert_close(y_c, y_s, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(p_c, p_s, rtol=1e-4, atol=1e-4)


def test_load_init_same_architecture_is_a_plain_load():
    a, b = model(prior="random"), model(prior="random")
    torch.nn.init.ones_(a.net.dec.readout.weight)
    b.load_init(a.state_dict())
    torch.testing.assert_close(b.net.dec.readout.weight, a.net.dec.readout.weight)


def test_prior_rows_keep_the_b0_translator():
    """The 29 (or 42) encoded frames are projected to 9 x hid_s before the translator, so B3/B4/C differ from B0-B2
    by the prior / velocity, not by a 4x larger translator."""
    b0, b3, c = model(), model(prior="random"), model(prior="random", velocity=True)
    n = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731 — a one-line counter
    assert n(b3.net.hid) == n(b0.net.hid) == n(c.net.hid)
    assert b0.net.proj is None
    assert b3.net.proj.in_channels == 29 * SMALL["hid_s"] and b3.net.proj.out_channels == 9 * SMALL["hid_s"]
    assert c.net.proj.in_channels == 42 * SMALL["hid_s"]


# --- C-film (D-59): the velocity through its own encoder into a per-pixel FiLM of the translator output ------------

def test_c_film_starts_as_b4_and_then_reads_the_velocity():
    src = model(prior="random", exceedance=True).eval()
    c = model(prior="random", exceedance=True, velocity=True, vel_film=True)
    assert c.net.t_in == 29  # the velocity is not a SimVP input frame any more
    c.load_init(src.state_dict())
    c.eval()
    x, vel = batch()["x"], torch.randn(2, 13, 32, 32)
    with torch.no_grad():
        y_c, p_c = c.predict_mm(x, with_probs=True, vel=vel)
        y_s, p_s = src.predict_mm(x, with_probs=True)
        torch.testing.assert_close(y_c, y_s, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(p_c, p_s, rtol=1e-4, atol=1e-4)
        torch.nn.init.normal_(c.vfilm.out.weight, std=0.05)  # a trained branch
        assert not torch.allclose(c.predict_mm(x, vel=vel), c.predict_mm(x, vel=torch.zeros_like(vel)))
    with pytest.raises(ValueError, match="velocity"):
        c.predict_mm(x)


def test_c_film_branch_learns_at_ten_times_the_lr_without_weight_decay():
    c = model(prior="random", exceedance=True, velocity=True, vel_film=True)
    groups = c.param_groups(c.cfg)["main"]
    branch = {id(p) for p in c.vfilm.parameters()}
    film_groups = [g for g in groups if {id(p) for p in g["params"]} == branch]
    assert len(film_groups) == 1 and film_groups[0]["lr"] == pytest.approx(10 * c.cfg.lr)
    assert film_groups[0]["weight_decay"] == 0.0
    assert all(not ({id(p) for p in g["params"]} & branch) for g in groups if g is not film_groups[0])


def test_c_film_needs_the_velocity_and_load_init_still_needs_every_base_weight():
    with pytest.raises(ValueError, match="velocity"):
        model(vel_film=True)
    src = model(prior="random", exceedance=True).state_dict()
    src.pop(next(k for k in src if k.startswith("net.")))
    with pytest.raises(RuntimeError):
        model(prior="random", exceedance=True, velocity=True, vel_film=True).load_init(src)


def test_simvp_spatial_film_at_another_resolution_is_resized_and_zero_is_plain():
    torch.manual_seed(0)
    net = SimVP(t_in=9, t_out=20, **SMALL).eval()
    x = torch.rand(2, 9, 1, 32, 32)
    zeros = torch.zeros(2, 20 * SMALL["hid_s"], 5, 5)
    with torch.no_grad():
        torch.testing.assert_close(net(x), net(x, film=(zeros, zeros)))
        assert not torch.allclose(net(x), net(x, film=(zeros + torch.rand_like(zeros), zeros)))


def test_facl_row_adds_the_scheduled_term_to_the_weighted_l1():
    from nhabe.data.codec import T
    from nhabe.models.losses import facl_loss, facl_uses_fal

    b = batch()
    plain, facl = model(), model(facl=0.01)
    facl.cfg.max_steps = 100
    with torch.no_grad():
        for step in (0, 99):  # FCL at the start, FAL at the end of the schedule
            facl.step = step
            pred_t = facl.forward_t(b["x"]).float()
            term = facl_loss(pred_t, T(b["y"]), b["mask"], facl_uses_fal(step, 100, 0.1))
            assert facl.losses(b)["loss_pixel"].item() == pytest.approx(
                plain.losses(b)["loss_pixel"].item() + 0.01 * term.item(), rel=1e-5)
    opt = {"main": torch.optim.SGD(facl.parameters(), lr=0.0)}
    facl.training_step(b, opt, 7)
    assert facl.step == 7


def test_facl_only_on_the_weighted_l1():
    with pytest.raises(ValueError, match="FACL"):
        ModelB(TrainConfig(run="b", model="model_b"), loss="mse_T", facl=0.01, **SMALL)


def test_select_split_is_read_by_the_training_loop():
    cfg = TrainConfig(run="b", model="model_b")
    assert ModelB(cfg, loss="wl1", **SMALL).select_split == "val"
    assert ModelB(cfg, loss="wl1", select_split="val_indep", **SMALL).select_split == "val_indep"
    with pytest.raises(ValueError, match="select_split"):
        ModelB(cfg, loss="wl1", select_split="test", **SMALL)

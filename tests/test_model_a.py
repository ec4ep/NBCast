"""Model A (M3-01): stages, conditioning, members, forecaster contract; tiny B on 32² crops, CPU."""

import numpy as np
import pytest
import torch

from nhabe.data.codec import T
from nhabe.forecasters.base import check_output
from nhabe.models.model_a import ModelA
from nhabe.train.api import TrainConfig

S = 32
TINY_B = {"loss": "wl1", "hid_s": 8, "hid_t": 16, "n_s": 2, "n_t": 2}
TINY_HEAD = {"base": 8, "mults": (1, 2)}


def cfg(run="a_tiny"):
    return TrainConfig(run=run, model="model_a", crop=S, batch_size=2, lr=1e-3)


def batch(b=2, seed=0, vel=False):
    g = torch.Generator().manual_seed(seed)
    out = {"x": torch.rand(b, 9, S, S, generator=g) * 20, "y": torch.rand(b, 20, S, S, generator=g) * 20,
           "mask": torch.ones(b, 20, S, S, dtype=torch.bool)}
    if vel:
        out["vel"] = torch.randn(b, 13, S, S, generator=g)
    return out


def make(**kw):
    m = ModelA(cfg(), b_args=TINY_B, head_args=TINY_HEAD, **kw).train()
    return m, {"main": torch.optim.AdamW([p for g in m.param_groups(m.cfg)["main"] for p in g["params"]], lr=1e-3)}


def test_head_stage_trains_only_the_head():
    m, opt = make(stage="head")
    assert not m.b.training and m.head.training
    before = {k: v.clone() for k, v in m.b.state_dict().items()}
    h0 = [p.clone() for p in m.head.parameters()]
    logs = m.training_step(batch(), opt, 0)
    assert np.isfinite(logs["loss"]) and set(logs) == {"loss", "loss_fm"}
    assert all(torch.equal(v, m.b.state_dict()[k]) for k, v in before.items())
    assert any(not torch.equal(a, b) for a, b in zip(h0, m.head.parameters(), strict=True))


def test_conditioning_channels():
    m, _ = make()
    assert m.head.c_cond == 29  # no prior in the tiny B: [T(x), T(ŷ_B)]
    mv, _ = make(velocity=True)
    assert mv.head.c_cond == 29 + 13
    b = batch(vel=True)
    with torch.no_grad():
        parts = mv.b.forward_parts(b["x"])
        c = mv.cond(b["x"], parts, b["vel"])
    assert c.shape == (2, 42, S, S) and torch.equal(c[:, :9], T(b["x"])) and torch.equal(c[:, 29:], b["vel"])
    with pytest.raises(ValueError):
        mv.cond(b["x"], parts, None)


def test_a_add_conditions_on_b_only_and_trains_both_stages():
    """A-add (SPEC §7.5): no past frames, no prior; the residual is still added onto T(ŷ_B)."""
    m, opt = make(past_cond=False, prior_cond=False)
    assert m.head.c_cond == 20
    b = batch()
    with torch.no_grad():
        parts = m.b.forward_parts(b["x"])
    assert torch.equal(m.cond(b["x"], parts), parts["pred_t"].float().clamp(min=0))
    assert np.isfinite(m.training_step(b, opt, 0)["loss"])
    mj, opt = make(past_cond=False, prior_cond=False, stage="joint")
    assert {"loss", "loss_fm", "loss_pixel"} <= set(mj.training_step(b, opt, 0))
    m.eval()
    y = m.predict_members(b["x"][:1], members=range(2), seed=0, k=2)
    assert y.shape == (2, 1, 20, S, S) and (y >= 0).all()


def tiny_vae(scale=0.5):
    from nhabe.models.stldm import FrameVAE, vae_module

    torch.manual_seed(0)
    return FrameVAE(vae_module({"hid_S": 4, "N_S": 4, "last_activation": "sigmoid"}), scale)


def test_frame_vae_is_frozen_and_frame_major():
    v = tiny_vae()
    rain = batch()["y"]
    z = v.encode(rain)
    assert z.shape == (2, 20 * 4, S // 4, S // 4) and not any(p.requires_grad for p in v.parameters())
    assert torch.allclose(z[:, 8:12], v.encode(rain[:, 2:3]), atol=1e-6)  # frame 2 -> channels 8..11
    y = v.decode(z)
    assert y.shape == rain.shape and (y >= 0).all() and (y <= 128).all()
    v.train()
    assert not v.training


def test_a_latent_learns_the_latent_residual_and_decodes_members():
    """A-latent: the head works on E(y) − E(ŷ_B) over 20 × C latent channels; members are decoded to mm/h."""
    m, opt = make(vae=tiny_vae())
    assert (m.head.t_out, m.head.c_cond) == (80, 9 + 80)  # [pool T(x), E(ŷ_B)]; no prior in the tiny B
    vae0 = {k: v.clone() for k, v in m.vae.state_dict().items()}
    b = batch()
    b["mask"][0, 3, 5, 6] = False  # one pixel out: latent (1, 1) of frame 3 drops out, for its 4 channels only
    lm = m.latent_mask(b["mask"])
    assert lm.shape == (2, 80, S // 4, S // 4) and (~lm).sum() == 4 and not lm[0, 12:16, 1, 1].any()
    h0 = [p.clone() for p in m.head.parameters()]
    assert np.isfinite(m.training_step(b, opt, 0)["loss"]) and not m.vae.training
    assert any(not torch.equal(a, p) for a, p in zip(h0, m.head.parameters(), strict=True))
    assert all(torch.equal(v, m.vae.state_dict()[k]) for k, v in vae0.items())
    mj, opt = make(vae=tiny_vae(), stage="joint")
    w = next(mj.b.net.parameters()).clone()
    assert {"loss", "loss_fm", "loss_pixel"} <= set(mj.training_step(b, opt, 0))
    assert not torch.equal(w, next(mj.b.net.parameters()))
    m.eval()
    y = m.predict_members(b["x"][:1], members=range(2), seed=0, k=2)
    assert y.shape == (2, 1, 20, S, S) and (y >= 0).all() and not torch.equal(y[0], y[1])
    with pytest.raises(ValueError, match="velocity"):
        make(vae=tiny_vae(), velocity=True)


def test_fm_weight_is_b1s_rain_weight_pooled_for_a_latent(monkeypatch):
    import nhabe.models.model_a as model_a

    seen = []
    real = model_a.cfm_loss
    monkeypatch.setattr(model_a, "cfm_loss", lambda *a: seen.append(a[4]) or real(*a))
    b = batch()
    b["y"][0, 0, 0, 0] = 40.0  # above the cap
    for kw in ({}, {"fm_weight": True}, {"fm_weight": True, "vae": tiny_vae()}):
        m, opt = make(**kw)
        assert np.isfinite(m.training_step(b, opt, 0)["loss"])
    none, w, wl = seen
    assert none is None and torch.equal(w, torch.clamp(1 + b["y"], max=24.0)) and w[0, 0, 0, 0] == 24
    assert wl.shape == (2, 80, S // 4, S // 4) and wl[0, :4, 0, 0].eq(24).all()  # frame 0's 4 latent channels
    assert torch.equal(wl[:, 4:8], torch.nn.functional.max_pool2d(w[:, 1:2], 4).expand(-1, 4, -1, -1))


def test_zero_head_gives_b_plus_noise_and_members_are_shared():
    m, _ = make()
    m.eval()
    x = batch(1)["x"]
    y8 = m.predict_members(x, members=range(8), seed=3, k=4)
    y4 = m.predict_members(x, members=range(4), seed=3, k=4)
    assert y8.shape == (8, 1, 20, S, S) and (y8 >= 0).all() and torch.equal(y4, y8[:4])
    assert not torch.equal(y8[0], y8[1])


def test_forecaster_contract_and_velocity_requirement():
    m, _ = make()
    m.eval()
    x = (np.random.default_rng(0).random((9, 64, 64)) * 10).astype(np.float32)
    x[:, :4] = np.nan
    f = m.forecaster(k=2, n_members=3)
    y = f.predict(x, event_id="e", seed=1)
    check_output(f.name, "e", y, n_members=3, shape_hw=(64, 64))
    assert np.array_equal(y, f.predict(x, event_id="e", seed=1))
    mv, _ = make(velocity=True)
    with pytest.raises(ValueError):
        mv.forecaster()


def test_bad_stage_is_refused():
    with pytest.raises(ValueError):
        ModelA(cfg(), b_args=TINY_B, stage="frozen")


def test_select_split_is_read_by_the_training_loop():
    assert make()[0].select_split == "val" and make(select_split="val_indep")[0].select_split == "val_indep"
    with pytest.raises(ValueError, match="select_split"):
        make(select_split="test")


def test_joint_stage_trains_b_and_head():
    m, opt = make(stage="joint")
    assert m.b.training
    w = next(m.b.net.parameters()).clone()
    logs = m.training_step(batch(), opt, 0)
    assert {"loss", "loss_fm", "loss_pixel"} <= set(logs) and not torch.equal(w, next(m.b.net.parameters()))


@pytest.mark.gpu
def test_prior_conditioning_uses_x_evo():
    m = ModelA(cfg(), b_args=TINY_B | {"prior": "mrms"}, head_args=TINY_HEAD).eval()
    assert m.head.c_cond == 49
    with torch.no_grad():
        x = batch(1)["x"]
        parts = m.b.forward_parts(x)
        c = m.cond(x, parts)
    assert torch.equal(c[:, 29:], T(parts["prior"]["x_evo"].clamp(min=0)))


def test_b_is_rebuilt_from_its_run_and_scored_through_eval(tmp_path):
    import json

    import tomlkit

    from nhabe.models.model_a import b_run_args, eval_forecaster
    from nhabe.models.model_b import ModelB

    run = tmp_path / "b"
    run.mkdir()
    b = ModelB(cfg("b"), **TINY_B)
    torch.save({"model": b.state_dict()}, run / "ckpt_best.pt")
    (run / "meta.json").write_text(json.dumps({"config": {"model_args": TINY_B}}))
    (run / "selected.json").write_text(json.dumps({"chosen": "best"}))
    args, ckpt = b_run_args(run)
    assert args == TINY_B and ckpt.endswith("ckpt_best.pt")

    a = ModelA(cfg(), b_args=args, b_ckpt=ckpt, head_args=TINY_HEAD)
    assert all(torch.equal(v, a.b.state_dict()[k]) for k, v in b.state_dict().items())
    torch.save({"model": a.state_dict()}, tmp_path / "a.pt")
    train_cfg = tmp_path / "a.toml"
    doc = tomlkit.document()
    for k, v in {"run": "a_tiny", "model": "model_a", "crop": S, "batch_size": 2}.items():
        doc[k] = v
    doc["model_args"] = {"b_args": TINY_B, "head_args": {"base": 8, "mults": [1, 2]}}
    train_cfg.write_text(tomlkit.dumps(doc))
    f = eval_forecaster({"train_config": str(train_cfg), "ckpt": str(tmp_path / "a.pt"), "k": 2, "n_members": 2,
                         "device": "cpu", "name": "a_k2_m2"})
    x = (np.random.default_rng(1).random((9, S, S)) * 5).astype(np.float32)
    y = f.predict(x, event_id="e", seed=0)
    assert f.name == "a_k2_m2" and y.shape == (2, 20, S, S) and f.tau == 1.0
    assert f.checkpoint == tmp_path / "a.pt"  # absolute paths pass through REPO / path unchanged
    ft = eval_forecaster({"train_config": str(train_cfg), "ckpt": str(tmp_path / "a.pt"), "k": 2, "n_members": 2,
                          "device": "cpu", "tau": 0.7})  # the eval TOML sets the temperature, no retrain
    xt = torch.from_numpy(x)[None]
    with torch.no_grad():
        want = ft.model.predict_members(xt, members=range(2), seed=0, k=2, tau=0.7)[:, 0].numpy()
    assert ft.tau == 0.7 and np.allclose(ft.predict(x, event_id="e", seed=0), want) and not np.allclose(want, y)


def test_ablation_grid_configs(tmp_path):
    import tomlkit

    from nhabe.models.a_ablation import grid_configs

    base = {"model": "model_a", "split": "val_indep", "name": "a", "train_config": "x.toml", "ckpt": "y.pt"}
    paths = grid_configs(base, tmp_path)
    assert len(paths) == 12
    cell = tomlkit.parse(paths[5].read_text()).unwrap()
    assert (cell["k"], cell["n_members"], cell["name"]) == (4, 16, "a_k4_m16")
    assert cell["out"] == "runs/eval/a_k4_m16/val_indep"
    with pytest.raises(ValueError):
        grid_configs(base | {"split": "test_indep"}, tmp_path)


def test_freshly_built_a_keeps_b_frozen():
    a = ModelA(cfg(), b_args=TINY_B, head_args=TINY_HEAD)  # no .train() call
    assert not a.b.training and a.head.training


def test_velocity_b_receives_the_velocity_channels():
    """Direction C, option iii: the velocity channels reach B's SimVP and the head's conditioning."""
    m = ModelA(cfg(), b_args=TINY_B | {"velocity": True}, head_args=TINY_HEAD, velocity=True)
    assert m.b.velocity and m.head.c_cond == 29 + 13
    b = batch(vel=True)
    with torch.no_grad():
        p1 = m.b_parts(b["x"], b["vel"])["pred_t"]
        p2 = m.b_parts(b["x"], b["vel"] + 1)["pred_t"]
    assert not torch.equal(p1, p2)  # B's forecast depends on the velocity input
    assert np.isfinite(m.losses(b)["loss"].item())
    with pytest.raises(ValueError):
        m.b_parts(b["x"], None)
    mj = ModelA(cfg(), b_args=TINY_B | {"velocity": True}, head_args=TINY_HEAD, velocity=True, stage="joint")
    assert {"loss", "loss_fm", "loss_pixel"} <= set(mj.losses(b))


def test_b_overrides_build_a_velocity_b_without_the_b_checkpoint(tmp_path):
    import json

    from nhabe.models.model_a import b_run_args
    from nhabe.models.model_b import ModelB

    run = tmp_path / "b"
    run.mkdir()
    torch.save({"model": ModelB(cfg("b"), **TINY_B).state_dict()}, run / "ckpt_best.pt")
    (run / "meta.json").write_text(json.dumps({"config": {"model_args": TINY_B}}))
    (run / "selected.json").write_text(json.dumps({"chosen": "best"}))
    args, _ = b_run_args(run)
    c = ModelA(cfg(), b_args=args, b_ckpt=None, head_args=TINY_HEAD, velocity=True, b_overrides={"velocity": True})
    assert c.b.velocity and c.head.c_cond == 29 + 13


def test_init_selected_resolves_to_the_chosen_checkpoint(tmp_path):
    from nhabe.models.model_a import resolve_init

    run = tmp_path / "a_head"
    run.mkdir()
    (run / "selected.json").write_text('{"chosen": "last"}')
    assert resolve_init(str(run / "selected")) == str(run / "ckpt_last.pt")
    assert resolve_init("runs/a_head/ckpt_best.pt") == "runs/a_head/ckpt_best.pt"  # explicit paths unchanged


def test_init_selected_is_taken_from_the_repo_when_relative(tmp_path, monkeypatch):
    import nhabe.paths
    from nhabe.models.model_a import resolve_init

    (tmp_path / "runs" / "a_head").mkdir(parents=True)
    (tmp_path / "runs" / "a_head" / "selected.json").write_text('{"chosen": "best"}')
    monkeypatch.setattr(nhabe.paths, "REPO", tmp_path)
    assert resolve_init("runs/a_head/selected") == str(tmp_path / "runs" / "a_head" / "ckpt_best.pt")


def test_fm_weight_max_caps_the_rain_weight(monkeypatch):
    import nhabe.models.model_a as model_a

    seen = []
    real = model_a.cfm_loss
    monkeypatch.setattr(model_a, "cfm_loss", lambda *a: seen.append(a[4]) or real(*a))
    b = batch()
    b["y"][0, 0, 0, 0] = 40.0
    m, opt = make(fm_weight=True, fm_weight_max=8.0)
    m.training_step(b, opt, 0)
    assert torch.equal(seen[0], torch.clamp(1 + b["y"], max=8.0)) and seen[0].max() == 8


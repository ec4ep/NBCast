"""NowcastNet fine-tune (M1-05/06) on 64² crops, CPU. Needs the MRMS weights, so @gpu (the GPU host has them)."""

import numpy as np
import pytest
import torch

from nhabe.forecasters.nowcastnet import NowcastNetZS, load_model
from nhabe.models.evolution import evolve
from nhabe.models.nowcastnet_ft import NowcastNetFT, evolution_fields, generate
from nhabe.train.api import TrainConfig

pytestmark = pytest.mark.gpu
S = 64


def batch(b=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(b, 9, S, S, generator=g) * 20
    y = torch.rand(b, 20, S, S, generator=g) * 20
    return {"x": x, "y": y, "mask": torch.ones(b, 20, S, S, dtype=torch.bool)}


def make(stage="evolution", lr=1e-4, **kw):
    cfg = TrainConfig(run=f"ft_{stage}", model="nowcastnet_ft", crop=S, batch_size=2, lr=lr, weight_decay=0.0)
    m = NowcastNetFT(cfg, stage=stage, **kw).train()
    opts = {n: torch.optim.AdamW(g, lr=cfg.lr, weight_decay=0.0) for n, g in m.param_groups(cfg).items()}
    return m, opts


def test_generate_reproduces_the_library_forward():
    m, _ = make()
    net = m.net.eval()
    x = batch(2)["x"]  # the library operator's coordinate grid is built for the model's batch size (2)
    noise = torch.randn(2, 32, S // 32, S // 32)
    with torch.no_grad():
        intensity, motion = evolution_fields(net, x)
        ev = evolve(x[:, -1:], motion, intensity)["nearest"]
        assert torch.equal(generate(net, x, ev, noise), net(x, noise))


def test_lr_zero_reproduces_zero_shot():  # CONSTRAINTS C12
    m, opts = make(lr=0.0, accum=1)
    for step in range(3):
        m.training_step(batch(seed=step), opts, step)
    x = batch(1, seed=9)["x"][0].numpy()
    x[:, :5] = np.nan
    ft = m.forecaster(size=S).predict(x, event_id="e", seed=123)
    zs = NowcastNetZS(n_members=8, model_fn=load_model(S, 1, "cpu"), size=S).predict(x, event_id="e", seed=123)
    assert ft.shape == (8, 20, S, S) and np.array_equal(ft, zs)


def test_evolution_stage_trains_only_the_evolution_network():
    m, opts = make(accum=2)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    logs = [m.training_step(batch(seed=s), opts, s) for s in range(2)]
    after = m.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed and all(k.startswith("net.evo_net.") for k in changed)
    assert not any("running_" in k or "_u" in k[-3:] for k in changed)  # frozen BN statistics / SN vectors
    assert all(np.isfinite(lg["loss"]) for lg in logs)


def test_accumulation_steps_only_every_accum_batches():
    m, opts = make(accum=3)
    w = next(m.net.evo_net.parameters()).clone()
    m.training_step(batch(), opts, 0)
    m.training_step(batch(), opts, 1)
    assert torch.equal(w, next(m.net.evo_net.parameters()))
    m.training_step(batch(), opts, 2)
    assert not torch.equal(w, next(m.net.evo_net.parameters()))


def test_gan_step_updates_all_three_networks():
    m, opts = make(stage="gan", accum=1, k=2, lr=1e-4)
    assert set(opts) == {"disc", "gen", "evo"} and opts["evo"].param_groups[0]["lr"] == pytest.approx(1e-5)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    logs = m.training_step(batch(1), opts, 0)
    after = m.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert any(k.startswith("disc.") for k in changed)
    assert any(k.startswith("net.evo_net.") for k in changed)
    assert any(k.startswith(("net.gen_enc.", "net.gen_dec.", "net.proj.")) for k in changed)
    assert all(np.isfinite(v) for v in logs.values()) and {"j_adv", "j_pool", "j_disc", "j_evo"} <= set(logs)
    assert all(p.requires_grad for p in m.disc.parameters())


def test_gan_refuses_accumulation_and_unknown_stage():
    cfg = TrainConfig(run="x", model="nowcastnet_ft", crop=S, batch_size=1)
    with pytest.raises(ValueError):
        NowcastNetFT(cfg, stage="gan", accum=4)
    with pytest.raises(ValueError):
        NowcastNetFT(cfg, stage="diffusion")


def test_step2_loads_step1_checkpoint(tmp_path):
    m, opts = make(accum=1, lr=1e-3)
    m.training_step(batch(), opts, 0)
    torch.save({"model": m.state_dict()}, tmp_path / "ckpt.pt")
    g, _ = make(stage="gan", accum=1, init=str(tmp_path / "ckpt.pt"))
    assert all(torch.equal(v, g.net.state_dict()[k]) for k, v in m.net.state_dict().items())


def test_eval_forecaster_scores_the_selected_checkpoint(tmp_path):
    from nhabe.models.nowcastnet_ft import eval_forecaster

    m, _ = make(stage="gan", accum=1)
    with torch.no_grad():  # weights that differ from the MRMS ones the constructor loads
        for p in m.net.gen_dec.parameters():
            p.add_(0.01)
    run = tmp_path / "runs" / "ft_gan"
    run.mkdir(parents=True)
    torch.save({"model": m.state_dict()}, run / "ckpt_best.pt")
    (run / "selected.json").write_text('{"chosen": "best"}')
    (tmp_path / "ft.toml").write_text(f'run = "ft_gan"\nmodel = "nowcastnet_ft"\ncrop = {S}\nbatch_size = 2\n'
                                      '[model_args]\nstage = "gan"\naccum = 1\ninit = "absent.pt"\n')
    f = eval_forecaster({"train_config": "ft.toml", "device": "cpu", "size": S, "n_members": 2}, repo=tmp_path)
    assert f.name == "ft_gan" and f.checkpoint == run / "ckpt_best.pt" and f.n_members == 2
    m.n_members = 2
    x = np.random.default_rng(0).gamma(0.5, 4.0, (9, S, S)).astype(np.float32)
    np.testing.assert_array_equal(f.predict(x, event_id="202108011200", seed=3),
                                  m.forecaster(S).predict(x, event_id="202108011200", seed=3))

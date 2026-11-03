"""STLDM wrapper and Forecaster (M1-07), on a tiny configuration on CPU. Real-size checks run in the GPU smoke."""

import numpy as np
import pytest
import torch

from nhabe.forecasters.base import check_output
from nhabe.models.stldm import STLDM, from_unit, model_config, to_unit
from nhabe.train.api import TrainConfig

TINY = {"vp_param": {"hid_S": 8, "hid_T": 32, "N_T": 2, "groups": 4},
        "stldm_param": {"in_ch": 8, "chs_mult": [1, 2], "num_groups": 4, "heads": 2, "dim_head": 8, "base_ch": 16,
                        "patch_size": 4},
        "param": {"timesteps": 10, "sampling_timesteps": 2}}


def make(crop=32, **kw):
    cfg = TrainConfig(run="stldm_tiny", model="stldm", crop=crop, batch_size=2, lr=1e-4)
    m = STLDM(cfg, overrides=TINY, **kw).train()
    return m, {"main": torch.optim.AdamW(m.parameters(), lr=1e-4)}


def batch(b=2, s=32):
    g = torch.Generator().manual_seed(0)
    return {"x": torch.rand(b, 9, s, s, generator=g) * 30, "y": torch.rand(b, 20, s, s, generator=g) * 30,
            "mask": torch.ones(b, 20, s, s, dtype=torch.bool)}


def test_unit_scale_round_trip_and_cap():
    r = torch.tensor([0.0, 0.5, 10.0, 128.0, 300.0])
    assert torch.allclose(from_unit(to_unit(r)), r.clamp(max=128), rtol=1e-5, atol=1e-5)
    assert to_unit(torch.tensor([128.0])).item() == pytest.approx(1.0)


def test_config_keeps_upstream_hyperparameters():
    c = model_config(256)
    assert c["vp_param"]["shape_in"] == (9, 1, 256, 256) and c["vp_param"]["shape_out"] == (20, 1, 256, 256)
    assert c["param"] == {"timesteps": 50, "sampling_timesteps": 20, "objective": "pred_v"}
    assert c["stldm_param"]["patch_size"] == 16 and c["vp_param"]["hid_T"] == 512


def test_final_checkpoint_choice_runs_on_val_indep():
    """D-41: the shared loop reads `select_split`; all val (3,373 cases) would cost ~6 h per checkpoint and member."""
    m, _ = make()
    assert m.select_split == "val_indep"


def test_training_step_updates_and_logs_every_loss():
    m, opt = make()
    w = next(m.parameters()).clone()
    logs = m.training_step(batch(), opt, 0)
    assert {"recon", "mu", "diff", "prior"} <= set(logs) and np.isfinite(logs["loss"])
    assert not torch.equal(w, next(m.parameters()))


def test_loader_crops_are_cut_to_the_model_crop():
    """The loader gives the sampler's crop (256² on the GPU); STLDM at crop 128 must see 128² (27/10 smoke OOM)."""
    m, opt = make(crop=32)
    b = batch(s=64)
    x = m.sub_crop(b["x"], 3)
    assert x.shape == (2, 9, 32, 32) and torch.equal(x, m.sub_crop(b["x"], 3))
    y = m.sub_crop(b["y"], 3)
    i, j = next((i, j) for i in range(33) for j in range(33) if torch.equal(b["x"][0, :, i:i + 32, j:j + 32], x[0]))
    assert torch.equal(y[0], b["y"][0, :, i:i + 32, j:j + 32])  # input and target from the same window
    seen = []
    p = next(m.parameters())
    m.net.compute_loss = lambda xu, yu: seen.append((xu.shape, yu.shape)) or (p.sum() * 0,) * 4
    m.training_step(b, opt, 0)
    assert seen == [((2, 9, 1, 32, 32), (2, 20, 1, 32, 32))]
    assert m.sub_crop(b["x"][..., :32, :32], 0).shape[-1] == 32  # already at the model crop: unchanged


def test_forecaster_contract_on_a_larger_grid_and_seeds():
    m, _ = make(crop=32, n_members=2, sampling_steps=2)
    m.eval()
    f = m.forecaster()
    x = (np.random.default_rng(0).random((9, 64, 64)) * 20).astype(np.float32)
    x[:, :3] = np.nan
    y = f.predict(x, event_id="e", seed=5)
    check_output(f.name, "e", y, n_members=2, shape_hw=(64, 64))  # trained at 32², scored at 64²
    assert np.array_equal(y, f.predict(x, event_id="e", seed=5)) and not np.array_equal(y[0], y[1])
    state = torch.random.get_rng_state()
    f.predict(x, event_id="e", seed=6)
    assert torch.equal(state, torch.random.get_rng_state())  # the global RNG is left alone


def test_eval_forecaster_loads_the_checkpoint_with_the_eval_ensemble(tmp_path):
    """`nhabe eval` (MODELS["stldm"]): weights from ckpt, n_members / sampling_steps from the eval config (D-41)."""
    import tomlkit

    from nhabe.models.stldm import STLDMForecaster, eval_forecaster

    m, _ = make(crop=32, n_members=2, sampling_steps=2)
    m.eval()
    train_toml = tmp_path / "stldm_tiny.toml"
    train_toml.write_text(tomlkit.dumps({"run": "stldm_tiny", "model": "stldm", "crop": 32, "batch_size": 2,
                                         "model_args": {"n_members": 2, "sampling_steps": 2, "overrides": TINY}}))
    ckpt = tmp_path / "ckpt_last.pt"
    torch.save({"model": m.state_dict(), "step": 0}, ckpt)
    f = eval_forecaster({"train_config": str(train_toml), "ckpt": str(ckpt), "n_members": 3, "device": "cpu"})
    assert (f.n_members, f.sampling_steps, f.checkpoint, f.name) == (3, 2, ckpt, "stldm_tiny")
    x = (np.random.default_rng(1).random((9, 32, 32)) * 20).astype(np.float32)
    want = STLDMForecaster(m.net, "w", 3, 2, tile=32).predict(x, event_id="e", seed=4)
    assert np.array_equal(f.predict(x, event_id="e", seed=4), want) and f.tile == 32


def test_tile_starts_cover_the_grid():
    from nhabe.models.stldm import tile_starts

    assert tile_starts(32, 8) == [0, 8, 16, 24] and tile_starts(12, 8) == [0, 4] and tile_starts(8, 8) == [0]


def test_tiled_sampling_on_one_tile_is_the_upstream_sample():
    from nhabe.models.stldm import sample_tiled

    m, _ = make(crop=32)
    m.eval()
    net = m.net
    net.sampling_timesteps, net.is_ddim_sampling = 2, True
    xu = to_unit(torch.rand(1, 9, 1, 32, 32, generator=torch.Generator().manual_seed(0)) * 30)
    torch.manual_seed(3)
    want, _ = net.sample(xu)
    torch.manual_seed(3)
    assert torch.equal(sample_tiled(net, xu, 32), want)


@pytest.mark.parametrize("grid", [64, 48])  # 48: a remainder, covered by an overlapping last tile
def test_denoiser_sees_only_training_size_windows(grid):
    """29/10: sampled on the full grid, the 128²-trained denoiser gave half the rain and CSI(>=1) 0.04 (stldm run)."""
    from nhabe.models.stldm import sample_tiled

    m, _ = make(crop=32)
    m.eval()
    net = m.net
    net.sampling_timesteps, net.is_ddim_sampling = 2, True
    seen, backbone_in = [], []
    unet_forward, backbone_forward = net.diff_unet.forward, net.backbone.forward
    net.diff_unet.forward = lambda x, t, conds=None: seen.append(x.shape) or unet_forward(x, t, conds=conds)
    net.backbone.forward = lambda x: backbone_in.append(x.shape) or backbone_forward(x)
    xu = to_unit(torch.rand(1, 9, 1, grid, grid, generator=torch.Generator().manual_seed(0)) * 30)
    y = sample_tiled(net, xu, 32)
    n = len(range(0, grid - 32 + 1, 32)) + (grid % 32 > 0)
    assert y.shape == (1, 20, 1, grid, grid) and torch.isfinite(y).all()
    assert backbone_in == [(1, 9, 1, grid, grid)]  # the condition sees the whole grid
    assert seen == [(n * n, 20, 8, 8, 8)] * 2  # 2 DDIM steps, n² latent tiles of 32 / 4 px, 8 channels


def finished_run(root, monkeypatch, m):
    """`m` saved as the finished run runs/stldm_tiny of a repo at `root` (meta.json, selected.json, checkpoint)."""
    import json

    import nhabe.paths

    run = root / "runs" / "stldm_tiny"
    run.mkdir(parents=True)
    torch.save({"model": m.state_dict()}, run / "ckpt_last.pt")
    (run / "meta.json").write_text(json.dumps({"config": {"crop": 32, "model_args": {"overrides": TINY}}}))
    (run / "selected.json").write_text('{"chosen": "last"}')
    monkeypatch.setattr(nhabe.paths, "REPO", root)


def test_frozen_vae_is_the_runs_vae(tmp_path, monkeypatch):
    """A-latent reads the VAE of a finished STLDM run: meta.json (crop, overrides) + the selected checkpoint."""
    from nhabe.models.stldm import frozen_vae

    m, _ = make(crop=32)
    finished_run(tmp_path, monkeypatch, m)
    f = frozen_vae("stldm_tiny", scale=0.5)
    want = m.net.backbone.vae.state_dict()
    assert f.c == 8 and f.scale == 0.5 and all(torch.equal(v, f.vae.state_dict()[k]) for k, v in want.items())
    rain = torch.rand(1, 20, 32, 32) * 30
    mu, _ = m.net.backbone.vae.encode(to_unit(rain).reshape(20, 1, 32, 32))
    assert torch.allclose(f.encode(rain), mu.reshape(1, 160, 8, 8) / 0.5)


def test_frozen_from_trains_only_the_denoiser_on_the_scaled_latent(tmp_path, monkeypatch):
    """stldm_s017 (30/10): backbone (VAE + translator) from a finished run, frozen with its BatchNorm statistics;
    the denoiser learns E(y) / s under the condition hid_mu / s; the forecaster decodes with the same s."""
    src, _ = make(crop=32)
    finished_run(tmp_path, monkeypatch, src)
    m, opt = make(crop=32, frozen_from="stldm_tiny", latent_scale=0.5, p_uncond=0.0)
    want = src.net.backbone.state_dict()
    assert all(torch.equal(v, m.net.backbone.state_dict()[k]) for k, v in want.items())
    opt = {"main": torch.optim.AdamW([p for g in m.param_groups(m.cfg)["main"] for p in g["params"]], lr=1e-3)}
    assert sum(p.numel() for g in opt["main"].param_groups for p in g["params"]) == sum(
        p.numel() for p in m.net.diff_unet.parameters())
    assert not m.net.backbone.training and m.net.diff_unet.training
    seen = []
    p_losses = m.net.p_losses
    m.net.p_losses = lambda z0, t, cond=None: seen.append((z0, cond)) or p_losses(z0, t, cond=cond)
    b = batch()
    w = next(m.net.diff_unet.parameters()).clone()
    logs = m.training_step(b, opt, 0)
    assert set(logs) == {"loss", "diff"} and np.isfinite(logs["loss"])
    assert all(torch.equal(v, m.net.backbone.state_dict()[k]) for k, v in want.items())  # buffers too
    assert not torch.equal(w, next(m.net.diff_unet.parameters()))
    z0, cond = seen[0]
    y = to_unit(b["y"])[:, :, None]
    mu, _ = m.net.backbone.vae.encode(y.flatten(0, 1))
    assert torch.allclose(z0, mu.reshape(2, 20, 8, 8, 8) / 0.5) and cond.shape == (40, 8, 8, 8)
    m.p_uncond = 1.0
    m.training_step(b, opt, 1)
    assert seen[1][1] is None  # the unconditional share
    assert m.forecaster().latent_scale == 0.5


def test_scaled_sampling_divides_the_condition_and_rescales_the_decode():
    from nhabe.models.stldm import sample_tiled

    m, _ = make(crop=32)
    m.eval()
    net = m.net
    net.sampling_timesteps, net.is_ddim_sampling = 2, True
    conds, decoded = [], []
    # a denoiser that always predicts x0 = 0.3: the sampled latent is then 0.3 exactly
    net.model_predictions = lambda z, t, cond, **kw: conds.append(cond) or (None, torch.full_like(z, 0.3))
    decode = net.backbone.vae.decode
    net.backbone.vae.decode = lambda z: decoded.append(z) or decode(z)
    xu = to_unit(torch.rand(1, 9, 1, 32, 32, generator=torch.Generator().manual_seed(0)) * 30)
    torch.manual_seed(1)
    sample_tiled(net, xu, 32, 0.5)
    torch.manual_seed(1)
    _, cond = net.backbone(xu)
    assert torch.allclose(conds[0], cond / 0.5)
    # decoded: [the backbone's own mean forecast, sample_tiled's latent, the reference backbone call above]
    assert torch.allclose(decoded[1], torch.full_like(decoded[1], 0.15))  # s · z


def test_tiled_sampling_refuses_ancestral_sampling():
    from nhabe.models.stldm import sample_tiled

    m, _ = make(crop=32)
    m.net.sampling_timesteps, m.net.is_ddim_sampling = 10, False
    with pytest.raises(ValueError, match="DDIM"):
        sample_tiled(m.net, torch.zeros(1, 9, 1, 64, 64), 32)

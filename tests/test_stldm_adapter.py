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


def test_training_step_updates_and_logs_every_loss():
    m, opt = make()
    w = next(m.parameters()).clone()
    logs = m.training_step(batch(), opt, 0)
    assert {"recon", "mu", "diff", "prior"} <= set(logs) and np.isfinite(logs["loss"])
    assert not torch.equal(w, next(m.parameters()))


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

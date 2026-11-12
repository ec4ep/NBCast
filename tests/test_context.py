"""Time context of the context rows (D-46): features of t0, the crop wrapper, ModelB(time_ctx=True); CPU."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nhabe.models.context import (
    N_CLIM,
    N_TIME,
    ContextCrops,
    HourlyClimatology,
    TimeContextCrops,
    accumulate,
    smooth,
    time_features,
    train_days,
)
from nhabe.models.model_b import ModelB, TorchForecaster
from nhabe.models.simvp import SimVP
from nhabe.train.api import TrainConfig

SMALL = {"hid_s": 8, "hid_t": 16, "n_s": 2, "n_t": 2}


def test_features_are_the_local_hour_and_season_of_t0():
    # first frame 12:20 UTC -> t0 13:40 UTC -> 20:40 local (UTC+7), 1 July 2020 = day 183
    f = time_features("202007011220")
    hour = 20 + 40 / 60
    doy = 182 + hour / 24
    np.testing.assert_allclose(f, [np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
                                   np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)], atol=1e-6)
    assert f.shape == (N_TIME,) and f.dtype == np.float32


def test_same_hour_next_day_keeps_the_hour_and_crossing_midnight_changes_the_date():
    a, b = time_features("202007011220"), time_features("202007021220")
    np.testing.assert_allclose(a[:2], b[:2], atol=1e-6)
    assert not np.allclose(a[2:], b[2:])
    late = time_features("202012311700")  # t0 18:20 UTC = 01:20 local on 1 January: season wraps to its start
    np.testing.assert_allclose(late[2:], [np.sin(2 * np.pi * (1 + 20 / 60) / 24 / 365.25),
                                          np.cos(2 * np.pi * (1 + 20 / 60) / 24 / 365.25)], atol=1e-6)


class FakeCrops:
    sample_weights = np.ones(2)

    def __len__(self):
        return 2

    def __getitem__(self, k):
        return {"event_id": ["202007011220", "202101051750"][k], "x": np.zeros((9, 4, 4), np.float32)}

    def set_epoch(self, epoch):
        self.epoch = epoch


def test_crop_wrapper_adds_the_features_of_each_window():
    ds = TimeContextCrops(FakeCrops())
    assert len(ds) == 2 and ds.sample_weights is FakeCrops.sample_weights
    np.testing.assert_array_equal(ds[1]["tctx"], time_features("202101051750"))
    ds.set_epoch(3)
    assert ds.crops.epoch == 3


def model(prior=None):
    torch.manual_seed(0)
    return ModelB(TrainConfig(run="b_time", model="model_b", lr=1e-3), loss="wl1", prior=prior, time_ctx=True,
                  **SMALL)


def batch(n=2, size=32):
    g = torch.Generator().manual_seed(1)
    x = torch.rand(n, 9, size, size, generator=g) * 20
    return {"x": x, "y": torch.roll(x[:, -1:], 2, dims=-1).repeat(1, 20, 1, 1),
            "mask": torch.ones(n, 20, size, size, dtype=torch.bool),
            "tctx": torch.from_numpy(np.stack([time_features("202007011220"), time_features("202007010220")]))}


@pytest.mark.parametrize("prior", [None, "random"])
def test_model_reads_4_more_frames_and_uses_them(prior):
    m = model(prior).eval()
    assert m.net.t_in == (29 if prior else 9) + N_TIME
    b = batch()
    with pytest.raises(ValueError, match="tctx"):
        m.forward_t(b["x"])
    with torch.no_grad():
        noon, night = m.forward_t(b["x"], tctx=b["tctx"]), m.forward_t(b["x"], tctx=b["tctx"].flip(0))
    assert not torch.allclose(noon, night)  # the same radar frames, another time of day -> another forecast


def test_training_step_and_forecaster_take_the_context():
    m = model()
    logs = m.training_step(batch(), {"main": torch.optim.SGD(m.parameters(), lr=0.0)}, 0)
    assert np.isfinite(logs["loss"])
    m.eval()
    x = batch()["x"][0].numpy()
    y = TorchForecaster(m, "b_time").predict(x, event_id="202007011220", seed=0)
    with torch.no_grad():
        ref = m.predict_mm(torch.from_numpy(x)[None], tctx=torch.from_numpy(time_features("202007011220"))[None])
    np.testing.assert_allclose(y, ref.clamp(min=0).numpy(), rtol=1e-5, atol=1e-6)


# --- B4-ctx (D-50): hourly climatology and FiLM ---------------------------------------------------------------

def hour_maps(size=8):
    """Map h is the constant h: interpolated values read off as hours."""
    return HourlyClimatology(np.stack([np.full((size, size), h, np.float32) for h in range(24)]))


def test_climatology_maps_at_t0_plus_1_2_3_hours_linear_and_circular():
    clim = hour_maps()
    # t0 = 12:20 UTC + 80 min + 7 h = 20:40 local -> 21:40, 22:40, 23:40 (the last between 23 and 0 -> 23·⅓)
    m = clim.at("202007011220")
    assert m.shape == (N_CLIM, 8, 8) and m.dtype == np.float32
    np.testing.assert_allclose(m[:, 0, 0], [21 + 2 / 3, 22 + 2 / 3, (1 / 3) * 23], rtol=1e-6)


def test_climatology_round_trips_through_its_file(tmp_path):
    clim = HourlyClimatology(np.random.default_rng(0).random((24, 4, 4)).astype(np.float32), {"n_days": 3})
    clim.save(tmp_path / "c.npz")
    back = HourlyClimatology.load(tmp_path / "c.npz")
    np.testing.assert_allclose(back.maps, clim.maps, atol=1e-3)
    assert back.meta == {"n_days": 3}


def test_train_days_exclude_val_test_and_buffer_days():
    manifest = {"train": ["202007050000", "202007060000", "202007070000"], "val": ["202007060300"],
                "test": ["202304010000"], "buffer_days": ["2020-07-07"]}
    assert train_days(manifest) == {"20200705"}


def test_counts_are_binned_by_local_hour_and_skip_missing_pixels():
    rain = np.array([[10.0, 1.0], [np.nan, 6.0]], np.float32)
    wet, valid = accumulate([("202007051000", rain), ("202007051010", rain)], (2, 2))  # 10:00 UTC = 17 local
    assert wet[17].tolist() == [[2, 0], [0, 2]] and valid[17].tolist() == [[2, 2], [0, 2]]
    assert wet.sum() == wet[17].sum() and valid.sum() == valid[17].sum()


def test_smoothing_keeps_a_uniform_frequency_uniform_up_to_the_edges():
    valid = np.full((24, 16, 16), 10.0)
    freq = smooth(0.3 * valid, valid, sigma_px=2.0)
    np.testing.assert_allclose(freq, 0.3, rtol=1e-6)


def test_context_crops_cut_the_maps_at_the_crop_origin():
    rng = np.random.default_rng(1)
    clim = HourlyClimatology(rng.random((24, 16, 16)).astype(np.float32))

    class Crops(FakeCrops):
        def __getitem__(self, k):
            return {"event_id": "202007011220", "x": np.zeros((9, 4, 4), np.float32), "origin": np.array([3, 5])}

    item = ContextCrops(Crops(), clim)[0]
    np.testing.assert_array_equal(item["clim"], clim.at("202007011220")[:, 3:7, 5:9])
    np.testing.assert_array_equal(item["tctx"], time_features("202007011220"))
    assert "clim" not in ContextCrops(Crops())[0] and TimeContextCrops is ContextCrops


def test_simvp_film_none_or_zero_is_the_plain_network_and_nonzero_changes_it():
    torch.manual_seed(0)
    net = SimVP(t_in=9, t_out=20, **SMALL).eval()
    x = torch.rand(2, 9, 1, 16, 16)
    zeros = torch.zeros(2, 20 * SMALL["hid_s"])
    with torch.no_grad():
        plain, zero = net(x), net(x, film=(zeros, zeros))
        moved = net(x, film=(zeros + 0.5, zeros))
    torch.testing.assert_close(plain, zero)
    assert not torch.allclose(plain, moved)


def ctx_model(film=True, clim=True):
    torch.manual_seed(0)
    return ModelB(TrainConfig(run="b_ctx", model="model_b", lr=1e-3), loss="wl1", prior="random", film_ctx=film,
                  clim_ctx=clim, climatology=hour_maps(32) if clim else None, **SMALL)


def test_b4_ctx_starts_as_its_base_and_reads_the_context_once_film_is_trained():
    m = ctx_model(clim=False).eval()
    assert m.net.t_in == 29 and m.film[-1].out_features == 2 * 20 * SMALL["hid_s"]
    b = batch()
    with pytest.raises(ValueError, match="tctx"):
        m.forward_t(b["x"])
    with torch.no_grad():
        a, a2 = m.forward_t(b["x"], tctx=b["tctx"]), m.forward_t(b["x"], tctx=b["tctx"].flip(0))
        torch.testing.assert_close(a, a2)  # zero-initialised FiLM: the time does not matter yet
        torch.nn.init.normal_(m.film[-1].weight, std=0.1)
        assert not torch.allclose(m.forward_t(b["x"], tctx=b["tctx"]), m.forward_t(b["x"], tctx=b["tctx"].flip(0)))


def test_velocity_on_b4_ctx_starts_as_b4_ctx():
    """C on B4-ctx (D-57): C's init places the base model's frames contiguously after the 13 new velocity frames, so
    the climatology frames must stay next to the rain frames; at init C-ctx gives B4-ctx's rain and probabilities."""
    torch.manual_seed(0)
    kw = dict(loss="wl1", prior="random", film_ctx=True, clim_ctx=True, climatology=hour_maps(32), exceedance=True,
              **SMALL)
    src = ModelB(TrainConfig(run="b4_ctx", model="model_b"), **kw)
    torch.nn.init.normal_(src.film[-1].weight, std=0.1)  # a trained FiLM, so the time context matters
    src.eval()
    c = ModelB(TrainConfig(run="c_ctx", model="model_b"), velocity=True, **kw)
    c.load_init(src.state_dict())
    c.eval()
    b = batch()
    clim = torch.from_numpy(np.stack([src.climatology.at(e) for e in ("202007011220", "202007010220")]))
    with torch.no_grad():
        y_c, p_c = c.predict_mm(b["x"], with_probs=True, vel=torch.randn(2, 13, 32, 32), tctx=b["tctx"], clim=clim)
        y_s, p_s = src.predict_mm(b["x"], with_probs=True, tctx=b["tctx"], clim=clim)
    torch.testing.assert_close(y_c, y_s, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(p_c, p_s, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("prior", [None, "random"])
def test_ctx_facl_rows_train_and_forecast_with_the_exceedance_head(prior):
    """D-65: FACL + context + exceedance head on both backbones (no prior = B1-ctx-FACL, prior = B4-ctx-FACL)."""
    torch.manual_seed(0)
    m = ModelB(TrainConfig(run="b_ctx_facl", model="model_b", lr=1e-3), loss="wl1", prior=prior, film_ctx=True,
               clim_ctx=True, climatology=hour_maps(32), facl=0.005, facl_alpha=0.1, exceedance=True, lam_cls=0.1,
               **SMALL)
    m.cfg.max_steps = 100
    b = batch()
    clim = torch.from_numpy(np.stack([m.climatology.at(e) for e in ("202007011220", "202007010220")]))
    opt = {"main": torch.optim.SGD(m.parameters(), lr=0.0)}
    for step in (0, 99):  # FCL at the start of the FACL schedule, FAL at its end
        assert np.isfinite(m.training_step(b | {"clim": clim}, opt, step)["loss"])
    m.eval()
    fc = TorchForecaster(m, "b_ctx_facl")
    y = fc.predict(b["x"][0].numpy(), event_id="202007011220", seed=0)
    assert y.shape == (1, 20, 32, 32) and np.isfinite(y).all()
    assert fc.exceedance_probs.shape[-3:] == (20, 32, 32)


def test_climatology_frames_are_read_and_the_forecaster_builds_both_contexts():
    m = ctx_model()
    assert m.net.t_in == 29 + N_CLIM
    b = batch()
    clim = torch.from_numpy(np.stack([m.climatology.at(e) for e in ("202007011220", "202007010220")]))
    with pytest.raises(ValueError, match="clim"):
        m.forward_t(b["x"], tctx=b["tctx"])
    logs = m.training_step(b | {"clim": clim}, {"main": torch.optim.SGD(m.parameters(), lr=0.0)}, 0)
    assert np.isfinite(logs["loss"])
    m.eval()
    x = b["x"][0].numpy()
    y = TorchForecaster(m, "b_ctx").predict(x, event_id="202007011220", seed=0)
    with torch.no_grad():
        ref = m.predict_mm(torch.from_numpy(x)[None], tctx=torch.from_numpy(time_features("202007011220"))[None],
                           clim=clim[:1])
    np.testing.assert_allclose(y, ref.clamp(min=0).numpy(), rtol=1e-5, atol=1e-6)


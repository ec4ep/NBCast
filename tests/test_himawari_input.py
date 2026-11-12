"""Satellite row (D-66): Himawari channels of a case, the shuffled control, crops, and ModelB's sat_film branch."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nhabe.data.himawari import BT_MEAN, BT_SCALE, DK, K0, N_SAT, SatCrops, SatReader, shuffled_days
from nhabe.models.context import time_features
from nhabe.models.model_b import ModelB
from nhabe.train.api import TrainConfig

SMALL = {"hid_s": 8, "hid_t": 16, "n_s": 2, "n_t": 2}
CASE = "202108011200"  # start 12:00, t0 12:80 -> 13:20; slots 12:00, 12:30, 13:00


def write_slot(root, slot, size=16, kelvin=(230.0, 250.0, 260.0), missing_px=False):
    code = np.stack([np.full((size, size), round((k - K0) / DK), np.uint8) for k in kelvin])
    if missing_px:
        code[:, 0, 0] = 0
    (root / slot[:8]).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / slot[:8] / f"{slot}.npz", bt=code, sat=np.int8(8))


def test_a_case_reads_three_slots_ending_20_minutes_before_t0():
    assert SatReader.slots(CASE) == ["202108011200", "202108011230", "202108011300"]


def test_channels_are_the_three_bands_of_each_slot_then_availability(tmp_path):
    for k, s in enumerate(SatReader.slots(CASE)):
        write_slot(tmp_path, s, kelvin=(220.0 + k, 250.0 + k, 280.0 + k), missing_px=(k == 1))
    x = SatReader(tmp_path).input(CASE)
    assert x.shape == (N_SAT, 16, 16) and x.dtype == np.float32
    expect = [(220.0 + k + d - BT_MEAN) / BT_SCALE for k in range(3) for d in (0.0, 30.0, 60.0)]
    np.testing.assert_allclose(x[:9, 5, 5], expect, atol=DK / 2 / BT_SCALE + 1e-6)
    assert np.all(x[3:6, 0, 0] == 0.0)  # a missing pixel is 0
    assert np.all(x[9] == 1.0)


def test_a_missing_slot_is_zero_and_clears_the_availability(tmp_path):
    s0, s1, s2 = SatReader.slots(CASE)
    write_slot(tmp_path, s0)
    write_slot(tmp_path, s2)
    x = SatReader(tmp_path).input(CASE)
    assert np.all(x[3:6] == 0.0) and np.all(x[9] == 0.0) and not np.all(x[0:3] == 0.0)
    (tmp_path / "none").mkdir()
    empty = SatReader(tmp_path / "none").input(CASE)  # no slot at all: the full grid, all zero
    assert empty.shape == (N_SAT, 512, 512) and not empty.any()


def test_shuffled_days_stay_in_their_month_and_never_map_to_themselves():
    days = [f"202107{d:02d}" for d in range(1, 31)] + [f"202108{d:02d}" for d in range(1, 5)] + ["20210901"]
    m = shuffled_days(days, seed=3)
    assert m == shuffled_days(days, seed=3)  # fixed by the seed
    assert "20210901" not in m  # a month with one day has no other day to borrow
    for d, e in m.items():
        assert d != e and d[:6] == e[:6]
    assert sorted(m.values()) == sorted(m)  # a permutation inside each month


def test_shuffled_reader_reads_the_same_time_of_another_day(tmp_path):
    for day in ("20210801", "20210802"):
        for s in SatReader.slots(day + "1200"):
            write_slot(tmp_path, s, kelvin=(200.0 if day.endswith("1") else 300.0,) * 3)
    real, shuf = SatReader(tmp_path).input(CASE), SatReader(tmp_path, shuffle=0).input(CASE)
    assert real[1, 3, 3] < 0 < shuf[1, 3, 3]  # 1 Aug cold, its shuffled partner (2 Aug) warm, same 12:00 slots
    assert shuf[9].min() == 1.0


class FakeCrops:
    sample_weights = np.ones(1)

    def __len__(self):
        return 1

    def __getitem__(self, k):
        return {"x": np.zeros((9, 8, 8), np.float32), "origin": (4, 2), "event_id": CASE}


def test_crops_cut_the_satellite_at_the_rain_window(tmp_path):
    for s in SatReader.slots(CASE):
        write_slot(tmp_path, s, size=16)
    reader = SatReader(tmp_path)
    item = SatCrops(FakeCrops(), reader)[0]
    np.testing.assert_array_equal(item["sat"], reader.input(CASE)[:, 4:12, 2:10])


def model(**kw):
    torch.manual_seed(0)
    return ModelB(TrainConfig(run="b_sat", model="model_b", lr=1e-3), loss="wl1", exceedance=True, **SMALL, **kw)


def test_satellite_branch_starts_as_its_base_and_is_read_once_trained():
    base, m = model(prior="random"), model(prior="random", sat_film=True)
    m.load_init(base.state_dict())  # only the zero-initialised branch is new
    x = torch.rand(2, 9, 32, 32) * 10
    sat = torch.randn(2, N_SAT, 32, 32)
    m.eval()
    base.eval()
    with torch.no_grad():
        torch.testing.assert_close(m.predict_mm(x, sat=sat), base.predict_mm(x))
        torch.nn.init.normal_(m.sfilm.out.weight, std=0.05)
        assert not torch.allclose(m.predict_mm(x, sat=sat), m.predict_mm(x, sat=torch.zeros_like(sat)))
    with pytest.raises(ValueError, match="sat"):
        m.predict_mm(x)
    groups = m.param_groups(m.cfg)["main"]
    assert sum({id(p) for p in g["params"]} == {id(p) for p in m.sfilm.parameters()} for g in groups) == 1


def test_satellite_adds_to_the_time_film_of_the_context_row():
    from nhabe.models.context import HourlyClimatology

    hours = HourlyClimatology(np.stack([np.full((32, 32), h, np.float32) for h in range(24)]))
    kw = {"prior": "random", "film_ctx": True, "clim_ctx": True, "climatology": hours}
    ctx, both = model(**kw), model(sat_film=True, **kw)
    both.load_init(ctx.state_dict())
    torch.nn.init.normal_(ctx.film[-1].weight, std=0.1)  # a trained time FiLM ...
    both.load_init(ctx.state_dict())  # ... is kept, and the satellite branch adds zero at first
    x = torch.rand(2, 9, 32, 32) * 10
    tctx = torch.from_numpy(np.stack([time_features(CASE), time_features("202108010200")]))
    clim = torch.from_numpy(np.stack([ctx.climatology.at(e) for e in (CASE, "202108010200")]))
    ctx.eval()
    both.eval()
    with torch.no_grad():
        ref = ctx.predict_mm(x, tctx=tctx, clim=clim)
        torch.testing.assert_close(both.predict_mm(x, tctx=tctx, clim=clim, sat=torch.randn(2, N_SAT, 32, 32)), ref)
        torch.nn.init.normal_(both.sfilm.out.weight, std=0.05)
        assert not torch.allclose(both.predict_mm(x, tctx=tctx, clim=clim, sat=torch.randn(2, N_SAT, 32, 32)), ref)


def test_one_per_pixel_branch_and_the_shuffle_needs_the_branch():
    with pytest.raises(ValueError, match="one per-pixel"):
        model(cmax_film=True, sat_film=True)
    with pytest.raises(ValueError, match="sat_shuffle"):
        model(sat_shuffle=1)


def test_forecaster_reads_the_case_satellite(tmp_path):
    for s in SatReader.slots(CASE):
        write_slot(tmp_path, s, size=32)
    m = model(sat_film=True).eval()
    torch.nn.init.normal_(m.sfilm.out.weight, std=0.05)
    m.sat_reader = SatReader(tmp_path)
    x = np.random.default_rng(0).random((9, 32, 32), dtype=np.float32) * 10
    y = m.forecaster().predict(x, event_id=CASE, seed=0)
    with torch.no_grad():
        ref = m.predict_mm(torch.from_numpy(x)[None], sat=torch.from_numpy(m.sat_reader.input(CASE))[None])
    np.testing.assert_allclose(y, ref.clamp(min=0).numpy(), rtol=1e-5, atol=1e-6)


def test_eval_key_sat_shuffle_scores_a_satellite_model_with_another_days_satellite(tmp_path, monkeypatch):
    import nhabe.models.model_b as mb

    m = model(sat_film=True).eval()
    m.checkpoint = tmp_path / "ckpt.pt"
    monkeypatch.setattr(mb, "load_trained", lambda *a, **k: m)
    monkeypatch.setattr(mb, "REPO", tmp_path)
    (tmp_path / "data" / "himawari" / "20210801").mkdir(parents=True)
    (tmp_path / "data" / "himawari" / "20210802").mkdir(parents=True)
    plain = mb.eval_forecaster({"train_config": "x.toml", "device": "cpu"})
    assert plain.model.sat_reader.shuffle is None
    shuf = mb.eval_forecaster({"train_config": "x.toml", "device": "cpu", "sat_shuffle": 1})
    assert shuf.model.sat_reader.shuffle == 1 and shuf.model.sat_reader.day_map == {"20210801": "20210802",
                                                                                     "20210802": "20210801"}

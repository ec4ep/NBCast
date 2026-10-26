"""Contingency counts per day (TASKS M0-06): thresholds are inclusive (>=), only eval_mask pixels count."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from nhabe.eval.contingency import DailyCounts, calendar_days, contingency, primary_endpoint, scores
from nhabe.eval.protocol import N_LEADS, PRIMARY_THRESHOLD, THRESHOLDS

H, M, F, R = range(4)
K10 = THRESHOLDS.index(PRIMARY_THRESHOLD)


def fields(value_pred: float, value_obs: float, shape=(N_LEADS, 4, 4)):
    return np.full(shape, value_pred, np.float32), np.full(shape, value_obs, np.float32), np.ones(shape, bool)


def test_forecast_at_threshold_is_event():
    pred, obs, mask = fields(10.0, 0.0, (N_LEADS, 1, 1))
    t = contingency(pred, obs, mask)
    assert t[0, K10, F] == 1 and t[0, K10, R] == 0


def test_observation_at_threshold_is_event():
    pred, obs, mask = fields(0.0, 10.0, (N_LEADS, 1, 1))
    t = contingency(pred, obs, mask)
    assert t[0, K10, M] == 1 and t[0, K10, H] == 0


def test_just_below_threshold_is_not_event():
    pred, obs, mask = fields(9.9, 9.9, (N_LEADS, 1, 1))
    t = contingency(pred, obs, mask)
    assert t[0, K10, R] == 1


def test_counts_conserve_mask():
    rng = np.random.default_rng(0)
    pred = rng.gamma(0.5, 6.0, (N_LEADS, 8, 8)).astype(np.float32)
    obs = rng.gamma(0.5, 6.0, (N_LEADS, 8, 8)).astype(np.float32)
    mask = rng.random((N_LEADS, 8, 8)) > 0.3
    t = contingency(pred, obs, mask)
    np.testing.assert_array_equal(t.sum(axis=2), np.repeat(mask.sum(axis=(1, 2))[:, None], len(THRESHOLDS), 1))


def test_nan_outside_mask_is_ignored():
    pred, obs, mask = fields(12.0, 12.0)
    obs[:, 0, 0] = np.nan
    mask[:, 0, 0] = False
    t = contingency(pred, obs, mask)
    assert t[:, K10, H].tolist() == [15] * N_LEADS


@pytest.mark.parametrize("which", ["pred", "obs"])
def test_nan_inside_mask_raises(which):
    pred, obs, mask = fields(1.0, 1.0)
    (pred if which == "pred" else obs)[3, 2, 2] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        contingency(pred, obs, mask)


def test_uint8_mask_rejected():
    pred, obs, mask = fields(1.0, 1.0)
    with pytest.raises(TypeError, match="bool"):
        contingency(pred, obs, mask.astype(np.uint8))


def test_member_axis_not_broadcast():
    pred, obs, mask = fields(1.0, 1.0)
    with pytest.raises(ValueError, match="shape"):
        contingency(pred[None], obs, mask)


def test_counts_are_int64():
    pred, obs, mask = fields(1.0, 1.0)
    assert contingency(pred, obs, mask).dtype == np.int64


def test_daily_axis_has_every_split_day():
    assert len(calendar_days("val")) == 99  # days 1-3 of 33 months, 07/2020 -> 03/2023
    assert len(calendar_days("test")) == 91  # 01/04 -> 30/06/2023
    assert calendar_days("val_indep") == calendar_days("val")


def test_case_counted_on_t0_day():
    daily = DailyCounts(calendar_days("val"))
    one = np.zeros((N_LEADS, len(THRESHOLDS), 4), np.int64)
    one[:, :, H] = 1
    daily.add_case("202108012330", one)  # t0 = first frame + 80 min = 2021-08-02 00:50
    assert daily.counts[daily.days.index(dt.date(2021, 8, 2)), 0, 0, H] == 1
    assert daily.counts.sum() == one.sum()


def test_case_outside_day_axis_raises():
    daily = DailyCounts(calendar_days("val"))
    with pytest.raises(KeyError):
        daily.add_case("202108101200", np.zeros((N_LEADS, len(THRESHOLDS), 4), np.int64))


def test_daily_counts_round_trip(tmp_path):
    daily = DailyCounts(calendar_days("test"))
    daily.counts[5, 2, 1, F] = 7
    daily.save(tmp_path / "daily_counts.npz")
    back = DailyCounts.load(tmp_path / "daily_counts.npz")
    assert back.days == daily.days
    np.testing.assert_array_equal(back.counts, daily.counts)


def test_p_is_mean_of_pooled_csi_leads_7_18():
    total = np.zeros((N_LEADS, len(THRESHOLDS), 4), np.int64)
    for lead in range(1, N_LEADS + 1):  # CSI at lead l is exactly l / 100
        total[lead - 1, K10] = [lead, 0, 100 - lead, 1000]
    assert primary_endpoint(total) == pytest.approx(np.mean(range(7, 19)) / 100)


def test_scores_formulas_and_empty_denominators():
    total = np.zeros((N_LEADS, len(THRESHOLDS), 4), np.int64)
    total[0, 0] = [3, 1, 2, 10]
    s = scores(total)
    assert s["csi"][0, 0] == pytest.approx(3 / 6)
    assert s["pod"][0, 0] == pytest.approx(3 / 4)
    assert s["far"][0, 0] == pytest.approx(2 / 5)
    assert s["bias"][0, 0] == pytest.approx(5 / 4)
    assert np.isnan(s["csi"][1, 0]) and np.isnan(s["bias"][1, 0])

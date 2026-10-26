"""Quantile mapping for P_QM (D-30, TASKS M0-08): per-lead, monotone, fitted on val only.

P_QM on val is in-sample (the map is fitted on the same val cases); the report must say so.
"""

from __future__ import annotations

import numpy as np
import pytest

from nhabe.data.splits import TestSplitError
from nhabe.eval.contingency import contingency, primary_endpoint
from nhabe.eval.protocol import THRESHOLDS
from nhabe.eval.qm import (
    GRID_STEP,
    NBINS,
    PRED,
    apply_quantile_map,
    event_histogram,
    fit_quantile_map,
    mapped_contingency,
    p_qm,
    qm_histograms,
)


def obs_field(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Half dry, the rest log-uniform on the 0.1 mm/h grid up to 60 (2x stays below the 128 mm/h top bin),
    so doubling moves the exceedance frequency at every threshold, 1 mm/h included."""
    wet = np.round(np.exp(rng.uniform(np.log(0.1), np.log(60.0), shape)), 1)
    return np.where(rng.random(shape) < 0.5, 0.0, wet).astype(np.float32)


def freq_bias(pred: np.ndarray, obs: np.ndarray, thr: float) -> float:
    return np.count_nonzero(pred >= thr) / np.count_nonzero(obs >= thr)


def fit_apply(pred: np.ndarray, obs: np.ndarray) -> np.ndarray:
    qmap = fit_quantile_map(qm_histograms(pred, obs, np.ones(pred.shape, bool)), split="val")
    return apply_quantile_map(qmap, pred)


def test_histograms_count_mask_pixels_on_the_grid():
    pred = np.zeros((2, 3, 3), np.float32)
    obs = np.full((2, 3, 3), np.nan, np.float32)
    mask = np.zeros(pred.shape, bool)
    mask[0, 0, :3] = True
    pred[0, 0, :3] = (0.1, 10.0, 500.0)  # 500 mm/h -> last bin
    obs[0, 0, :3] = (10.0, 10.0, 128.0)
    hist = qm_histograms(pred, obs, mask)
    assert hist.dtype == np.int64 and hist.shape == (2, 2, NBINS)
    assert NBINS == round(128 / GRID_STEP) + 1
    assert {i: hist[0, 0, i] for i in np.flatnonzero(hist[0, 0])} == {1: 1, 100: 1, NBINS - 1: 1}
    assert {i: hist[0, 1, i] for i in np.flatnonzero(hist[0, 1])} == {100: 2, NBINS - 1: 1}
    assert (hist[1] == 0).all()  # nothing valid at lead 2, and its NaN truth is never read


def test_histograms_are_summable_over_cases():
    rng = np.random.default_rng(0)
    a = [obs_field(rng, (2, 8, 8)) for _ in range(4)]
    mask = np.ones((2, 8, 8), bool)
    whole = qm_histograms(np.concatenate([a[0], a[1]], 1), np.concatenate([a[2], a[3]], 1),
                          np.ones((2, 16, 8), bool))
    np.testing.assert_array_equal(qm_histograms(a[0], a[2], mask) + qm_histograms(a[1], a[3], mask), whole)


def test_qm_recovers_scaled_forecast():
    """Forecast = 2 x truth: frequency bias well above 1 before QM, ~1 at every threshold after."""
    rng = np.random.default_rng(1)
    obs = obs_field(rng, (2, 128, 128))
    pred = 2 * obs
    mapped = fit_apply(pred, obs)
    assert mapped.dtype == np.float32 and mapped.shape == pred.shape
    for thr in THRESHOLDS:
        assert np.count_nonzero(obs >= thr) > 200
        assert freq_bias(pred, obs, thr) > 1.15
        assert freq_bias(mapped, obs, thr) == pytest.approx(1.0, abs=0.01), thr


def test_qm_per_lead():
    """Lead 1 over-forecasts by 2x, lead 2 is unbiased: one map fitted on both leads pooled would fail both."""
    rng = np.random.default_rng(2)
    obs = obs_field(rng, (2, 128, 128))
    pred = obs.copy()
    pred[0] *= 2
    mapped = fit_apply(pred, obs)
    for lead in range(2):
        for thr in THRESHOLDS:
            assert freq_bias(mapped[lead], obs[lead], thr) == pytest.approx(1.0, abs=0.01), (lead, thr)
    np.testing.assert_array_equal(mapped[1], obs[1])


def test_qm_identity_when_distributions_match():
    rng = np.random.default_rng(3)
    obs = obs_field(rng, (2, 64, 64))
    pred = rng.permuted(obs.reshape(2, -1), axis=1).reshape(obs.shape)  # same values, other places
    np.testing.assert_array_equal(fit_apply(pred, obs), pred)


def test_qm_map_is_monotone():
    rng = np.random.default_rng(4)
    obs = obs_field(rng, (3, 48, 48))
    pred = np.round(rng.gamma(0.3, 20.0, obs.shape), 1).astype(np.float32)  # different shape of distribution
    qmap = fit_quantile_map(qm_histograms(pred, obs, np.ones(obs.shape, bool)), split="val_indep")
    assert qmap.shape == (3, NBINS)
    assert (np.diff(qmap, axis=1) >= 0).all()
    ramp = np.linspace(0, 200, 3 * 1000, dtype=np.float32).reshape(3, 1, 1000)  # off-grid and above 128
    out = apply_quantile_map(qmap, ramp)
    assert (np.diff(out, axis=-1) >= 0).all()


@pytest.mark.parametrize("split", ["test", "test_indep", "test_events", "test_cases"])
def test_qm_fit_refuses_test(split):
    hist = np.ones((2, 2, NBINS), np.int64)
    with pytest.raises(TestSplitError):
        fit_quantile_map(hist, split=split)


def test_qm_fit_empty_lead_raises():
    hist = np.ones((2, 2, NBINS), np.int64)
    hist[1, 0] = 0
    with pytest.raises(ValueError, match="lead"):
        fit_quantile_map(hist, split="val")


def test_apply_lead_mismatch_raises():
    qmap = np.tile(np.arange(NBINS) * GRID_STEP, (2, 1))
    with pytest.raises(ValueError, match="lead"):
        apply_quantile_map(qmap, np.zeros((3, 4, 4), np.float32))


def test_histograms_input_contract():
    pred = np.zeros((2, 4, 4), np.float32)
    with pytest.raises(TypeError, match="bool"):
        qm_histograms(pred, pred, np.ones(pred.shape, np.uint8))
    bad = pred.copy()
    bad[1, 2, 2] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        qm_histograms(bad, pred, np.ones(pred.shape, bool))


# --- P_QM from accumulated histograms (no model re-run): event histogram + mapped contingency ------------------

def random_case(seed: int, shape=(20, 16, 16)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    obs = obs_field(rng, shape)
    pred = (obs_field(rng, shape) * rng.uniform(0.5, 2.0)).astype(np.float32)
    mask = rng.random(shape) < 0.8
    return np.where(mask, pred, np.nan).astype(np.float32), np.where(mask, obs, np.nan).astype(np.float32), mask


def test_event_histogram_bins_the_forecast_where_obs_exceeds():
    pred = np.array([[[0.04, 10.0, 12.34, 3.0]]], np.float32)
    obs = np.array([[[10.0, 9.95, 50.0, np.nan]]], np.float32)
    mask = np.array([[[True, True, True, False]]])
    ev = event_histogram(pred, obs, mask, threshold=10.0)
    assert ev.dtype == np.int64 and ev.shape == (1, NBINS)
    assert ev[0, 0] == 1 and ev[0, 123] == 1 and ev.sum() == 2  # obs 9.95 is not an event; masked pixel ignored


@pytest.mark.parametrize("thr", THRESHOLDS)
def test_mapped_contingency_equals_direct_route(thr):
    fit = [random_case(s) for s in (1, 2)]
    hist_fit = sum(qm_histograms(*c) for c in fit)
    qmap = fit_quantile_map(hist_fit, split="val")
    cases = [random_case(s) for s in (3, 4, 5)]
    hist = sum(qm_histograms(*c) for c in cases)
    events = sum(event_histogram(*c, threshold=thr) for c in cases)
    got = mapped_contingency(qmap, hist[:, PRED], events, threshold=thr)
    want = sum(contingency(apply_quantile_map(qmap, p), o, m, (thr,))[:, 0] for p, o, m in cases)
    np.testing.assert_array_equal(got, want)


def test_p_qm_in_sample_of_perfect_forecast_equals_p():
    cases = [random_case(s) for s in (6, 7)]
    cases = [(o, o, m) for _, o, m in cases]
    hist = sum(qm_histograms(*c) for c in cases)
    events = sum(event_histogram(*c) for c in cases)
    total = sum(contingency(*c) for c in cases)
    assert p_qm(hist, hist, events, fit_split="val") == pytest.approx(primary_endpoint(total))


def test_p_qm_removes_a_pure_overforecast():
    """Doubling every value raises raw CSI(>=10) bias; after QM fitted in sample the score is the perfect one."""
    cases = [random_case(s) for s in (8, 9)]
    doubled = [(2 * o, o, m) for _, o, m in cases]
    hist = sum(qm_histograms(*c) for c in doubled)
    events = sum(event_histogram(*c) for c in doubled)
    assert p_qm(hist, hist, events, fit_split="val") == pytest.approx(1.0)


def test_p_qm_refuses_a_map_fitted_on_test():
    p, o, m = random_case(10)
    with pytest.raises(TestSplitError):
        p_qm(qm_histograms(p, o, m), qm_histograms(p, o, m), event_histogram(p, o, m), fit_split="test")

"""Spatial metrics (TASKS M0-08): pooled CSI, FSS sums, hourly accumulations.

Same input contract as contingency(): bool mask, (leads, H, W), thresholds inclusive (>=), NaN allowed only
outside the mask. pysteps' FSS (which also uses >=) is the referee on an all-True mask, called in float64.
"""

from __future__ import annotations

import warnings

import numpy as np
import pysteps.verification.spatialscores as pysteps_spatial
import pytest

from nhabe.eval.protocol import THRESHOLDS
from nhabe.eval.spatial import (
    FSS_SCALES,
    accumulation_abs_error,
    accumulation_contingency,
    fss_from_sums,
    fss_sums,
    pooled_contingency,
)

H, M, F, R = range(4)
T10 = (10.0,)


def grid_rain(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Rain on the 0.1 mm/h codec grid, about half dry, with every threshold present exactly."""
    v = np.round(rng.gamma(0.4, 14.0, shape) * (rng.random(shape) < 0.5), 1)
    v.reshape(-1)[: len(THRESHOLDS)] = THRESHOLDS
    return v.astype(np.float32)


# ---------------------------------------------------------------- pooled contingency

def test_pooled_hand_computed_stride_k():
    """9x9 -> cropped to 8x8 -> four 4x4 cells: hit (obs exactly 10), miss, false alarm, correct negative."""
    pred = np.zeros((1, 9, 9), np.float32)
    obs = np.zeros((1, 9, 9), np.float32)
    pred[0, 1, 2] = 12.0
    obs[0, 3, 0] = 10.0  # top-left: hit, the threshold is inclusive
    obs[0, 0, 7] = 15.0  # top-right: miss
    pred[0, 5, 1], obs[0, 6, 2] = 11.0, 9.9  # bottom-left: false alarm
    pred[0, 6, 6] = 9.9  # bottom-right: correct negative
    pred[0, 8, 8], obs[0, 8, 0] = 50.0, 50.0  # last row/column is cropped away
    t = pooled_contingency(pred, obs, np.ones(pred.shape, bool), 4, T10)
    assert t.dtype == np.int64 and t.shape == (1, 1, 4)
    assert t[0, 0].tolist() == [1, 1, 1, 1]


@pytest.mark.parametrize(("stride", "expected"), [(None, [1, 0, 0, 3]), (4, [1, 0, 0, 3]), (2, [4, 0, 0, 5]),
                                                  (1, [16, 0, 0, 9])])
def test_pooled_stride_hand_computed(stride, expected):
    """8x8, k=4: one wet pixel at (3, 3) lies in 1 (stride 4), 4 (stride 2) or 16 (stride 1) windows."""
    pred = np.zeros((1, 8, 8), np.float32)
    pred[0, 3, 3] = 12.0
    t = pooled_contingency(pred, pred.copy(), np.ones(pred.shape, bool), 4, T10, stride=stride)
    assert t[0, 0].tolist() == expected


def test_pooled_nan_outside_mask_not_propagated():
    """A NaN outside the mask must not turn its cell into NaN (np.max and torch max_pool2d propagate NaN)."""
    pred = np.zeros((1, 8, 8), np.float32)
    obs = np.zeros((1, 8, 8), np.float32)
    mask = np.ones(pred.shape, bool)
    pred[0, 2, 2] = obs[0, 2, 2] = 12.0  # top-left: a hit next to a NaN outside the mask
    obs[0, 0, 0] = pred[0, 0, 0] = np.nan
    mask[0, 0, 0] = False
    obs[0, :4, 4:] = np.nan  # top-right: no valid pixel at all -> the cell is not counted
    mask[0, :4, 4:] = False
    t = pooled_contingency(pred, obs, mask, 4, T10)
    assert t[0, 0].tolist() == [1, 0, 0, 2]


def test_pooled_masked_forecast_no_false_alarm():
    """Forecast rain outside the mask is zeroed before pooling, so it cannot raise its cell above threshold."""
    pred = np.zeros((1, 8, 8), np.float32)
    obs = np.zeros((1, 8, 8), np.float32)
    mask = np.ones(pred.shape, bool)
    pred[0, 0, 0] = 50.0
    mask[0, 0, 0] = False
    t = pooled_contingency(pred, obs, mask, 4)
    assert (t[0, :, F] == 0).all() and (t[0, :, R] == 4).all()


def test_pooled_counts_only_cells_with_a_valid_pixel():
    rng = np.random.default_rng(3)
    pred, obs = grid_rain(rng, (3, 33, 35)), grid_rain(rng, (3, 33, 35))
    mask = rng.random(pred.shape) > 0.97  # sparse: some 4x4 cells have no valid pixel
    t = pooled_contingency(pred, obs, mask, 4)
    cells = mask[:, :32, :32].reshape(3, 8, 4, 8, 4).any(axis=(2, 4)).sum(axis=(1, 2))
    assert 0 < cells.min() and cells.max() < 64
    np.testing.assert_array_equal(t.sum(axis=2), np.repeat(cells[:, None], len(THRESHOLDS), 1))


@pytest.mark.parametrize(("k", "stride"), [(0, None), (4, 0), (9, None)])
def test_pooled_bad_kernel_raises(k, stride):
    pred = np.zeros((1, 8, 8), np.float32)
    with pytest.raises(ValueError):
        pooled_contingency(pred, pred, np.ones(pred.shape, bool), k, stride=stride)


# ---------------------------------------------------------------- FSS

def pysteps_fss(pred: np.ndarray, obs: np.ndarray, thr: float, scale: int) -> dict:
    """pysteps FSS accumulated over the 2-D fields of (n, H, W) inputs, in float64 (fss_accum edits in place)."""
    table = pysteps_spatial.fss_init(thr, scale)
    for p, o in zip(pred, obs, strict=True):
        pysteps_spatial.fss_accum(table, p.astype(np.float64), o.astype(np.float64))
    return table


def test_fss_matches_pysteps_all_true_mask():
    rng = np.random.default_rng(0)
    obs = grid_rain(rng, (3, 40, 48))
    pred = np.roll(obs, (2, -3), axis=(1, 2)) + np.round(rng.gamma(0.3, 2.0, obs.shape), 1).astype(np.float32)
    sums = fss_sums(pred, obs, np.ones(obs.shape, bool))
    assert sums.dtype == np.float64 and sums.shape == (3, len(THRESHOLDS), len(FSS_SCALES), 3)
    fss = fss_from_sums(sums)
    for lead in range(3):
        for t, thr in enumerate(THRESHOLDS):
            for s, scale in enumerate(FSS_SCALES):
                ref = pysteps_fss(pred[lead:lead + 1], obs[lead:lead + 1], thr, scale)
                a, b, c = sums[lead, t, s]
                np.testing.assert_allclose([b, c], [ref["sum_fct_sq"], ref["sum_obs_sq"]], rtol=1e-12)
                np.testing.assert_allclose(a, ref["sum_fct_sq"] - 2 * ref["sum_fct_obs"] + ref["sum_obs_sq"],
                                           rtol=1e-9, atol=1e-9)
                np.testing.assert_allclose(fss[lead, t, s], pysteps_spatial.fss_compute(ref), rtol=1e-9)


def test_fss_matches_pysteps_local_rain_near_edge():
    """Rain in a corner (windows clipped by the grid edge); lead 2 dry in both (NaN); lead 3 forecast only (0)."""
    obs = np.zeros((3, 40, 48), np.float32)
    obs[0, 1:7, 38:46] = grid_rain(np.random.default_rng(1), (6, 8)) + 1.0
    pred = np.roll(obs, (3, -5), axis=(1, 2))
    pred[2] = pred[0]
    fss = fss_from_sums(fss_sums(pred, obs, np.ones(obs.shape, bool)))
    for lead in range(3):
        for t, thr in enumerate(THRESHOLDS):
            for s, scale in enumerate(FSS_SCALES):
                ref = pysteps_fss(pred[lead:lead + 1], obs[lead:lead + 1], thr, scale)
                with np.errstate(invalid="ignore"):  # the referee itself divides 0/0 on the dry lead
                    expected = pysteps_spatial.fss_compute(ref)
                np.testing.assert_allclose(fss[lead, t, s], expected, rtol=1e-9)
    assert np.isnan(fss[1]).all() and (fss[2] == 0).all() and np.isfinite(fss[0, 0]).all()


def test_fss_pooled_two_fields():
    """FSS over cases = 1 - sum(a) / (sum(b) + sum(c)), as pysteps accumulating both cases; not the mean FSS."""
    obs1 = np.zeros((1, 32, 32), np.float32)
    obs1[0, 10:13, 10:13] = 5.0
    pred1 = obs1.copy()  # small, perfect: FSS 1
    obs2 = np.zeros((1, 32, 32), np.float32)
    obs2[0, 2:14, 2:14] = 5.0
    pred2 = np.roll(obs2, 15, axis=2)  # large, displaced: FSS near 0
    mask = np.ones(obs1.shape, bool)
    s1 = fss_sums(pred1, obs1, mask, (1.0,), (5,))
    s2 = fss_sums(pred2, obs2, mask, (1.0,), (5,))
    pooled = fss_from_sums(s1 + s2)[0, 0, 0]
    ref = pysteps_fss(np.concatenate([pred1, pred2]), np.concatenate([obs1, obs2]), 1.0, 5)
    np.testing.assert_allclose(pooled, pysteps_spatial.fss_compute(ref), rtol=1e-12)
    mean_of_cases = (fss_from_sums(s1)[0, 0, 0] + fss_from_sums(s2)[0, 0, 0]) / 2
    assert abs(pooled - mean_of_cases) > 0.1


def test_fss_all_dry_nan():
    pred = np.zeros((2, 16, 16), np.float32)
    mask = np.ones(pred.shape, bool)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # pysteps silences RuntimeWarning process-wide; 0/0 must not warn here
        sums = fss_sums(pred, pred.copy(), mask)
        fss = fss_from_sums(sums)
    assert (sums == 0).all() and np.isnan(fss).all()
    wet_outside = np.full(pred.shape, 40.0, np.float32)  # rain only where the mask is False
    mask[:, :, 8:] = False
    wet_outside[:, :, :8] = 0.0
    assert np.isnan(fss_from_sums(fss_sums(wet_outside, wet_outside.copy(), mask))).all()


def test_fss_sums_only_over_mask_pixels():
    """One obs event at the centre of 5x5, window 3: the smoothed 1/9 spills on 9 pixels, 3 of them masked."""
    obs = np.zeros((1, 5, 5), np.float32)
    obs[0, 2, 2] = 7.0
    mask = np.ones(obs.shape, bool)
    mask[0, :, 3] = False
    sums = fss_sums(np.zeros_like(obs), obs, mask, (1.0,), (3,))
    np.testing.assert_allclose(sums[0, 0, 0], [6 / 81, 0.0, 6 / 81], rtol=1e-12)


def test_fss_ignores_forecast_outside_mask():
    rng = np.random.default_rng(5)
    pred, obs = grid_rain(rng, (2, 24, 24)), grid_rain(rng, (2, 24, 24))
    mask = rng.random(pred.shape) > 0.2
    noisy = pred.copy()
    noisy[~mask] = 99.0
    obs_nan = obs.copy()
    obs_nan[~mask] = np.nan
    np.testing.assert_array_equal(fss_sums(noisy, obs_nan, mask), fss_sums(pred, obs, mask))


def test_fss_even_scale_rejected():
    """An even window is off-centre in scipy's uniform_filter (api-verification §2)."""
    pred = np.zeros((1, 8, 8), np.float32)
    with pytest.raises(ValueError, match="odd"):
        fss_sums(pred, pred, np.ones(pred.shape, bool), scales=(4,))


# ---------------------------------------------------------------- hourly accumulation

def test_accum_uses_intersection_mask():
    """A pixel masked at any of the 6 leads of an hour is dropped for that hour (and its NaN never read)."""
    pred = np.full((18, 4, 4), 12.0, np.float32)
    obs = pred.copy()
    mask = np.ones(pred.shape, bool)
    obs[3, 0, 0], mask[3, 0, 0] = np.nan, False  # lead 4 -> hour 1 only
    pred[15, 1, 1], mask[15, 1, 1] = 1000.0, False  # lead 16 -> hour 3 only; would push the total over 20 mm
    t = accumulation_contingency(pred, obs, mask)
    assert t.dtype == np.int64 and t.shape == (3, 2, 4)
    assert t[:, 0, H].tolist() == [15, 16, 15]  # >= 10 mm
    assert t[:, 1].sum(axis=1).tolist() == [15, 16, 15] and (t[:, 1, R] == t[:, 1].sum(axis=1)).all()  # < 20 mm
    err = accumulation_abs_error(pred, obs, mask)
    assert err.dtype == np.float64 and err.shape == (3, 2)
    assert err[:, 1].tolist() == [15, 16, 15] and (err[:, 0] == 0).all()


def test_accum_total_is_mean_rate_of_the_hour():
    """Two 10-min steps at 30 mm/h in hour 1 = 10 mm (event at >= 10, not at >= 20); hours 2-3 are dry."""
    pred = np.zeros((20, 2, 2), np.float32)
    pred[:2] = 30.0
    obs = np.zeros_like(pred)
    obs[6:12] = 25.0  # hour 2: 25 mm, a miss at both thresholds
    t = accumulation_contingency(pred, obs, np.ones(pred.shape, bool))
    assert t[0, :, F].tolist() == [4, 0] and t[1, :, M].tolist() == [4, 4] and t[2, :, R].tolist() == [4, 4]
    err = accumulation_abs_error(pred, obs, np.ones(pred.shape, bool))
    np.testing.assert_allclose(err, [[40.0, 4], [100.0, 4], [0.0, 4]])


@pytest.mark.parametrize(("rates", "k"), [((11.9, 8.9, 6.4, 12.2, 10.3, 10.3), 0),
                                           ((23.3, 19.3, 14.8, 17.4, 26.1, 19.1), 1)])
def test_accum_exact_threshold_total_is_event(rates, k):
    """These rates add up to exactly 10 (20) mm, but a float32 or float64 sum lands just below the threshold."""
    pred = np.zeros((18, 1, 1), np.float32)
    pred[:6, 0, 0] = rates
    t = accumulation_contingency(pred, pred.copy(), np.ones(pred.shape, bool))
    assert t[0, k, H] == 1


def test_accum_needs_18_leads():
    pred = np.zeros((12, 2, 2), np.float32)
    with pytest.raises(ValueError, match="18"):
        accumulation_contingency(pred, pred, np.ones(pred.shape, bool))


# ---------------------------------------------------------------- shared input contract

FIELD_FNS = [lambda p, o, m: pooled_contingency(p, o, m, 4), lambda p, o, m: fss_sums(p, o, m, (1.0,), (1,)),
             accumulation_contingency, accumulation_abs_error]


@pytest.mark.parametrize("fn", FIELD_FNS)
def test_uint8_mask_rejected(fn):
    pred = np.zeros((18, 8, 8), np.float32)
    with pytest.raises(TypeError, match="bool"):
        fn(pred, pred, np.ones(pred.shape, np.uint8))


@pytest.mark.parametrize("fn", FIELD_FNS)
@pytest.mark.parametrize("which", ["pred", "obs"])
def test_nan_inside_mask_raises(fn, which):
    pred = np.zeros((18, 8, 8), np.float32)
    obs = pred.copy()
    (pred if which == "pred" else obs)[2, 3, 3] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        fn(pred, obs, np.ones(pred.shape, bool))


@pytest.mark.parametrize("fn", FIELD_FNS)
def test_shape_mismatch_raises(fn):
    pred = np.zeros((18, 8, 8), np.float32)
    with pytest.raises(ValueError, match="shape"):
        fn(pred[None], pred, np.ones(pred.shape, bool))

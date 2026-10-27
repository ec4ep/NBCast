"""Paired circular block bootstrap over calendar days (D-29, D-40, TASKS M0-10). Tests use 500 replicates."""

from __future__ import annotations

import numpy as np
import pytest

from nhabe.eval.bootstrap import (
    block_indices,
    block_weights,
    bootstrap_ci,
    lag1_autocorrelation,
    paired_bootstrap,
    resample_totals,
    top_k_share,
)
from nhabe.eval.contingency import scores
from nhabe.eval.provenance import PAIR_KEYS, ProvenanceError

REPS = 500
META = {"split_manifest": "a" * 64, "clutter": "b" * 64, "eval_config": "c" * 64, "cases": "d" * 64}


def csi(total: np.ndarray) -> np.ndarray:
    return scores(total)["csi"]


def daily_counts(seed: int, n_days: int = 40, shape: tuple[int, ...] = ()) -> np.ndarray:
    """int64 H/M/F/R per day; every day has events so no replicate is undefined."""
    rng = np.random.default_rng(seed)
    return rng.integers(1, 50, (n_days, *shape, 4)).astype(np.int64)


def test_indices_are_circular_runs_of_block():
    """D-40: circular block bootstrap, a block may wrap from the last day to the first."""
    n_days, block = 23, 5
    idx = block_indices(n_days, block, REPS, np.random.default_rng(0))
    assert idx.shape == (REPS, n_days) and idx.min() >= 0 and idx.max() <= n_days - 1
    starts = idx[:, ::block]
    assert len(np.unique(starts)) == n_days  # every day can start a block
    for j in range(0, n_days, block):
        run = idx[:, j: j + block]
        np.testing.assert_array_equal(run, (run[:, :1] + np.arange(run.shape[1])) % n_days)


def test_every_day_has_the_same_expected_weight():
    """The moving-block bootstrap draws the first and last days of the calendar less often (day 1 of 91 with
    blocks of 5: 0.22 against 1.05 mid-calendar); the circular one gives every day weight 1 on average."""
    w = block_weights(91, 5, 20_000, np.random.default_rng(0)).mean(axis=0)
    np.testing.assert_allclose(w, 1.0, atol=0.05)


def test_weights_count_block_indices():
    n_days, block = 23, 5
    idx = block_indices(n_days, block, REPS, np.random.default_rng(7))
    w = block_weights(n_days, block, REPS, np.random.default_rng(7))
    assert w.shape == (REPS, n_days) and np.issubdtype(w.dtype, np.integer)
    np.testing.assert_array_equal(w, [np.bincount(row, minlength=n_days) for row in idx])
    assert (w.sum(axis=1) == n_days).all()


def test_block_equal_to_days_keeps_every_day_once():
    assert (block_weights(9, 9, 20, np.random.default_rng(0)) == 1).all()


def test_fewer_days_than_block_raises():
    with pytest.raises(ValueError, match="block"):
        block_weights(4, 5, REPS, np.random.default_rng(0))
    with pytest.raises(ValueError, match="block"):
        bootstrap_ci(csi, daily_counts(0, n_days=4), reps=REPS)


def test_resample_totals_matches_gather():
    daily = daily_counts(1, n_days=12, shape=(3, 2))
    idx = block_indices(12, 5, REPS, np.random.default_rng(3))
    w = block_weights(12, 5, REPS, np.random.default_rng(3))
    totals = resample_totals(daily, w)
    assert totals.shape == (REPS, 3, 2, 4) and totals.dtype == np.int64
    np.testing.assert_array_equal(totals, daily[idx].sum(axis=1))


def test_point_estimate_is_ratio_of_sums():
    """Day CSIs 1 and 0.1: the pooled CSI is 2/11, not their mean 0.55."""
    daily = np.zeros((10, 4), np.int64)
    daily[0] = (1, 0, 0, 5)
    daily[3] = (1, 9, 0, 5)
    out = bootstrap_ci(csi, daily, block=5, reps=REPS)
    assert out["estimate"] == pytest.approx(2 / 11, rel=1e-12)


def test_bootstrap_reproducible_with_seed():
    daily = daily_counts(2)
    assert bootstrap_ci(csi, daily, reps=REPS, seed=3) == bootstrap_ci(csi, daily, reps=REPS, seed=3)


def test_seed_changes_draws():
    daily = daily_counts(2)
    w0 = block_weights(40, 5, REPS, np.random.default_rng(0))
    w1 = block_weights(40, 5, REPS, np.random.default_rng(1))
    assert not np.array_equal(w0, w1)
    a, b = bootstrap_ci(csi, daily, reps=REPS, seed=0), bootstrap_ci(csi, daily, reps=REPS, seed=1)
    assert a["estimate"] == b["estimate"] and (a["low"], a["high"]) != (b["low"], b["high"])


def test_global_np_seed_no_effect():
    """STEPS calls np.random.seed; the bootstrap must neither depend on nor consume the global RNG."""
    daily = daily_counts(4)
    np.random.seed(1)
    _, keys, pos, *_ = np.random.get_state()
    r1 = bootstrap_ci(csi, daily, reps=REPS)
    _, keys_after, pos_after, *_ = np.random.get_state()
    assert pos_after == pos  # a few draws move only the position, not the key array
    np.testing.assert_array_equal(keys_after, keys)
    np.random.seed(2)
    r2 = bootstrap_ci(csi, daily, reps=REPS)
    assert r1 == r2


def test_nan_resamples_reported():
    """Only day 7 has events: replicates that skip it have CSI 0/0. They are counted, and not dropped
    (a percentile over the defined replicates only would be a CI conditional on drawing day 7)."""
    daily = np.zeros((20, 4), np.int64)
    daily[:, 3] = 100
    daily[7] = (3, 1, 2, 100)
    out = bootstrap_ci(csi, daily, block=5, reps=REPS, seed=0)
    skipped = int((block_weights(20, 5, REPS, np.random.default_rng(0))[:, 7] == 0).sum())
    assert 0 < skipped < REPS
    assert out["n_nan"] == skipped
    assert np.isnan(out["low"]) and np.isnan(out["high"])
    assert out["estimate"] == pytest.approx(0.5)


def test_ci_brackets_estimate():
    out = bootstrap_ci(csi, daily_counts(5), reps=REPS)
    assert out["low"] < out["estimate"] < out["high"] and out["n_nan"] == 0


def test_paired_ci_collapses_when_identical():
    daily = daily_counts(6)
    out = bootstrap_ci(csi, daily, daily.copy(), reps=REPS)
    assert out == {"estimate": 0.0, "low": 0.0, "high": 0.0, "n_nan": 0}


def test_paired_uses_same_days_for_both_runs():
    """b = a with 1 extra hit on every day: the paired difference is tight; unpaired draws would spread it."""
    a = daily_counts(7)
    b = a.copy()
    b[:, 0] += 1
    out = bootstrap_ci(csi, b, a, reps=REPS)
    single = bootstrap_ci(csi, a, reps=REPS)
    assert out["estimate"] == pytest.approx(float(csi(b.sum(0)) - csi(a.sum(0))))
    assert 0 < out["low"] < out["high"] and out["high"] - out["low"] < (single["high"] - single["low"]) / 5


def test_array_statistic():
    daily = daily_counts(8, shape=(3, 2))
    out = bootstrap_ci(csi, daily, reps=REPS)
    assert out["estimate"].shape == out["low"].shape == out["high"].shape == out["n_nan"].shape == (3, 2)
    assert (out["low"] <= out["estimate"]).all() and (out["estimate"] <= out["high"]).all()


def test_paired_shape_mismatch_raises():
    with pytest.raises(ValueError, match="shape"):
        bootstrap_ci(csi, daily_counts(0), daily_counts(0, n_days=41), reps=REPS)


@pytest.mark.parametrize("key", PAIR_KEYS)
def test_refuses_mismatched_provenance(key):
    a = daily_counts(9)
    with pytest.raises(ProvenanceError, match=key):
        paired_bootstrap(META, META | {key: "e" * 64}, csi, a, a.copy(), reps=REPS)


def test_paired_bootstrap_matches_bootstrap_ci():
    a, b = daily_counts(10), daily_counts(11)
    assert paired_bootstrap(META, dict(META), csi, a, b, reps=REPS) == bootstrap_ci(csi, a, b, reps=REPS)


def test_lag1_autocorrelation():
    rng = np.random.default_rng(0)
    x = np.zeros(4000)
    for t in range(1, len(x)):
        x[t] = 0.7 * x[t - 1] + rng.normal()
    assert lag1_autocorrelation(x) == pytest.approx(0.7, abs=0.05)
    assert lag1_autocorrelation(rng.normal(size=4000)) == pytest.approx(0.0, abs=0.05)
    assert lag1_autocorrelation(np.tile([1.0, -1.0], 500)) < -0.99
    gappy = x.copy()
    gappy[::10] = np.nan  # dry days: undefined daily score, skipped pairwise
    assert lag1_autocorrelation(gappy) == pytest.approx(0.7, abs=0.05)
    assert np.isnan(lag1_autocorrelation(np.ones(10)))


def test_top_k_share():
    """Share of H+M+F in the k largest days; correct negatives do not count."""
    daily = np.zeros((7, 2, 4), np.int64)
    daily[:, 0, 0] = (10, 0, 0, 30, 5, 5, 50)
    daily[:, :, 3] = 10_000
    daily[6, 0, 3] = 0
    assert top_k_share(daily, k=5) == pytest.approx(1.0)
    assert top_k_share(daily, k=2) == pytest.approx(0.8)
    daily[:, 1, 1] = 1  # one miss every day, the other slice
    assert top_k_share(daily, k=1) == pytest.approx(51 / 107)
    assert np.isnan(top_k_share(np.zeros((7, 4), np.int64)))


def test_lag1_pairs_only_consecutive_calendar_days():
    """On the val calendar (days 1-3 of each month) the 3rd and the next 1st are 28+ days apart: not a lag-1 pair."""
    import datetime as dt

    days = [dt.date(2021, m, d) for m in (1, 2, 3, 4) for d in (1, 2, 3)]
    x = np.array([1.0, 2.0, 3.0] * 4)  # rises within each month, drops across the gap
    assert lag1_autocorrelation(x, days) == pytest.approx(1.0)
    assert lag1_autocorrelation(x) < 0.5  # every neighbour paired: the drops pull it down

"""Ensemble metrics (TASKS M0-09, D-32): PMM, CRPS, rank histogram, spread/skill, Brier/reliability."""

from __future__ import annotations

import numpy as np
import pytest

from nhabe.eval.ensemble import (
    brier_sums,
    crps_sums,
    exceedance_probability,
    pmm,
    rankhist_counts,
    reliability_counts,
    spread_skill_ratio,
    spread_skill_sums,
)


def crps_by_integration(x: np.ndarray, y: float) -> float:
    """Standard CRPS of the empirical CDF of members x: ∫ (F(t) - 1{t >= y})² dt, on a fine grid."""
    t = np.linspace(min(x.min(), y) - 1, max(x.max(), y) + 1, 400_001)
    f = (x[:, None] <= t[None]).mean(0)
    h = (t >= y).astype(float)
    return float(np.trapezoid((f - h) ** 2, t))


def one_pixel(values, obs):
    members = np.asarray(values, np.float32).reshape(-1, 1, 1, 1)
    return members, np.full((1, 1, 1), obs, np.float32), np.ones((1, 1, 1), bool)


def test_crps_standard_equals_integral():
    members, obs, mask = one_pixel([0, 0, 2, 2, 4], 0.0)
    s = crps_sums(members, obs, mask, fair=False)
    assert s[0, 0] / s[0, 1] == pytest.approx(crps_by_integration(members[:, 0, 0, 0], 0.0), abs=1e-4)


def test_crps_fair_hand_value():
    members, obs, mask = one_pixel([0, 0, 2, 2, 4], 0.0)
    assert crps_sums(members, obs, mask, fair=False)[0, 0] == pytest.approx(0.8)
    assert crps_sums(members, obs, mask, fair=True)[0, 0] == pytest.approx(0.6)


@pytest.mark.parametrize("fair", [True, False])
def test_crps_m1_equals_mae(fair):
    members, obs, mask = one_pixel([3.0], 1.0)
    s = crps_sums(members, obs, mask, fair=fair)
    assert s[0, 0] == pytest.approx(2.0) and s[0, 1] == 1


def test_pmm_m1_identity():
    rng = np.random.default_rng(0)
    y = rng.gamma(0.5, 5, (1, 3, 6, 6)).astype(np.float32)
    mask = np.ones((3, 6, 6), bool)
    np.testing.assert_array_equal(pmm(y, mask), y[0])


def test_pmm_ranks_follow_ensemble_mean():
    rng = np.random.default_rng(1)
    y = rng.gamma(0.5, 5, (8, 2, 10, 10)).astype(np.float32)
    mask = np.ones((2, 10, 10), bool)
    out = pmm(y, mask)
    mean = y.mean(0)
    for lead in range(2):
        order = np.argsort(-mean[lead].ravel(), kind="stable")
        assert np.all(np.diff(out[lead].ravel()[order]) <= 0)  # PMM decreases where the mean decreases
        pooled = np.sort(y[:, lead].ravel())[::-1]
        np.testing.assert_allclose(np.sort(out[lead].ravel())[::-1], pooled[4::8])  # every M-th pooled value


def test_pmm_ignores_outside_mask():
    rng = np.random.default_rng(2)
    y = rng.gamma(0.5, 5, (4, 1, 8, 8)).astype(np.float32)
    mask = np.zeros((1, 8, 8), bool)
    mask[0, 2:6, 2:6] = True
    a = pmm(y, mask)
    y2 = y.copy()
    y2[:, 0, 0, 0] = 999.0  # outside the mask
    b = pmm(y2, mask)
    np.testing.assert_array_equal(a[mask], b[mask])


def test_rankhist_all_ties_uniform():
    from scipy.stats import chisquare

    members = np.zeros((4, 1, 100, 100), np.float32)
    obs = np.zeros((1, 100, 100), np.float32)
    counts = rankhist_counts(members, obs, np.ones((1, 100, 100), bool), np.random.default_rng(0))
    assert counts.sum() == 10_000
    assert chisquare(counts[0]).pvalue > 0.01


def test_rankhist_case_order_invariant():
    rng = np.random.default_rng(3)
    cases = [(rng.integers(0, 3, (3, 1, 20, 20)).astype(np.float32), rng.integers(0, 3, (1, 20, 20)).astype(np.float32))
             for _ in range(3)]
    mask = np.ones((1, 20, 20), bool)

    def total(order):
        return sum(rankhist_counts(m, o, mask, np.random.default_rng(seed)) for seed, (m, o) in order)

    forward = total(list(enumerate(cases)))
    backward = total(list(enumerate(cases))[::-1])
    np.testing.assert_array_equal(forward, backward)


def test_spread_skill_calibrated_is_one():
    rng = np.random.default_rng(4)
    centre = rng.normal(0, 3, (1, 200, 200))
    obs = (centre + rng.normal(0, 1, centre.shape)).astype(np.float32)
    members = (centre[None] + rng.normal(0, 1, (5, *centre.shape))).astype(np.float32)
    ratio = spread_skill_ratio(spread_skill_sums(members, obs, np.ones(obs.shape, bool)), n_members=5)
    assert ratio[0] == pytest.approx(1.0, abs=0.03)


def test_brier_perfect_zero():
    obs = np.array([[[0.0, 6.0]]], np.float32)
    prob = exceedance_probability(np.stack([obs, obs]), thresholds=(5.0,))
    s = brier_sums(prob, obs, np.ones(obs.shape, bool), thresholds=(5.0,))
    assert s[0, 0, 0] == 0.0 and s[0, 0, 1] == 2


def test_reliability_bins_sum():
    rng = np.random.default_rng(5)
    members = rng.gamma(0.5, 8, (8, 2, 16, 16)).astype(np.float32)
    obs = rng.gamma(0.5, 8, (2, 16, 16)).astype(np.float32)
    mask = rng.random((2, 16, 16)) > 0.2
    prob = exceedance_probability(members, thresholds=(5.0, 10.0))
    r = reliability_counts(prob, obs, mask, thresholds=(5.0, 10.0), n_bins=10)
    np.testing.assert_array_equal(r[..., 0].sum(-1), np.repeat(mask.sum((1, 2))[:, None], 2, 1))


def test_reliability_bins_exact_member_fractions():
    """7 of 10 members = 0.7 must land in the 0.7-0.8 bin; float32(0.7) * 10 = 6.9999999 would put it in 0.6-0.7."""
    prob = np.full((1, 1, 2, 2), 0.7, np.float32)
    obs = np.zeros((1, 2, 2), np.float32)
    counts = reliability_counts(prob, obs, np.ones((1, 2, 2), bool), (1.0,))
    assert counts[0, 0, 7, 0] == 4 and counts[0, 0, 6, 0] == 0

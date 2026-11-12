"""P_opt (D-64): per-lead CSI-optimal thresholds from the QM histograms, out of fold on val, from val on test."""

from __future__ import annotations

import numpy as np

from nhabe.eval.contingency import CORRECT_NEGATIVES, FALSE_ALARMS, HITS, MISSES
from nhabe.eval.popt import best_thresholds, counts_at, frequency_bias, opt_counts
from nhabe.eval.qm import BINS_PER_MM, NBINS, _bins, event_histogram, qm_histograms


def fields(seed=0, days=6, leads=3, shape=(40, 100)):
    """Random forecasts and truths per day: the truth is an event (>= 10 mm/h) more often where the forecast is high."""
    rng = np.random.default_rng(seed)
    pred = rng.gamma(1.0, 3.0, (days, leads, *shape)).astype(np.float32)
    obs = np.where(rng.random(pred.shape) < np.clip(pred / 40, 0, 1), 15.0, 1.0).astype(np.float32)
    return pred, obs


def hists(pred, obs):
    mask = np.ones(pred.shape[1:], bool)
    ph = np.stack([qm_histograms(p, o, mask)[:, 0] for p, o in zip(pred, obs, strict=True)])
    ev = np.stack([event_histogram(p, o, mask) for p, o in zip(pred, obs, strict=True)])
    return ph, ev


def direct_counts(pred, obs, tau_mm):
    """H, M, F, R straight from the fields with the same 0.1 mm/h binning as the histograms."""
    yes = _bins(pred) >= np.rint(np.asarray(tau_mm) * BINS_PER_MM)[None, :, None, None]
    ev = obs >= 10.0
    out = np.zeros((*pred.shape[:2], 4), np.int64)
    out[..., HITS] = (yes & ev).sum((-2, -1))
    out[..., MISSES] = (~yes & ev).sum((-2, -1))
    out[..., FALSE_ALARMS] = (yes & ~ev).sum((-2, -1))
    out[..., CORRECT_NEGATIVES] = (~yes & ~ev).sum((-2, -1))
    return out


def test_counts_at_a_threshold_match_the_fields():
    pred, obs = fields()
    ph, ev = hists(pred, obs)
    tau = np.array([50, 100, 25])
    np.testing.assert_array_equal(counts_at(ph, ev, tau), direct_counts(pred, obs, tau / BINS_PER_MM))


def test_best_threshold_maximises_csi_over_every_bin():
    pred, obs = fields(seed=1)
    ph, ev = hists(pred, obs)
    tau = best_thresholds(ph.sum(0), ev.sum(0))
    for lead in range(ph.shape[1]):
        csi = []
        for t in range(NBINS):
            tot = counts_at(ph, ev, np.full(ph.shape[1], t)).sum(0)[lead]
            csi.append(tot[HITS] / max(1, tot[HITS] + tot[MISSES] + tot[FALSE_ALARMS]))
        assert csi[tau[lead]] == max(csi)


def test_out_of_fold_scores_each_block_with_the_thresholds_of_the_others():
    pred, obs = fields(seed=2, days=4)
    ph, ev = hists(pred, obs)
    counts, taus = opt_counts(ph, ev, k=2)
    assert taus.shape == (2, 3)
    for held, rest in (([0, 1], [2, 3]), ([2, 3], [0, 1])):
        tau = best_thresholds(ph[rest].sum(0), ev[rest].sum(0))
        np.testing.assert_array_equal(counts[held], counts_at(ph[held], ev[held], tau))


def test_test_split_uses_the_thresholds_fitted_on_val():
    pred, obs = fields(seed=3)
    vp, vo = fields(seed=4)
    ph, ev = hists(pred, obs)
    vph, vev = hists(vp, vo)
    counts, taus = opt_counts(ph, ev, fit=(vph.sum(0), vev.sum(0)))
    tau = best_thresholds(vph.sum(0), vev.sum(0))
    np.testing.assert_array_equal(counts, counts_at(ph, ev, tau))
    np.testing.assert_allclose(taus[0], tau / BINS_PER_MM)


def test_an_underforecasting_model_gains_from_its_own_threshold_and_the_bias_rises():
    pred, obs = fields(seed=5)
    ph, ev = hists(0.3 * pred, obs)  # the same ranking, intensities faded
    raw = counts_at(ph, ev, np.full(3, 100)).sum(0)
    counts, _ = opt_counts(ph, ev)
    best = counts.sum(0)

    def csi(t):
        return t[:, HITS] / (t[:, HITS] + t[:, MISSES] + t[:, FALSE_ALARMS])

    assert np.all(csi(best) > csi(raw))
    assert np.all(frequency_bias(best) > frequency_bias(raw))

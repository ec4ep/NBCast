"""P_opt (D-64): CSI at the primary threshold when every lead uses the model's own CSI-optimal decision threshold.

At CSI ~0.05 the threat score peaks at a frequency bias near 3 for every model (Mason 1989; Baldwin & Kain 2006), so
raw CSI mostly ranks the bias. P_opt gives each model its best monotone decision rule, lead by lead ("forecast an
event where the forecast >= tau_lead"), from the histograms P_QM already uses (nhabe.eval.qm): `qm_hist[:, :, PRED]`
counts forecast values on the 0.1 mm/h grid, `qm_events` the forecast values where the truth reaches the primary
threshold. For a threshold bin t: hits = events at bins >= t, false alarms = forecasts at bins >= t minus hits,
misses = events below t. On val tau is chosen out of fold (contiguous blocks of days, each block scored with the
thresholds fitted on the others); on test it is the threshold fitted on the model's whole val run. The counts are
linear in the days, so the bootstrap resamples them like any contingency table; the thresholds stay fixed.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .contingency import CORRECT_NEGATIVES, FALSE_ALARMS, HITS, MISSES
from .protocol import PRIMARY_THRESHOLD
from .qm import BINS_PER_MM

K_FOLDS = 5


def _at_or_above(x: np.ndarray) -> np.ndarray:
    """Counts at bins >= t for every t (cumulative sum from the top, along the last axis)."""
    return np.flip(np.cumsum(np.flip(x, -1), -1), -1)


def best_thresholds(pred_hist: np.ndarray, events: np.ndarray,
                    nominal: int = round(PRIMARY_THRESHOLD * BINS_PER_MM)) -> np.ndarray:
    """int (leads,): the bin of the CSI-optimal threshold per lead, from (leads, NBINS) histograms summed over days.
    Ties (a plateau over bins that hold no forecast) go to the bin closest to the nominal threshold, so a perfect
    forecast keeps 10 mm/h instead of the bottom of the gap below it; a lead without events gets the nominal bin."""
    above, hits = _at_or_above(pred_hist.astype(np.int64)), _at_or_above(events.astype(np.int64))
    n_events = events.sum(-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        csi = np.nan_to_num(hits / (above + n_events - hits), nan=-1.0)
    best = csi >= csi.max(axis=-1, keepdims=True)
    dist = np.where(best, np.abs(np.arange(csi.shape[-1]) - nominal), np.iinfo(np.int64).max)
    return np.argmin(dist, axis=-1)


def counts_at(pred_hist: np.ndarray, events: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """int64 (days, leads, 4): H, M, F, R per day when lead l forecasts an event at bins >= tau[l]."""
    above, hits = _at_or_above(pred_hist.astype(np.int64)), _at_or_above(events.astype(np.int64))
    lead = np.arange(pred_hist.shape[1])
    h = hits[:, lead, tau]
    f = above[:, lead, tau] - h
    m = events.sum(-1) - h
    out = np.zeros((*pred_hist.shape[:2], 4), np.int64)
    out[..., HITS], out[..., MISSES], out[..., FALSE_ALARMS] = h, m, f
    out[..., CORRECT_NEGATIVES] = pred_hist.sum(-1) - h - m - f
    return out


def day_blocks(order: Sequence[int], k: int = K_FOLDS) -> list[np.ndarray]:
    """k contiguous blocks of day indices, in the given (calendar) order."""
    return [np.asarray(b, dtype=np.int64) for b in np.array_split(np.asarray(order), k)]


def opt_counts(pred_hist: np.ndarray, events: np.ndarray, *, fit: tuple[np.ndarray, np.ndarray] | None = None,
               order: Sequence[int] | None = None, k: int = K_FOLDS) -> tuple[np.ndarray, np.ndarray]:
    """Counts (days, leads, 4) under the CSI-optimal per-lead thresholds and the thresholds used (rows, leads) in
    mm/h. pred_hist / events: (days, leads, NBINS) of the scored run. fit = (pred_hist, events) summed over the days of
    another run (the model's val run, for test): its thresholds apply to every day. Without `fit`, out of fold over k
    contiguous blocks of days (`order` = day indices in calendar order, default as given)."""
    if fit is not None:
        tau = best_thresholds(*fit)
        return counts_at(pred_hist, events, tau), tau[None] / BINS_PER_MM
    days = np.arange(pred_hist.shape[0]) if order is None else np.asarray(order)
    out = np.zeros((*pred_hist.shape[:2], 4), np.int64)
    taus = []
    for held in day_blocks(days, k):
        rest = np.setdiff1d(days, held)
        tau = best_thresholds(pred_hist[rest].sum(0), events[rest].sum(0))
        out[held] = counts_at(pred_hist[held], events[held], tau)
        taus.append(tau)
    return out, np.array(taus) / BINS_PER_MM


def frequency_bias(total: np.ndarray) -> np.ndarray:
    """(leads,) (H + F) / (H + M) from (leads, 4) counts."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return (total[:, HITS] + total[:, FALSE_ALARMS]) / (total[:, HITS] + total[:, MISSES])

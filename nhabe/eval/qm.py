"""Quantile mapping per model and lead for P_QM (D-30, SPEC §5.1).

An over-forecasting model gains CSI at long leads just by painting more rain (Baldwin & Kain 2006). P_QM scores
each model after mapping its forecast values onto the observed distribution, lead by lead, so a "win" must also
hold once frequency bias is removed. The map is fitted on val only; on val itself P_QM is in-sample.

Histograms on the 0.1 mm/h codec grid are the accumulator: plain counts, summable over cases like contingency.
P_QM needs no second pass over the model: besides the forecast histogram, the harness stores the histogram of
forecast bins at pixels where the truth reaches the primary threshold (event_histogram). A map sends whole bins
to one value, so after any map the hits, misses and false alarms follow from these two (mapped_contingency),
for any day subset the bootstrap draws.
"""

from __future__ import annotations

import numpy as np

from nhabe.data.splits import TestSplitError

from .contingency import CORRECT_NEGATIVES, FALSE_ALARMS, HITS, MISSES, scores
from .protocol import PRIMARY_LEADS, PRIMARY_THRESHOLD
from .spatial import check_fields

BINS_PER_MM = 10  # the PNG and forecast codecs store round(R * 10)
GRID_STEP = 1 / BINS_PER_MM
QM_MAX = 128.0  # mm/h; anything above shares the last bin
NBINS = round(QM_MAX * BINS_PER_MM) + 1  # grid values 0.0, 0.1, ..., 128.0
GRID = np.arange(NBINS) / BINS_PER_MM  # exact decimals (x / 10, not x * 0.1)
PRED, OBS = 0, 1


def _bins(x: np.ndarray) -> np.ndarray:
    """Nearest grid index; values above QM_MAX go to the last bin, NaN to bin 0 (callers mask it)."""
    return np.clip(np.rint(np.nan_to_num(x.astype(np.float64)) * BINS_PER_MM), 0, NBINS - 1).astype(np.intp)


def qm_histograms(pred: np.ndarray, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """int64 (leads, 2, NBINS): counts of forecast [:, 0] and observed [:, 1] values on mask pixels."""
    check_fields(pred, obs, mask)
    hist = np.zeros((pred.shape[0], 2, NBINS), np.int64)
    for lead in range(pred.shape[0]):
        for j, field in ((PRED, pred), (OBS, obs)):
            hist[lead, j] = np.bincount(_bins(field[lead][mask[lead]]), minlength=NBINS)
    return hist


def fit_quantile_map(hist: np.ndarray, split: str) -> np.ndarray:
    """float64 (leads, NBINS): observed value with the same CDF as each forecast grid value, per lead.

    A forecast bin sits at the middle of its CDF jump, (C[i-1] + C[i]) / 2, and maps to the first observed value
    whose CDF reaches that level. A pure rescaling is undone exactly (2y -> y), equal distributions give the
    identity on their support, and the map is non-decreasing. Each CDF level is one correctly rounded division
    of integers, so levels that are equal as fractions (common: both CDFs step on the same grid) stay equal.
    """
    if split.startswith("test"):
        raise TestSplitError(f"quantile maps are fitted on val only (D-30), not on {split!r}")
    hist = np.asarray(hist)
    if hist.ndim != 3 or hist.shape[1:] != (2, NBINS):
        raise ValueError(f"expected histograms (leads, 2, {NBINS}), got {hist.shape}")
    qmap = np.empty((hist.shape[0], NBINS))
    for lead, (f, o) in enumerate(hist.astype(np.int64)):
        nf, no = f.sum(), o.sum()
        if nf == 0 or no == 0:
            raise ValueError(f"lead index {lead}: empty histogram, nothing to fit")
        mid_cdf = (np.cumsum(f) - f / 2) / nf
        qmap[lead] = GRID[np.searchsorted(np.cumsum(o) / no, mid_cdf, side="left")]
    return qmap


def apply_quantile_map(qmap: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Forecast (leads, ...) -> mapped forecast, float32; values are binned exactly as in qm_histograms."""
    if qmap.ndim != 2 or qmap.shape[1] != NBINS or qmap.shape[0] != pred.shape[0]:
        raise ValueError(f"quantile map {qmap.shape} does not fit a forecast with {pred.shape[0]} leads")
    lead = np.arange(pred.shape[0]).reshape(-1, *[1] * (pred.ndim - 1))
    return np.where(np.isnan(pred), np.nan, qmap[lead, _bins(pred)]).astype(np.float32)


def event_histogram(pred: np.ndarray, obs: np.ndarray, mask: np.ndarray,
                    threshold: float = PRIMARY_THRESHOLD) -> np.ndarray:
    """int64 (leads, NBINS): forecast grid bins at mask pixels where obs >= threshold (summable over cases)."""
    check_fields(pred, obs, mask)
    hist = np.zeros((pred.shape[0], NBINS), np.int64)
    for lead in range(pred.shape[0]):
        events = mask[lead] & (obs[lead] >= threshold)
        hist[lead] = np.bincount(_bins(pred[lead][events]), minlength=NBINS)
    return hist


def mapped_contingency(qmap: np.ndarray, pred_hist: np.ndarray, event_hist: np.ndarray,
                       threshold: float = PRIMARY_THRESHOLD) -> np.ndarray:
    """int64 (leads, 4) H, M, F, R at `threshold` after the map, from forecast and event histograms.

    Same answer as contingency(apply_quantile_map(qmap, pred), obs, mask, (threshold,)): a bin is "yes" when
    its mapped value (as float32, like apply_quantile_map) reaches the threshold.
    """
    if not (qmap.shape == pred_hist.shape == event_hist.shape) or qmap.shape[-1] != NBINS:
        raise ValueError(f"shape mismatch: qmap {qmap.shape}, forecast {pred_hist.shape}, events {event_hist.shape}")
    yes = qmap.astype(np.float32) >= threshold
    out = np.zeros((qmap.shape[0], 4), np.int64)
    out[:, HITS] = (event_hist * yes).sum(axis=1)
    out[:, MISSES] = event_hist.sum(axis=1) - out[:, HITS]
    out[:, FALSE_ALARMS] = (pred_hist * yes).sum(axis=1) - out[:, HITS]
    out[:, CORRECT_NEGATIVES] = pred_hist.sum(axis=1) - out[:, HITS] - out[:, MISSES] - out[:, FALSE_ALARMS]
    return out


def p_qm(fit_hist: np.ndarray, hist: np.ndarray, event_hist: np.ndarray, *, fit_split: str) -> float:
    """P after quantile mapping (D-30): map fitted on `fit_hist` (val), applied to the scored split's histograms.
    With fit_hist = hist on val the number is in-sample and must be reported as such."""
    qmap = fit_quantile_map(fit_hist, fit_split)
    counts = mapped_contingency(qmap, hist[:, PRED], event_hist)
    csi = scores(counts[:, None])["csi"][:, 0]
    return float(np.mean([csi[lead - 1] for lead in PRIMARY_LEADS]))

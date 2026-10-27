"""Neighbourhood and accumulation metrics: pooled CSI, FSS sums, hourly totals (SPEC §5.2).

Every function returns per-case sums or counts, never ratios, so cases and days can be added up and resampled
by the bootstrap before any score is computed. Input contract as contingency(): (leads, H, W) fields in mm/h,
bool mask, thresholds inclusive (>=), NaN allowed only outside the mask. Outside the mask both fields are set
to 0 first: max-pooling and box filters would otherwise spread NaN (or rain we cannot verify) into valid cells.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .contingency import contingency
from .protocol import THRESHOLDS

FSS_SCALES = (1, 5, 9, 17)  # px = km; odd so the window is centred on its pixel
POOL_KERNELS = (4, 16)
ACCUM_THRESHOLDS_MM = (10.0, 20.0)
ACCUM_STEPS = 6  # 10-min leads per hour: hours = leads 1-6, 7-12, 13-18
ACCUM_HOURS = 3


def check_fields(pred: np.ndarray, obs: np.ndarray, mask: np.ndarray) -> None:
    """Same checks as contingency(): bool mask, equal (leads, H, W) shapes, no NaN inside the mask."""
    if mask.dtype != bool:
        raise TypeError(f"mask must be bool, got {mask.dtype} (uint8 would index, not mask)")
    if not (pred.shape == obs.shape == mask.shape) or pred.ndim != 3:
        raise ValueError(f"shape mismatch: pred {pred.shape}, obs {obs.shape}, mask {mask.shape}")
    for name, field in (("pred", pred), ("obs", obs)):
        if np.isnan(field[mask]).any():
            raise ValueError(f"NaN inside the evaluation mask in {name}")


def _max_pool(x: np.ndarray, k: int, stride: int) -> np.ndarray:
    """k x k max every `stride` px on the last two axes, no padding (torch max_pool2d, ceil_mode=False):
    a remainder narrower than k is dropped, so with stride = k the grid is cropped to a multiple of k."""
    windows = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(-2, -1))
    return windows[..., ::stride, ::stride, :, :].max(axis=(-2, -1))


def pooled_contingency(pred: np.ndarray, obs: np.ndarray, mask: np.ndarray, k: int,
                       thresholds: Sequence[float] = THRESHOLDS, stride: int | None = None) -> np.ndarray:
    """H, M, F, R of k x k max-pooled fields -> int64 (leads, thresholds, 4).

    stride defaults to k (CasCast/DiffCast/PreDiff convention); k // 4 is the STLDM/DGMR appendix variant.
    A pooled cell counts when at least one of its pixels is in the mask.
    """
    check_fields(pred, obs, mask)
    stride = k if stride is None else stride
    if k < 1 or stride < 1 or k > min(pred.shape[1:]):
        raise ValueError(f"need 1 <= k <= {min(pred.shape[1:])} and stride >= 1, got k={k}, stride={stride}")
    pooled = [_max_pool(np.where(mask, f, 0), k, stride) for f in (pred, obs)]
    return contingency(*pooled, _max_pool(mask, k, stride), thresholds)


def _box_counts(binary: np.ndarray, scales: Sequence[int]) -> list[np.ndarray]:
    """int32 number of events in the s x s window centred on each pixel, zero outside the grid, per odd s:
    uniform_filter(mode="constant") times s^2, but exact, from one integral image for all scales."""
    r = max(scales) // 2
    n, h, w = binary.shape
    ii = np.zeros((n, h + 2 * r + 1, w + 2 * r + 1), np.int32)
    ii[:, r + 1: r + 1 + h, r + 1: r + 1 + w] = binary
    ii = ii.cumsum(axis=1, out=ii).cumsum(axis=2, out=ii)
    counts = []
    for s in scales:
        lo, hi = r - s // 2, r + s // 2 + 1
        counts.append(ii[:, hi:hi + h, hi:hi + w] - ii[:, lo:lo + h, hi:hi + w]
                      - ii[:, hi:hi + h, lo:lo + w] + ii[:, lo:lo + h, lo:lo + w])
    return counts


def fss_sums(pred: np.ndarray, obs: np.ndarray, mask: np.ndarray, thresholds: Sequence[float] = THRESHOLDS,
             scales: Sequence[int] = FSS_SCALES) -> np.ndarray:
    """float64 (leads, thresholds, scales, 3) = [sum (Sf - So)^2, sum Sf^2, sum So^2] over mask pixels.

    S = s x s moving average of the binary field (x >= thr, 0 outside the mask) with zero padding, i.e. pysteps
    fss_accum's uniform_filter; pysteps sums over the whole grid, the same when the mask is all True. Box counts
    are integers, so the sums are exact (s^4 * S^2 is an integer) and only cover the events' bounding box plus
    the window radius, where S can be non-zero. On a 20 x 512 x 512 case: 1.5 s with rain everywhere, 0.2 s for
    one storm, against 4.5 s for uniform_filter over the full grid.
    """
    check_fields(pred, obs, mask)
    if not scales or any(s < 1 or s % 2 == 0 for s in scales):
        raise ValueError(f"FSS scales must be odd and >= 1 (an even window is off-centre), got {tuple(scales)}")
    r = max(scales) // 2
    out = np.zeros((pred.shape[0], len(thresholds), len(scales), 3))
    for t, thr in enumerate(thresholds):
        bf, bo = (pred >= thr) & mask, (obs >= thr) & mask
        wet = bf | bo
        leads = np.flatnonzero(wet.any(axis=(1, 2)))
        if leads.size == 0:
            continue  # no event in either field: all sums 0, FSS undefined
        rows = np.flatnonzero(wet[leads].any(axis=(0, 2)))
        cols = np.flatnonzero(wet[leads].any(axis=(0, 1)))
        box = (leads, slice(max(rows[0] - r, 0), rows[-1] + r + 1), slice(max(cols[0] - r, 0), cols[-1] + r + 1))
        m, f, o = mask[box].astype(np.int32), bf[box], bo[box]
        n = leads.size
        wide = [s for s in scales if s > 1]
        big = iter(_box_counts(np.concatenate((f, o)), wide) if wide else [])  # one integral image for both
        for s, size in enumerate(scales):
            if size == 1:  # the window is the pixel: S is the masked event field itself
                out[leads, t, s] = np.stack([(f ^ o).sum(axis=(1, 2)), f.sum(axis=(1, 2)), o.sum(axis=(1, 2))], -1)
                continue
            c = next(big)
            cf, co = c[:n] * m, c[n:] * m
            d = cf - co
            out[leads, t, s] = np.stack([np.einsum("lij,lij->l", x, x, dtype=np.int64) for x in (d, cf, co)],
                                        -1) / size ** 4
    return out


def fss_from_sums(sums: np.ndarray) -> np.ndarray:
    """FSS = 1 - a / (b + c) from (summed) fss_sums; NaN where neither field has an event (b + c = 0)."""
    a, b, c = sums[..., 0], sums[..., 1], sums[..., 2]
    ref = b + c
    return np.where(ref > 0, 1 - a / np.where(ref > 0, ref, 1.0), np.nan)


def _hourly_totals(pred: np.ndarray, obs: np.ndarray,
                   mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(3, H, W) totals in mm for leads 1-6, 7-12, 13-18 and the mask valid at all 6 leads of each hour.

    The sum of the 6 rates is rounded to 1e-3 before dividing by 6: rates on the 0.1 mm/h grid that add up to
    exactly 60 (= 10 mm) otherwise land a few ulp below in float32 and float64, and >= would miss them.
    """
    check_fields(pred, obs, mask)
    if pred.shape[0] < ACCUM_HOURS * ACCUM_STEPS:
        raise ValueError(f"hourly totals need {ACCUM_HOURS * ACCUM_STEPS} leads, got {pred.shape[0]}")
    hours = [slice(h * ACCUM_STEPS, (h + 1) * ACCUM_STEPS) for h in range(ACCUM_HOURS)]
    both = np.stack([mask[h].all(axis=0) for h in hours])

    def total(field: np.ndarray) -> np.ndarray:
        rate_sum = np.stack([np.where(m, field[h], 0).sum(axis=0, dtype=np.float64)
                             for h, m in zip(hours, both, strict=True)])
        return np.round(rate_sum, 3) / ACCUM_STEPS

    return total(pred), total(obs), both


def accumulation_contingency(pred: np.ndarray, obs: np.ndarray, mask: np.ndarray,
                             thresholds_mm: Sequence[float] = ACCUM_THRESHOLDS_MM) -> np.ndarray:
    """H, M, F, R of 1-hour totals (mm, >=) on the intersection of the 6 masks -> int64 (3, thresholds, 4)."""
    return contingency(*_hourly_totals(pred, obs, mask), thresholds_mm)


def accumulation_abs_error(pred: np.ndarray, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """float64 (3, 2) = [sum |total error| in mm, n pixels] per hour, for an MAE pooled over cases."""
    tp, to, both = _hourly_totals(pred, obs, mask)
    return np.stack([np.where(both, np.abs(tp - to), 0.0).sum(axis=(1, 2)), both.sum(axis=(1, 2))], axis=-1)

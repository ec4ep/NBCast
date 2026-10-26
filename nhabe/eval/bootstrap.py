"""Paired circular block bootstrap over calendar days (D-29, D-40, SPEC §5.3).

Days inside one rain spell are correlated, so runs of `block` consecutive days are resampled instead of single
days. Inputs are daily accumulators (days, ...) on the full calendar of a split, dry days as zero rows: counts or
sums, never ratios, so a replicate is a weighted sum of days and every statistic is a ratio of sums. Two runs are
paired by using the same day weights for both. Draws come from a private np.random.default_rng(seed): STEPS
reseeds the global NumPy RNG, which must neither change nor be consumed by the bootstrap.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Mapping, Sequence

import numpy as np

from .protocol import BOOTSTRAP_BLOCK_DAYS, BOOTSTRAP_REPS, BOOTSTRAP_SEED
from .provenance import assert_pairable

CI_PERCENTILES = (2.5, 97.5)
TOP_K_DAYS = 5
_CHUNK = 1000  # replicates resampled at once, to bound memory for large accumulators

Stat = Callable[[np.ndarray], np.ndarray | float]


def block_indices(n_days: int, block: int, reps: int, rng: np.random.Generator) -> np.ndarray:
    """int (reps, n_days) day indices: runs of `block` days from random starts in [0, n_days), wrapping from the
    last day to the first (circular block bootstrap, Politis & Romano 1992; D-40), concatenated and truncated to
    n_days. Without the wrap the first and last days of the calendar are drawn less often than the others."""
    if block < 1 or reps < 1:
        raise ValueError(f"need block >= 1 and reps >= 1, got block={block}, reps={reps}")
    if n_days < block:
        raise ValueError(f"{n_days} days is fewer than one block of {block}")
    n_blocks = -(-n_days // block)
    starts = rng.integers(0, n_days, size=(reps, n_blocks))
    return ((starts[:, :, None] + np.arange(block)) % n_days).reshape(reps, -1)[:, :n_days]


def block_weights(n_days: int, block: int, reps: int, rng: np.random.Generator) -> np.ndarray:
    """int64 (reps, n_days): how many times each day is drawn in each replicate (rows sum to n_days)."""
    idx = block_indices(n_days, block, reps, rng)
    flat = (idx + n_days * np.arange(reps)[:, None]).ravel()
    return np.bincount(flat, minlength=reps * n_days).reshape(reps, n_days)


def resample_totals(daily: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """(reps, ...) totals = weights @ daily, without materialising the resampled days (~3.8 GB as a gather).

    Done as a float64 matmul (BLAS): exact for integer counts below 2**53, and returned as int64 for them.
    """
    if weights.ndim != 2 or weights.shape[1] != daily.shape[0]:
        raise ValueError(f"weights {weights.shape} do not match {daily.shape[0]} days")
    flat = weights.astype(np.float64) @ daily.reshape(daily.shape[0], -1).astype(np.float64)
    totals = flat.reshape(weights.shape[0], *daily.shape[1:])
    return np.rint(totals).astype(np.int64) if np.issubdtype(daily.dtype, np.integer) else totals


def _plain(x: np.ndarray) -> np.ndarray | float | int:
    """0-d results as Python numbers (JSON, ==); arrays unchanged."""
    return x.item() if x.ndim == 0 else x


def bootstrap_ci(stat_fn: Stat, daily_a: np.ndarray, daily_b: np.ndarray | None = None,
                 block: int = BOOTSTRAP_BLOCK_DAYS, reps: int = BOOTSTRAP_REPS,
                 seed: int = BOOTSTRAP_SEED) -> dict[str, np.ndarray | float | int]:
    """Percentile 95% CI of stat_fn(totals), or of stat_fn(a) - stat_fn(b) when daily_b is given (paired).

    estimate is the statistic on the full-calendar totals (a ratio of sums, not a mean of daily ratios).
    A replicate whose statistic is NaN (e.g. CSI 0/0 when no drawn day has an event) is counted in n_nan and
    kept: the CI is then NaN, because a percentile over the defined replicates only would describe resamples
    conditioned on containing events, and look narrower than it is.
    """
    if daily_b is not None and daily_b.shape != daily_a.shape:
        raise ValueError(f"paired runs need the same daily shape: {daily_a.shape} vs {daily_b.shape}")

    def stat(total_a: np.ndarray, total_b: np.ndarray | None) -> np.ndarray:
        value = np.asarray(stat_fn(total_a), np.float64)
        return value if total_b is None else value - np.asarray(stat_fn(total_b), np.float64)

    weights = block_weights(daily_a.shape[0], block, reps, np.random.default_rng(seed))
    estimate = stat(daily_a.sum(axis=0), None if daily_b is None else daily_b.sum(axis=0))
    replicates = np.empty((reps, *estimate.shape))
    for lo in range(0, reps, _CHUNK):
        w = weights[lo: lo + _CHUNK]
        tot_a = resample_totals(daily_a, w)
        tot_b = [None] * len(w) if daily_b is None else resample_totals(daily_b, w)
        for i in range(len(w)):
            replicates[lo + i] = stat(tot_a[i], tot_b[i])
    low, high = np.percentile(replicates, CI_PERCENTILES, axis=0)  # NaN wherever any replicate is NaN
    return {"estimate": _plain(estimate), "low": _plain(low), "high": _plain(high),
            "n_nan": _plain(np.isnan(replicates).sum(axis=0))}


def paired_bootstrap(meta_a: Mapping[str, object], meta_b: Mapping[str, object], stat_fn: Stat,
                     daily_a: np.ndarray, daily_b: np.ndarray, block: int = BOOTSTRAP_BLOCK_DAYS,
                     reps: int = BOOTSTRAP_REPS, seed: int = BOOTSTRAP_SEED) -> dict[str, np.ndarray | float | int]:
    """bootstrap_ci of run a - run b, refused (ProvenanceError) unless both scored the same cases, masks and
    rules (CONSTRAINTS C13); meta_* are the provenance hashes of each run's meta.json."""
    assert_pairable(meta_a, meta_b)
    return bootstrap_ci(stat_fn, daily_a, daily_b, block=block, reps=reps, seed=seed)


def lag1_autocorrelation(daily_values: np.ndarray, days: Sequence[dt.date] | None = None) -> float:
    """Pearson correlation of consecutive days (t, t+1), over pairs where both are defined (a dry day has no
    CSI); NaN when fewer than 3 pairs or no variance. Reported to show why days are resampled in blocks.
    With `days`, only pairs exactly one calendar day apart count (the val calendar jumps from the 3rd of a month
    to the 1st of the next)."""
    x = np.asarray(daily_values, np.float64)
    if x.ndim != 1:
        raise ValueError(f"expected one value per day, got shape {x.shape}")
    a, b = x[:-1], x[1:]
    ok = np.isfinite(a) & np.isfinite(b)
    if days is not None:
        if len(days) != x.size:
            raise ValueError(f"{len(days)} days for {x.size} values")
        ok &= np.array([(d2 - d1).days == 1 for d1, d2 in zip(days[:-1], days[1:], strict=True)], bool)
    if ok.sum() < 3:
        return float("nan")
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def top_k_share(daily_counts: np.ndarray, k: int = TOP_K_DAYS) -> float:
    """Share of all H+M+F that falls on the k days with the most H+M+F (summed over the other axes).

    daily_counts is (days, ..., 4) = H, M, F, R; correct negatives are left out because they measure dry area,
    not how much the score depends on a few storms.
    """
    counts = np.asarray(daily_counts)
    if counts.shape[-1] != 4:
        raise ValueError(f"last axis must be H, M, F, R, got shape {counts.shape}")
    per_day = counts[..., :3].reshape(counts.shape[0], -1).sum(axis=1)
    total = per_day.sum()
    return float(np.sort(per_day)[::-1][:k].sum() / total) if total > 0 else float("nan")

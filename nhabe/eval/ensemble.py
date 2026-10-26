"""Ensemble metrics (D-32). Every function returns sums over mask pixels so cases and days can be added.

- PMM: the field scored by categorical metrics for an ensemble (ranks of the ensemble mean, values from the
  pooled members), computed inside the evaluation mask only.
- CRPS: closed form on sorted members. pysteps' CRPS undercounts ties (obs equal to a member, common with
  zero rain), so it is not used. "fair" divides the spread term by m(m-1) so ensembles of different sizes
  compare; with one member both forms are the absolute error.
- Rank histogram ties are broken at random with a per-case RNG, so the result does not depend on case order.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _check(members: np.ndarray, obs: np.ndarray, mask: np.ndarray) -> None:
    if mask.dtype != bool:
        raise TypeError(f"mask must be bool, got {mask.dtype}")
    if members.ndim != 4 or members.shape[1:] != obs.shape or obs.shape != mask.shape:
        raise ValueError(f"shape mismatch: members {members.shape}, obs {obs.shape}, mask {mask.shape}")


def pmm(members: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(M, L, H, W) -> (L, H, W): inside the mask, PMM; outside, the ensemble mean (never scored)."""
    m = members.shape[0]
    out = members.mean(axis=0)
    if m == 1:
        return members[0].copy()
    for lead in range(members.shape[1]):
        inside = mask[lead]
        n = int(inside.sum())
        if n == 0:
            continue
        pooled = np.sort(members[:, lead][:, inside].ravel())[::-1]
        values = pooled[m // 2:: m][:n]
        order = np.argsort(-out[lead][inside], kind="stable")
        field = np.empty(n, members.dtype)
        field[order] = values
        out[lead][inside] = field
    return out.astype(members.dtype)


def crps_sums(members: np.ndarray, obs: np.ndarray, mask: np.ndarray, *, fair: bool = True) -> np.ndarray:
    """float64 (L, 2) = [sum of CRPS over mask pixels, number of pixels]."""
    _check(members, obs, mask)
    m = members.shape[0]
    out = np.zeros((members.shape[1], 2))
    weights = 2 * np.arange(1, m + 1) - m - 1  # Σ_i (2i - m - 1) x_(i) = ½ Σ_ij |x_i - x_j|
    for lead in range(members.shape[1]):
        x = np.sort(members[:, lead][:, mask[lead]].astype(np.float64), axis=0)
        y = obs[lead][mask[lead]].astype(np.float64)
        abs_err = np.abs(x - y).mean(axis=0)
        spread = 0.0 if m == 1 else (weights @ x) / (m * (m - 1) if fair else m * m)
        out[lead] = (np.sum(abs_err - spread), y.size)
    return out


def rankhist_counts(members: np.ndarray, obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """int64 (L, M+1); the rank of a tied observation is drawn uniformly among the tied positions."""
    _check(members, obs, mask)
    m = members.shape[0]
    out = np.zeros((members.shape[1], m + 1), np.int64)
    for lead in range(members.shape[1]):
        x = members[:, lead][:, mask[lead]]
        y = obs[lead][mask[lead]]
        below = (x < y).sum(axis=0)
        ties = (x == y).sum(axis=0)
        rank = below + np.floor(rng.random(y.size) * (ties + 1)).astype(np.int64)
        out[lead] = np.bincount(rank, minlength=m + 1)
    return out


def spread_skill_sums(members: np.ndarray, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """float64 (L, 3) = [sum of ensemble variance (ddof=1), sum of squared error of the mean, pixels]."""
    _check(members, obs, mask)
    out = np.zeros((members.shape[1], 3))
    for lead in range(members.shape[1]):
        x = members[:, lead][:, mask[lead]].astype(np.float64)
        y = obs[lead][mask[lead]].astype(np.float64)
        out[lead] = (x.var(axis=0, ddof=1).sum(), ((x.mean(axis=0) - y) ** 2).sum(), y.size)
    return out


def spread_skill_ratio(sums: np.ndarray, n_members: int) -> np.ndarray:
    """sqrt((M+1)/M · mean variance) / RMSE of the ensemble mean; 1 for a calibrated ensemble."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sqrt((n_members + 1) / n_members * sums[:, 0] / sums[:, 2]) / np.sqrt(sums[:, 1] / sums[:, 2])


def exceedance_probability(members: np.ndarray, thresholds: Sequence[float]) -> np.ndarray:
    """(M, L, H, W) -> (L, K, H, W): fraction of members >= each threshold."""
    return np.stack([(members >= t).mean(axis=0) for t in thresholds], axis=1).astype(np.float32)


def brier_sums(prob: np.ndarray, obs: np.ndarray, mask: np.ndarray, thresholds: Sequence[float]) -> np.ndarray:
    """float64 (L, K, 2) = [sum of (p - o)², pixels]."""
    out = np.zeros((prob.shape[0], len(thresholds), 2))
    for lead in range(prob.shape[0]):
        y = obs[lead][mask[lead]]
        for k, t in enumerate(thresholds):
            p = prob[lead, k][mask[lead]].astype(np.float64)
            out[lead, k] = (np.sum((p - (y >= t)) ** 2), y.size)
    return out


def reliability_counts(prob: np.ndarray, obs: np.ndarray, mask: np.ndarray, thresholds: Sequence[float],
                       n_bins: int = 10) -> np.ndarray:
    """float64 (L, K, bins, 3) = [pixels, sum of forecast probability, observed events] per probability bin."""
    out = np.zeros((prob.shape[0], len(thresholds), n_bins, 3))
    for lead in range(prob.shape[0]):
        y = obs[lead][mask[lead]]
        for k, t in enumerate(thresholds):
            p = prob[lead, k][mask[lead]].astype(np.float64)
            # + 1e-6: member fractions such as 7/10 are a hair below k/10 in float32 and would drop a bin
            b = np.minimum(np.floor(p * n_bins + 1e-6).astype(np.int64), n_bins - 1)
            out[lead, k, :, 0] = np.bincount(b, minlength=n_bins)
            out[lead, k, :, 1] = np.bincount(b, weights=p, minlength=n_bins)
            out[lead, k, :, 2] = np.bincount(b, weights=(y >= t).astype(np.float64), minlength=n_bins)
    return out

"""Contingency counts (H, M, F, R) per calendar day, lead and threshold (SPEC §5.1–5.3).

Thresholds are inclusive (>=): truth values sit on the 0.1 mm/h grid of the PNG codec, so a value equal
to a threshold is common. Only pixels inside the evaluation mask count; a NaN inside the mask is a bug
upstream and raises instead of being counted as "no rain" (what pysteps would do).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from nhabe.data.catalog import EventWindow
from nhabe.data.splits import day_sets

from .protocol import N_LEADS, PRIMARY_LEADS, PRIMARY_THRESHOLD, THRESHOLDS

HITS, MISSES, FALSE_ALARMS, CORRECT_NEGATIVES = range(4)


def contingency(pred: np.ndarray, obs: np.ndarray, mask: np.ndarray,
                thresholds: Sequence[float] = THRESHOLDS) -> np.ndarray:
    """(leads, H, W) forecast, truth and bool mask -> int64 (leads, thresholds, 4) = H, M, F, R."""
    if mask.dtype != bool:
        raise TypeError(f"mask must be bool, got {mask.dtype} (uint8 would index, not mask)")
    if not (pred.shape == obs.shape == mask.shape) or pred.ndim != 3:
        raise ValueError(f"shape mismatch: pred {pred.shape}, obs {obs.shape}, mask {mask.shape}")
    table = np.zeros((pred.shape[0], len(thresholds), 4), np.int64)
    for lead in range(pred.shape[0]):
        p, o = pred[lead][mask[lead]], obs[lead][mask[lead]]
        if np.isnan(p).any() or np.isnan(o).any():
            raise ValueError(f"NaN inside the evaluation mask at lead index {lead}")
        for k, thr in enumerate(thresholds):
            pe, oe = p >= thr, o >= thr
            table[lead, k] = (np.count_nonzero(pe & oe), np.count_nonzero(~pe & oe),
                              np.count_nonzero(pe & ~oe), np.count_nonzero(~pe & ~oe))
    return table


def calendar_days(split: str) -> list[dt.date]:
    """Every day of a split's calendar (dry days included), the axis of the daily counts and the bootstrap."""
    base = split.removesuffix("_indep").removesuffix("_events")
    val, _, test = day_sets()
    days = {"val": val, "test": test}.get(base)
    if days is None:
        raise ValueError(f"no scoring calendar for split {split!r}")
    return sorted(days)


class DailyCounts:
    """int64 counts [day, lead, threshold, H/M/F/R]; a case counts on the UTC day of its issue time t0."""

    def __init__(self, days: Sequence[dt.date], n_leads: int = N_LEADS, n_thresholds: int = len(THRESHOLDS)):
        self.days = list(days)
        self._row = {d: i for i, d in enumerate(self.days)}
        self.counts = np.zeros((len(self.days), n_leads, n_thresholds, 4), np.int64)

    def add_case(self, event_id: str, table: np.ndarray) -> None:
        day = EventWindow.from_id(event_id).day
        if day not in self._row:
            raise KeyError(f"case {event_id}: day {day} is not on this calendar")
        self.counts[self._row[day]] += table

    def total(self) -> np.ndarray:
        return self.counts.sum(axis=0)

    def save(self, path: Path) -> None:
        np.savez_compressed(path, days=np.array([d.isoformat() for d in self.days]), counts=self.counts)

    @classmethod
    def load(cls, path: Path) -> DailyCounts:
        z = np.load(path)
        out = cls([dt.date.fromisoformat(d) for d in z["days"]], *z["counts"].shape[1:3])
        out.counts = z["counts"].astype(np.int64)
        return out


class DailySums:
    """Named per-day accumulators (CRPS sums, rank counts, …) on the same calendar as DailyCounts."""

    def __init__(self, days: Sequence[dt.date]):
        self.days = list(days)
        self._row = {d: i for i, d in enumerate(self.days)}
        self.arrays: dict[str, np.ndarray] = {}

    def add_case(self, event_id: str, name: str, value: np.ndarray) -> None:
        day = EventWindow.from_id(event_id).day
        if day not in self._row:
            raise KeyError(f"case {event_id}: day {day} is not on this calendar")
        if name not in self.arrays:
            self.arrays[name] = np.zeros((len(self.days), *value.shape), value.dtype)
        self.arrays[name][self._row[day]] += value

    def total(self, name: str) -> np.ndarray:
        return self.arrays[name].sum(axis=0)

    def save(self, path: Path) -> None:
        np.savez_compressed(path, days=np.array([d.isoformat() for d in self.days]), **self.arrays)


def scores(total: np.ndarray) -> dict[str, np.ndarray]:
    """CSI, POD, FAR, frequency bias from summed counts (leads, thresholds, 4); NaN where undefined."""
    h, m, f = (total[..., i].astype(np.float64) for i in (HITS, MISSES, FALSE_ALARMS))
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"csi": h / (h + m + f), "pod": h / (h + m), "far": f / (h + f), "bias": (h + f) / (h + m)}


def primary_endpoint(total: np.ndarray) -> float:
    """P (D-15): mean over leads +70..+180 min of the CSI(>=10 mm/h) pooled over all cases."""
    csi = scores(total)["csi"][:, THRESHOLDS.index(PRIMARY_THRESHOLD)]
    return float(np.mean([csi[lead - 1] for lead in PRIMARY_LEADS]))

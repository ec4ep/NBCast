"""pysteps references as Forecasters: Lucas–Kanade extrapolation, S-PROG and STEPS (SPEC §7.1, D-31, M0-11).

Common steps, following the pysteps 1.18 examples and tools/ablation_preproc.py:
- the last three input frames go to dB with `dB_transform(threshold=0.1, zerovalue=-15)`;
- motion: `dense_lucaskanade` on a masked array (no data masked) with `fd_kwargs={"buffer_mask": b}`, then
  forced finite;
- S-PROG / STEPS take the dB fields with no data set to the zero value, `precip_thr=-10`, and their output is
  transformed back with `dB_transform(threshold=-10, inverse=True)`.
pysteps returns NaN where rain advects in from outside the domain or from no-data areas. Those pixels become
0 after the call (no information there, as for every other model); the fraction is logged per adapter.
`dB_transform` edits its argument in place, so every call gets a copy.
"""

from __future__ import annotations

import contextlib
import io
import logging
from dataclasses import dataclass, field

import numpy as np

from nhabe.data.catalog import N_OUT

log = logging.getLogger(__name__)

DB_THRESHOLD, DB_ZERO, DB_PRECIP_THR = 0.1, -15.0, -10.0
N_MOTION_FRAMES = 3


def to_db(rain: np.ndarray) -> np.ndarray:
    from pysteps.utils.transformation import dB_transform

    return dB_transform(rain.astype(np.float64, copy=True), threshold=DB_THRESHOLD, zerovalue=DB_ZERO)[0]


def from_db(db: np.ndarray) -> np.ndarray:
    from pysteps.utils.transformation import dB_transform

    return dB_transform(db.astype(np.float64, copy=True), threshold=DB_PRECIP_THR, inverse=True)[0]


def motion(x: np.ndarray, buffer_mask: int) -> np.ndarray:
    """(2, H, W) pixels per step from the last three input frames; no data is masked, not read as dry."""
    from pysteps.motion.lucaskanade import dense_lucaskanade

    db = to_db(x[-N_MOTION_FRAMES:])
    v = dense_lucaskanade(np.ma.masked_invalid(db), fd_kwargs={"buffer_mask": buffer_mask})
    return np.nan_to_num(v)


@dataclass
class NanStats:
    """Running share of output pixels pysteps left NaN (advected in from outside or from no data)."""

    cases: int = 0
    total: float = 0.0
    worst: float = 0.0
    every: int = 200
    name: str = ""
    history: list[float] = field(default_factory=list, repr=False)

    def add(self, y: np.ndarray, event_id: str) -> None:
        frac = float(np.isnan(y).mean())
        self.cases += 1
        self.total += frac
        self.worst = max(self.worst, frac)
        if self.cases % self.every == 0:
            log.info("%s: %d cases, NaN share mean %.4f, max %.4f (last %s)", self.name, self.cases, self.mean,
                     self.worst, event_id)

    @property
    def mean(self) -> float:
        return self.total / max(self.cases, 1)


def _clean(y: np.ndarray, stats: NanStats, event_id: str) -> np.ndarray:
    stats.add(y, event_id)
    return np.maximum(np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0), 0).astype(np.float32)


class _Pysteps:
    n_members = 1

    def __init__(self, *, buffer_mask: int = 10, timesteps: int = N_OUT, threads: int = 1):
        import cv2

        cv2.setNumThreads(threads)  # one process per core when the grid runs in parallel
        self.buffer_mask, self.timesteps = buffer_mask, timesteps
        self.nan_stats = NanStats(name=self.name)


class PystepsLK(_Pysteps):
    """Semi-Lagrangian extrapolation of the last frame (no data -> 0) along the Lucas–Kanade motion."""

    def __init__(self, *, buffer_mask: int = 10, timesteps: int = N_OUT, threads: int = 1):
        self.name = f"lk_b{buffer_mask}"
        super().__init__(buffer_mask=buffer_mask, timesteps=timesteps, threads=threads)

    def predict(self, x: np.ndarray, *, event_id: str, seed: int) -> np.ndarray:
        from pysteps.extrapolation.semilagrangian import extrapolate

        y = extrapolate(np.nan_to_num(x[-1]).astype(np.float64), motion(x, self.buffer_mask), self.timesteps)
        return _clean(np.asarray(y)[None], self.nan_stats, event_id)


class PystepsSPROG(_Pysteps):
    def __init__(self, *, n_cascade_levels: int = 6, ar_order: int = 2, buffer_mask: int = 10,
                 timesteps: int = N_OUT, threads: int = 1):
        self.n_cascade_levels, self.ar_order = n_cascade_levels, ar_order
        self.name = f"sprog_c{n_cascade_levels}_ar{ar_order}"
        super().__init__(buffer_mask=buffer_mask, timesteps=timesteps, threads=threads)

    def _inputs(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        db = to_db(x[-(self.ar_order + 1):])
        db[~np.isfinite(db)] = DB_ZERO
        return db, motion(x, self.buffer_mask)

    def predict(self, x: np.ndarray, *, event_id: str, seed: int) -> np.ndarray:
        from pysteps.nowcasts import sprog

        db, v = self._inputs(x)
        if (db <= DB_PRECIP_THR).all():  # nothing to decompose: S-PROG cannot fit its AR model on a dry field
            return np.zeros((1, self.timesteps, *x.shape[-2:]), np.float32)
        with contextlib.redirect_stdout(io.StringIO()):  # pysteps prints its whole configuration per call
            y = sprog.forecast(db, v, self.timesteps, precip_thr=DB_PRECIP_THR,
                               n_cascade_levels=self.n_cascade_levels, ar_order=self.ar_order)
        return _clean(from_db(np.asarray(y))[None], self.nan_stats, event_id)


class PystepsSTEPS(PystepsSPROG):
    def __init__(self, *, n_members: int = 8, n_cascade_levels: int = 6, ar_order: int = 2, buffer_mask: int = 10,
                 timesteps: int = N_OUT, threads: int = 1):
        super().__init__(n_cascade_levels=n_cascade_levels, ar_order=ar_order, buffer_mask=buffer_mask,
                         timesteps=timesteps, threads=threads)
        self.n_members = n_members
        self.name = f"steps_c{n_cascade_levels}_ar{ar_order}_m{n_members}"
        self.nan_stats.name = self.name

    def predict(self, x: np.ndarray, *, event_id: str, seed: int) -> np.ndarray:
        from pysteps.nowcasts import steps

        db, v = self._inputs(x)
        if (db <= DB_PRECIP_THR).all():
            return np.zeros((self.n_members, self.timesteps, *x.shape[-2:]), np.float32)
        with contextlib.redirect_stdout(io.StringIO()):
            y = steps.forecast(db, v, self.timesteps, n_ens_members=self.n_members,
                               n_cascade_levels=self.n_cascade_levels, precip_thr=DB_PRECIP_THR, kmperpixel=1.0,
                               timestep=10, noise_method="nonparametric", ar_order=self.ar_order,
                               vel_pert_method="bps", probmatching_method="cdf", mask_method="incremental",
                               seed=seed % 2**32)
        return _clean(from_db(np.asarray(y)), self.nan_stats, event_id)

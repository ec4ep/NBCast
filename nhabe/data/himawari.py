"""Himawari-8/9 brightness temperature for the satellite row (D-66), read from the files of tools/himawari.py: one
npz per half-hour slot, `bt` uint8 (3, H, W) = bands C09 (6.9 um), C13 (10.4 um), C15 (12.4 um) on the radar grid,
code = round((K - 170) / 0.6), 0 = missing.

Channels per case (N_SAT = 10): for the slots t0 - 80, t0 - 50 and t0 - 20 min (a case starting at s uses s, s + 30,
s + 60; t0 = s + 80, and the tiles of a slot appear 11-17 min after it), the three bands as (K - 250) / 30 with
missing pixels 0; then one channel that is 1 when all three slots are on disk (a missing slot is all 0).
`shuffle` (the control of D-66 H3) reads the same local times of ANOTHER day of the same month instead (a fixed
permutation with no fixed points), so the satellite carries no information about the case but keeps the diurnal
cycle, the season and the input statistics.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

from nhabe.paths import REPO

from .catalog import slot_time, time_slot

N_SAT = 10
SAT_ROOT = REPO / "data" / "himawari"
OFFSETS_MIN = (0, 30, 60)  # after the case start: t0 - 80, - 50, - 20 min
K0, DK = 170.0, 0.6  # tools/himawari.py encoding
BT_MEAN, BT_SCALE = 250.0, 30.0
GRID = 512


def shuffled_days(days: list[str], seed: int) -> dict[str, str]:
    """Each day -> another day of the same month (YYYYMMDD strings): a random cyclic shift inside every month, so no
    day maps to itself (months with a single day on disk map to nothing)."""
    rng = np.random.default_rng(seed)
    out: dict[str, str] = {}
    by_month: dict[str, list[str]] = {}
    for d in sorted(days):
        by_month.setdefault(d[:6], []).append(d)
    for month in sorted(by_month):
        ds = by_month[month]
        if len(ds) < 2:
            continue
        perm = rng.permutation(len(ds))
        shift = int(rng.integers(1, len(ds)))
        for i in range(len(ds)):
            out[ds[perm[i]]] = ds[perm[(i + shift) % len(ds)]]
    return out


class SatReader:
    def __init__(self, root: Path = SAT_ROOT, shuffle: int | None = None):
        self.root = Path(root)
        self.shuffle = shuffle
        self.day_map: dict[str, str] | None = None
        if shuffle is not None:
            days = [p.name for p in self.root.iterdir() if p.is_dir() and p.name.isdigit() and len(p.name) == 8]
            self.day_map = shuffled_days(days, shuffle)

    @staticmethod
    def slots(event_id: str) -> list[str]:
        start = slot_time(event_id)
        return [time_slot(start + dt.timedelta(minutes=m)) for m in OFFSETS_MIN]

    def _load(self, slot: str) -> np.ndarray | None:
        if self.day_map is not None:
            day = self.day_map.get(slot[:8])
            if day is None:
                return None
            slot = day + slot[8:]
        path = self.root / slot[:8] / f"{slot}.npz"
        if not path.exists():
            return None
        code = np.load(path)["bt"]
        kelvin = np.where(code == 0, np.nan, K0 + DK * code.astype(np.float32))
        return np.nan_to_num((kelvin - BT_MEAN) / BT_SCALE, nan=0.0).astype(np.float32)

    def input(self, event_id: str) -> np.ndarray:
        """float32 (N_SAT, H, W) of one case."""
        planes = [self._load(s) for s in self.slots(event_id)]
        shape = next((p.shape[-2:] for p in planes if p is not None), (GRID, GRID))
        out = [p if p is not None else np.zeros((3, *shape), np.float32) for p in planes]
        avail = np.full((1, *shape), float(all(p is not None for p in planes)), np.float32)
        return np.concatenate(out + [avail]).astype(np.float32)


class SatCrops:
    """Crops (WeightedCrops, possibly wrapped) plus "sat" (N_SAT, crop, crop), cut at the rain crop's window."""

    def __init__(self, crops, reader: SatReader):
        self.crops, self.reader = crops, reader
        self.sample_weights = crops.sample_weights

    def set_epoch(self, epoch: int) -> None:
        self.crops.set_epoch(epoch)

    def __len__(self) -> int:
        return len(self.crops)

    def __getitem__(self, k: int) -> dict:
        item = self.crops[k]
        r0, c0 = (int(v) for v in item["origin"])
        c = item["x"].shape[-1]
        item["sat"] = self.reader.input(item["event_id"])[:, r0:r0 + c, c0:c0 + c]
        return item

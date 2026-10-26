"""Read-only access to the radar_prep catalogue: index/<stream>.csv, events/<stream>/events.csv (SPEC §3.1).

The data root (`~/nowcastnet-rewritten/data/nhabe` on the GPU host) is never written to (D-17).
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
from dataclasses import dataclass
from pathlib import Path

STREAM = "NHB_CD1_hyb"  # D-13: input and truth for every model
PPI_STREAM = "NHB_CD1_ppi"  # only used to find the cmax-filled area of the hybrid frames
STEP = dt.timedelta(minutes=10)
N_IN, N_OUT = 9, 20
N_FRAMES = N_IN + N_OUT  # 29 frames = 280 min from first to last
SLOT_FMT = "%Y%m%d%H%M"


def slot_time(slot: str) -> dt.datetime:
    return dt.datetime.strptime(slot, SLOT_FMT)


def time_slot(t: dt.datetime) -> str:
    return t.strftime(SLOT_FMT)


@dataclass(frozen=True)
class EventWindow:
    event_id: str
    slots: tuple[str, ...]  # 29 slots YYYYMMDDHHMM, 10 min apart

    @classmethod
    def from_id(cls, event_id: str) -> EventWindow:
        t0 = slot_time(event_id)
        return cls(event_id, tuple(time_slot(t0 + STEP * i) for i in range(N_FRAMES)))

    @property
    def start(self) -> dt.datetime:
        return slot_time(self.event_id)

    @property
    def issue_time(self) -> dt.datetime:
        """t0: the last input frame, when the forecast is issued."""
        return slot_time(self.slots[N_IN - 1])

    @property
    def day(self) -> dt.date:
        """UTC day of t0: the bootstrap unit (SPEC §3.3)."""
        return self.issue_time.date()

    def days(self) -> frozenset[dt.date]:
        return frozenset(slot_time(s).date() for s in self.slots)


def events_csv(root: Path, stream: str = STREAM) -> Path:
    return Path(root) / "events" / stream / "events.csv"


def read_events(root: Path, stream: str = STREAM) -> list[EventWindow]:
    with open(events_csv(root, stream), newline="") as fh:
        return [EventWindow.from_id(r["event"]) for r in csv.DictReader(fh)]


def index_csv(root: Path, stream: str = STREAM) -> Path:
    return Path(root) / "index" / f"{stream}.csv"


def covered_windows(index: dict[str, dict[str, str]], first: dt.datetime, last: dt.datetime,
                    step: dt.timedelta = 3 * STEP, min_valid_frac: float = 0.5) -> list[EventWindow]:
    """Every window whose first frame is first, first + step, ... <= last, with all 29 frames indexed and
    each frame's valid_frac >= min_valid_frac. No rain condition: unlike events.csv, nothing looks at the future."""
    out, t = [], first
    while t <= last:
        ev = EventWindow.from_id(time_slot(t))
        if all(s in index and float(index[s]["valid_frac"]) >= min_valid_frac for s in ev.slots):
            out.append(ev)
        t += step
    return out


def read_index(root: Path, stream: str) -> dict[str, dict[str, str]]:
    """slot -> row of index/<stream>.csv (png path relative to the data root, kind, cov20, cov35, ...)."""
    with open(index_csv(root, stream), newline="") as fh:
        return {r["slot"]: r for r in csv.DictReader(fh)}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

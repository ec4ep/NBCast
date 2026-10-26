"""Day-based train/val/test split with buffer days, frozen in a manifest (D-14, ADR-0002, SPEC §3.3).

All code reads the split from meta/splits/<stream>.json; nothing recomputes it at train or eval time.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterable, Sequence
from pathlib import Path

from .catalog import (
    N_FRAMES,
    STEP,
    STREAM,
    EventWindow,
    covered_windows,
    events_csv,
    index_csv,
    read_events,
    read_index,
    sha256,
)

# D-14 — locked; changing any of these needs a new D-xx (CONSTRAINTS C11)
FIRST_DAY = dt.date(2020, 7, 1)
TEST_FIRST, TEST_LAST = dt.date(2023, 4, 1), dt.date(2023, 6, 30)
VAL_DAYS_OF_MONTH = (1, 2, 3)
BUFFER_DAYS = 1
INDEP_GAP = STEP * N_FRAMES  # two events share no frame when their starts are >= 290 min apart
SPLITS = ("train", "val", "test")
# window sources: "events" = events.csv (needs rain in >= 20/29 frames, so it looks at the future);
# "cases" = every covered window whose first frame is at :00/:30, no rain condition (D-28, SPEC §3.3)
SOURCES = ("events", "cases")
CASE_STEP = 3 * STEP
CASE_MIN_VALID_FRAC = 0.5
EXPECTED_COUNTS = {
    "events": {"train": 10698, "val": 1198, "test": 1779, "dropped": 914, "test_indep": 198, "val_indep": 141},
    "cases": {"train": 30380, "val": 3373, "test": 4230, "dropped": 2908, "test_indep": 427, "val_indep": 353},
}
DEFAULT_SOURCE = "cases"  # D-28


class TestSplitError(RuntimeError):
    """Raised when the test split is used for training or model selection (CONSTRAINTS C7)."""

    __test__ = False  # not a pytest test class despite the name


def require_not_test(split: str, purpose: str) -> None:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    if split == "test":
        raise TestSplitError(f"the test split must never be used for {purpose}")


def day_sets() -> tuple[frozenset[dt.date], frozenset[dt.date], frozenset[dt.date]]:
    """(val days, buffer days, test days) by the D-14 rule; every other day is a train day."""
    val, buf = set(), set()
    d = FIRST_DAY
    while d < TEST_FIRST:
        if d.day in VAL_DAYS_OF_MONTH:
            val.add(d)
        d += dt.timedelta(days=1)
    for d in val:
        buf |= {d + dt.timedelta(days=k) for k in range(-BUFFER_DAYS, BUFFER_DAYS + 1)}
    buf |= {TEST_FIRST - dt.timedelta(days=k) for k in range(1, BUFFER_DAYS + 1)}
    test, d = set(), TEST_FIRST
    while d <= TEST_LAST:
        test.add(d)
        d += dt.timedelta(days=1)
    return frozenset(val), frozenset(buf - val), frozenset(test)


def assign(event: EventWindow, val: frozenset, buf: frozenset, test: frozenset) -> str:
    """'train' / 'val' / 'test' when all 29 frames lie in days of that split, else 'dropped'."""
    days = event.days()
    if days <= test:
        return "test"
    if days <= val:
        return "val"
    if days & (val | buf | test) or any(d < FIRST_DAY or d > TEST_LAST for d in days):
        return "dropped"
    return "train"


def independent(event_ids: Iterable[str]) -> list[str]:
    """Greedy from the earliest: keep an event when it starts >= 290 min after the last kept one."""
    kept, last = [], None
    for e in sorted(event_ids):
        t = EventWindow.from_id(e).start
        if last is None or t - last >= INDEP_GAP:
            kept.append(e)
            last = t
    return kept


def build_manifest(events: Sequence[EventWindow], stream: str = STREAM, source: str = "events",
                   hashes: dict[str, str] | None = None) -> dict:
    val, buf, test = day_sets()
    groups: dict[str, list[str]] = {k: [] for k in (*SPLITS, "dropped")}
    for ev in events:
        groups[assign(ev, val, buf, test)].append(ev.event_id)
    for k in groups:
        groups[k].sort()
    return {
        "stream": stream,
        "source": source,
        "sha256": dict(hashes or {}),
        "rule": {
            "decision": "D-14",
            "unit": "UTC day; an event belongs to a split only if every day touched by its 29 frames does",
            "test": [TEST_FIRST.isoformat(), TEST_LAST.isoformat()],
            "val_days_of_month": list(VAL_DAYS_OF_MONTH),
            "val_months": [FIRST_DAY.isoformat()[:7], (TEST_FIRST - dt.timedelta(days=1)).isoformat()[:7]],
            "buffer_days": BUFFER_DAYS,
            "extra_buffer": [(TEST_FIRST - dt.timedelta(days=1)).isoformat()],
            "indep_gap_min": int(INDEP_GAP.total_seconds() // 60),
            "case_step_min": int(CASE_STEP.total_seconds() // 60) if source == "cases" else None,
            "case_min_valid_frac": CASE_MIN_VALID_FRAC if source == "cases" else None,
        },
        "counts": {k: len(v) for k, v in groups.items()}
        | {"test_indep": len(independent(groups["test"])), "val_indep": len(independent(groups["val"]))},
        "buffer_days": sorted(d.isoformat() for d in buf),
        **groups,
        "test_indep": independent(groups["test"]),
        "val_indep": independent(groups["val"]),
    }


def manifest_path(repo: Path, stream: str = STREAM) -> Path:
    return Path(repo) / "meta" / "splits" / f"{stream}.json"


def windows(root: Path, stream: str = STREAM, source: str = "events") -> tuple[list[EventWindow], dict[str, str]]:
    """Candidate windows of `source` and the sha256 of the catalogue files they were read from."""
    if source == "events":
        return read_events(root, stream), {"events.csv": sha256(events_csv(root, stream))}
    if source == "cases":
        first = dt.datetime.combine(FIRST_DAY, dt.time())
        last = dt.datetime.combine(TEST_LAST, dt.time(23, 59))
        evs = covered_windows(read_index(root, stream), first, last, CASE_STEP, CASE_MIN_VALID_FRAC)
        return evs, {"index.csv": sha256(index_csv(root, stream))}
    raise ValueError(f"unknown source {source!r}; expected one of {SOURCES}")


def write_manifest(root: Path, out: Path, stream: str = STREAM, source: str = "events") -> dict:
    evs, hashes = windows(root, stream, source)
    m = build_manifest(evs, stream, source, hashes)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=1) + "\n")
    return m


def check_hashes(manifest: dict, root: Path) -> None:
    """CONSTRAINTS C3: the catalogue files still hash to what the manifest recorded."""
    files = {"events.csv": events_csv(root, manifest["stream"]), "index.csv": index_csv(root, manifest["stream"])}
    for name, want in manifest["sha256"].items():
        got = sha256(files[name])
        if got != want:
            raise RuntimeError(f"{files[name]} changed: sha256 {got} != manifest {want}")


def load_split(manifest: Path, split: str, *, root: Path | None = None) -> list[str]:
    """Window ids of `split` ('train', 'val', 'test', 'val_indep', 'test_indep').

    With `root`, also checks the catalogue hashes recorded in the manifest (CONSTRAINTS C3).
    """
    m = json.loads(Path(manifest).read_text())
    if root is not None:
        check_hashes(m, root)
    if split not in (*SPLITS, "dropped", "test_indep", "val_indep"):
        raise ValueError(f"unknown split {split!r}")
    return list(m[split])

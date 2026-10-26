"""CONSTRAINTS C3 (split integrity) and the D-14 part of C11 (locked constants)."""

import datetime as dt
import json
from pathlib import Path

import pytest

from nhabe.data.catalog import EventWindow, covered_windows, slot_time
from nhabe.data.splits import (
    BUFFER_DAYS,
    CASE_MIN_VALID_FRAC,
    CASE_STEP,
    DEFAULT_SOURCE,
    EXPECTED_COUNTS,
    FIRST_DAY,
    INDEP_GAP,
    TEST_FIRST,
    TEST_LAST,
    VAL_DAYS_OF_MONTH,
    assign,
    build_manifest,
    day_sets,
    independent,
    load_split,
    manifest_path,
)

MANIFEST = manifest_path(Path(__file__).resolve().parents[1])
D = dt.date


def test_d14_constants_are_locked():
    assert (FIRST_DAY, TEST_FIRST, TEST_LAST) == (D(2020, 7, 1), D(2023, 4, 1), D(2023, 6, 30))
    assert VAL_DAYS_OF_MONTH == (1, 2, 3) and BUFFER_DAYS == 1
    assert INDEP_GAP == dt.timedelta(minutes=290)
    assert EXPECTED_COUNTS["events"] == {"train": 10698, "val": 1198, "test": 1779, "dropped": 914,
                                         "test_indep": 198, "val_indep": 141}
    assert EXPECTED_COUNTS["cases"] == {"train": 30380, "val": 3373, "test": 4230, "dropped": 2908,
                                        "test_indep": 427, "val_indep": 353}
    assert DEFAULT_SOURCE == "cases"
    assert CASE_STEP == dt.timedelta(minutes=30) and CASE_MIN_VALID_FRAC == 0.5


def test_day_sets():
    val, buf, test = day_sets()
    assert len(val) == 33 * 3  # 07/2020 .. 03/2023
    assert all(d.day in (1, 2, 3) and d < TEST_FIRST for d in val)
    assert {D(2020, 6, 30), D(2020, 7, 4), D(2022, 12, 31), D(2023, 3, 4), D(2023, 3, 31)} <= buf
    assert not (val & buf) and not (val & test) and not (buf & test)
    assert min(test) == TEST_FIRST and max(test) == TEST_LAST and len(test) == 91


@pytest.mark.parametrize("start, expected", [
    ("202108011200", "val"),        # 12:00 + 280 min stays on 1 Aug
    ("202108012200", "val"),        # crosses into 2 Aug, still val
    ("202108032200", "dropped"),    # crosses into the buffer day 4 Aug
    ("202108041200", "dropped"),    # inside the buffer
    ("202108051200", "train"),
    ("202107312200", "dropped"),    # buffer day 31 Jul
    ("202303302200", "dropped"),    # crosses into 31 Mar 2023
    ("202304010000", "test"),
    ("202306302200", "dropped"),    # runs past the last test day
])
def test_assign(start, expected):
    assert assign(EventWindow.from_id(start), *day_sets()) == expected


def test_independent_is_greedy_from_earliest():
    ids = ["202108051200", "202108051230", "202108051650", "202108051700", "202108052140"]
    assert independent(ids) == ["202108051200", "202108051650", "202108052140"]


def test_event_window():
    ev = EventWindow.from_id("202108052350")
    assert len(ev.slots) == 29 and ev.slots[-1] == "202108060430"
    assert ev.issue_time == dt.datetime(2021, 8, 6, 1, 10)
    assert ev.day == D(2021, 8, 6)  # bootstrap day = day of t0, the 9th frame
    assert ev.days() == {D(2021, 8, 5), D(2021, 8, 6)}


def test_build_manifest_counts_match_lists():
    evs = [EventWindow.from_id(e) for e in ("202108011200", "202108051200", "202304020000", "202108041200")]
    m = build_manifest(evs)
    assert (m["val"], m["train"], m["test"], m["dropped"]) == (
        ["202108011200"], ["202108051200"], ["202304020000"], ["202108041200"])
    assert m["counts"]["train"] == 1 and m["test_indep"] == ["202304020000"]


def _manifest() -> dict:
    if not MANIFEST.exists():
        pytest.fail(f"{MANIFEST} missing: run `python -m nhabe.data split <data_root>` on the GPU host")
    return json.loads(MANIFEST.read_text())


def test_committed_manifest_is_consistent():
    m = _manifest()
    assert m["source"] == DEFAULT_SOURCE and set(m["sha256"]) == {"index.csv"}
    assert m["counts"] == EXPECTED_COUNTS[m["source"]]
    sets = {k: set(m[k]) for k in ("train", "val", "test", "dropped")}
    assert sum(len(s) for s in sets.values()) == len(set().union(*sets.values()))  # no event in two sets
    assert set(m["test_indep"]) <= sets["test"] and set(m["val_indep"]) <= sets["val"]
    val, buf, test = day_sets()
    for e in m["train"]:
        assert not (EventWindow.from_id(e).days() & (val | buf | test))
    for e in m["val"]:
        assert EventWindow.from_id(e).days() <= val
    for e in m["test"]:
        assert EventWindow.from_id(e).days() <= test


@pytest.mark.gpu
def test_manifest_matches_real_events(real_root):
    m = _manifest()
    assert m["sha256"]
    assert load_split(MANIFEST, "test_indep", root=real_root) == m["test_indep"]


def test_covered_windows_need_every_frame_and_coverage():
    t0 = dt.datetime(2021, 8, 5, 12, 0)
    slots = [EventWindow.from_id("202108051200").slots[0]]
    index = {}
    t = t0
    while t < t0 + dt.timedelta(hours=6):
        index[t.strftime("%Y%m%d%H%M")] = {"valid_frac": "0.9"}
        t += dt.timedelta(minutes=10)
    got = covered_windows(index, t0, t0 + dt.timedelta(hours=2), dt.timedelta(minutes=30), 0.5)
    assert [e.event_id for e in got] == ["202108051200", "202108051230", "202108051300"]  # 6 h = 36 frames
    index["202108051500"]["valid_frac"] = "0.4"
    got = covered_windows(index, t0, t0 + dt.timedelta(hours=2), dt.timedelta(minutes=30), 0.5)
    assert got == [] and slot_time(slots[0]) == t0


def test_load_split_checks_hashes(synthetic_root, tmp_path):
    from nhabe.data.splits import write_manifest

    out = tmp_path / "m.json"
    m = write_manifest(synthetic_root, out, source="events")
    assert set(m["sha256"]) == {"events.csv"} and m["source"] == "events"
    assert load_split(out, "val", root=synthetic_root) == ["202108011200"]
    (synthetic_root / "events" / m["stream"] / "events.csv").write_text("event,start_utc\n")
    with pytest.raises(RuntimeError, match="changed"):
        load_split(out, "val", root=synthetic_root)


def test_case_manifest_from_index(synthetic_root, tmp_path):
    from nhabe.data.splits import write_manifest

    m = write_manifest(synthetic_root, tmp_path / "c.json", source="cases")
    assert m["source"] == "cases" and set(m["sha256"]) == {"index.csv"}
    assert m["val"] == ["202108011200"]  # the synthetic root holds exactly one 29-frame window
    with pytest.raises(ValueError):
        write_manifest(synthetic_root, tmp_path / "x.json", source="rain")

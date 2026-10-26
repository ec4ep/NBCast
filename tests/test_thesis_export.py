"""Thesis tables and figures are exported from the report JSON only (TASKS F-02, CONSTRAINTS C4)."""

from __future__ import annotations

import csv
import json

import pytest
from test_report import runs, spec  # noqa: F401 — reuse the report fixture (three val runs)

from nhabe.eval.report import write_report
from nhabe.eval.thesis import export


def rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def test_tables_carry_the_report_numbers(runs, tmp_path):  # noqa: F811 — pytest fixture
    _, js = write_report(spec(runs), tmp_path / "rep")
    report = json.loads(js.read_text())
    files = export(js, tmp_path / "thesis")
    main = {r["model"]: r for r in rows(tmp_path / "thesis" / "main_val.csv")}
    for name, r in report["splits"]["val"]["runs"].items():
        assert float(main[name]["P"]) == pytest.approx(r["P"]["estimate"], abs=5e-7)
        assert float(main[name]["P_low"]) == pytest.approx(r["P"]["low"], abs=5e-7)
    csi = rows(tmp_path / "thesis" / "csi_val.csv")
    assert len(csi) == 3 * 6 * 20  # models x thresholds x leads
    diff = {(r["model"], r["metric"]): r for r in rows(tmp_path / "thesis" / "diff_val.csv")}
    got = float(diff[("good", "P_block5")]["estimate"])
    assert got == pytest.approx(report["splits"]["val"]["vs_reference"]["good"]["P"]["5"]["estimate"], abs=5e-7)
    pngs = [f for f in files if f.suffix == ".png"]
    assert pngs and all(f.stat().st_size > 1000 for f in pngs)


def test_export_is_reproducible(runs, tmp_path):  # noqa: F811 — pytest fixture
    _, js = write_report(spec(runs), tmp_path / "rep")
    a = {f.name: f.read_bytes() for f in export(js, tmp_path / "a") if f.suffix == ".csv"}
    b = {f.name: f.read_bytes() for f in export(js, tmp_path / "b") if f.suffix == ".csv"}
    assert a == b

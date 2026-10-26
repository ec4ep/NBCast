"""`nhabe report` and `nhabe check-results` (TASKS M0-10, CONSTRAINTS C4): every number in docs/results comes from
the run directories, and a hand edit (even two swapped cells) is caught by regenerating and diffing."""

from __future__ import annotations

import json
import re
import shutil

import numpy as np
import pytest

from nhabe.data.masks import MaskConfig
from nhabe.data.reader import EventReader
from nhabe.eval.harness import evaluate
from nhabe.eval.provenance import ProvenanceError
from nhabe.eval.report import build_report, check_results, render_markdown, write_report

# the 1st of 12 months, spread over the val calendar (days 1-3 of each month) so that no 5-day-block replicate
# misses every rainy day (that replicate's CSI would be 0/0 and make the CI NaN)
CASES = tuple(f"{2020 + (m - 1) // 12}{(m - 1) % 12 + 1:02d}011200" for m in range(8, 20))
PROV = {"split_manifest": "m", "clutter": "c"}
REPS = 300


# Synthetic data must not be degenerate, or the bootstrap tests cannot fail: truth intensity varies by case (two
# weak days have no event at lead 7, so CSI denominators differ between days: otherwise ratio of sums = mean of
# daily ratios), and the reference's error varies by case against it (weak days over-forecast, some strong days
# under-forecast), so that even after in-sample quantile mapping some days score worse than others.
GAIN = (1.0, 0.45, 0.9, 1.1, 0.8, 1.2, 0.5, 0.95, 1.05, 0.85, 1.15, 1.0)
JITTER = (1.0, 1.4, 1.2, 0.6, 0.6, 1.0, 1.4, 1.0, 0.7, 1.3, 0.8, 1.1)


class Scaled:
    """The truth times `scale` (NaN -> 0), times the case's JITTER factor when `jitter`: scale 1 is perfect."""

    n_members = 1

    def __init__(self, reader, name: str, scale: float, jitter: bool = False):
        self.reader, self.name, self.scale, self.jitter = reader, name, scale, jitter

    def predict(self, x, *, event_id, seed):
        f = self.scale * (JITTER[CASES.index(event_id)] if self.jitter else 1.0)
        return (f * np.nan_to_num(self.reader.load(event_id).y)).astype(np.float32)[None]


@pytest.fixture(scope="module")
def runs(tmp_path_factory, root_factory):
    tmp = tmp_path_factory.mktemp("report")
    # ref (f x gain <= 0.48) misses lead 7 (truth 19 x gain) on every day, so its P < 1 in every replicate
    root = root_factory(tmp / "data", event_ids=CASES, gain=dict(zip(CASES, GAIN, strict=True)))
    reader = EventReader(root, mask_cfg=MaskConfig(region_side=64))
    out = {}
    for name, scale, jitter in (("ref", 0.4, True), ("good", 1.0, False), ("same", 0.4, True)):
        out[name] = tmp / "runs" / "eval" / name / "val"
        evaluate(Scaled(reader, name, scale, jitter), reader, list(CASES), "val", out[name], provenance=PROV,
                 deployed="t", writable_roots=[tmp])
    out["tmp"] = tmp
    return out


def spec(runs, names=("ref", "good", "same")) -> dict:
    return {"name": "T", "title": "test report", "reference": "ref", "runs": [str(runs[n]) for n in names],
            "reps": REPS}


def test_point_estimates_come_from_the_runs(runs):
    rep = build_report(spec(runs))
    for name in ("ref", "good"):
        metrics = json.loads((runs[name] / "metrics.json").read_text())
        row = rep["splits"]["val"]["runs"][name]
        assert row["P"]["estimate"] == pytest.approx(metrics["P"])
        assert row["P_QM"]["estimate"] == pytest.approx(metrics["full"]["P_QM_in_sample"])
    assert rep["splits"]["val"]["runs"]["good"]["P"]["estimate"] == pytest.approx(1.0)


def test_days_differ_so_the_bootstrap_has_spread(runs):
    p = build_report(spec(runs))["splits"]["val"]["runs"]["ref"]["P"]
    assert p["low"] < p["estimate"] < p["high"] and p["n_nan"] == 0


def test_identical_models_have_a_zero_width_paired_ci(runs):
    diff = build_report(spec(runs))["splits"]["val"]["vs_reference"]["same"]["P"]
    for block in ("3", "5", "7"):
        assert diff[block]["estimate"] == 0.0 and diff[block]["low"] == 0.0 and diff[block]["high"] == 0.0
    qm = build_report(spec(runs))["splits"]["val"]["vs_reference"]["same"]["P_QM"]
    assert qm["estimate"] == 0.0 and qm["low"] == 0.0 and qm["high"] == 0.0


def test_better_model_has_a_positive_paired_difference(runs):
    diff = build_report(spec(runs))["splits"]["val"]["vs_reference"]["good"]["P"]["5"]
    assert diff["estimate"] > 0 and diff["low"] > 0


def test_report_is_reproducible(runs):
    assert render_markdown(build_report(spec(runs))) == render_markdown(build_report(spec(runs)))


def test_check_results_passes_on_a_fresh_report(runs, tmp_path):
    md, js = write_report(spec(runs), tmp_path)
    assert check_results(spec(runs), md, js) == []


def test_check_results_catches_two_swapped_cells(runs, tmp_path):
    md, js = write_report(spec(runs), tmp_path)
    text = md.read_text()
    line = next(ln for ln in text.splitlines() if ln.startswith("| ref "))
    nums = re.findall(r"\d\.\d{3}", line)
    a, b = next((x, y) for x in nums for y in nums if x != y)
    swapped = line.replace(a, "\0").replace(b, a).replace("\0", b)
    md.write_text(text.replace(line, swapped))
    assert check_results(spec(runs), md, js)


def test_check_results_catches_an_edited_json_number(runs, tmp_path):
    md, js = write_report(spec(runs), tmp_path)
    data = json.loads(js.read_text())
    data["splits"]["val"]["runs"]["good"]["P"]["estimate"] = 0.5
    js.write_text(json.dumps(data))
    assert check_results(spec(runs), md, js)


def test_report_refuses_to_pair_runs_on_different_cases(runs):
    other = runs["tmp"] / "runs" / "eval" / "other" / "val"
    shutil.copytree(runs["good"], other)
    meta = json.loads((other / "meta.json").read_text())
    meta |= {"cases": "different", "model": "other"}
    (other / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ProvenanceError):
        build_report(spec(runs) | {"runs": [str(runs["ref"]), str(other)]})


def test_runs_without_full_sums_still_report_p(runs, tmp_path):
    bare = tmp_path / "bare" / "val"
    shutil.copytree(runs["good"], bare)
    (bare / "daily_sums.npz").unlink()
    meta = json.loads((bare / "meta.json").read_text()) | {"model": "bare"}
    (bare / "meta.json").write_text(json.dumps(meta))
    row = build_report(spec(runs) | {"runs": [str(runs["ref"]), str(bare)]})["splits"]["val"]["runs"]["bare"]
    assert row["P"]["estimate"] == pytest.approx(1.0) and row["P_QM"] is None

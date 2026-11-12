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
    opt = build_report(spec(runs))["splits"]["val"]["vs_reference"]["same"]["P_opt"]
    assert opt["estimate"] == 0.0 and opt["low"] == 0.0 and opt["high"] == 0.0


def test_p_opt_is_out_of_fold_on_val_and_reported_with_its_bias(runs):
    rep = build_report(spec(runs))["splits"]["val"]
    ref, good = rep["runs"]["ref"], rep["runs"]["good"]
    assert ref["P_opt"]["out_of_fold"] is True and len(ref["tau_opt_mm_h"]) == len(rep["runs"]["ref"]["csi_table"][0])
    assert ref["P_opt"]["estimate"] >= ref["P"]["estimate"]  # ref under-forecasts (x 0.4): its own threshold helps
    assert ref["bias_opt"] > ref["bias10"]
    assert good["P_opt"]["estimate"] == pytest.approx(1.0)  # a perfect forecast stays perfect out of fold
    assert "P_opt [95% CI]" in render_markdown(build_report(spec(runs)))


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


# --- *_indep: ensemble (D-32), exceedance (D-34), spectra, speed (S8) ----------------------------------------------

class Members(Scaled):
    """Two members around the scaled truth (x 0.8 and x 1.2): an ensemble with spread."""

    n_members = 2

    def predict(self, x, *, event_id, seed):
        y = super().predict(x, event_id=event_id, seed=seed)[0]
        return np.stack([0.8 * y, 1.2 * y])


class WithProbs(Scaled):
    exceedance_thresholds = (5.0, 10.0, 20.0)

    def predict(self, x, *, event_id, seed):
        y = super().predict(x, event_id=event_id, seed=seed)
        self.exceedance_probs = np.stack([(y[0] >= t) * 0.9 + 0.05 for t in self.exceedance_thresholds]).astype(
            np.float32)
        return y


@pytest.fixture(scope="module")
def indep(tmp_path_factory, root_factory):
    tmp = tmp_path_factory.mktemp("indep")
    root = root_factory(tmp / "data", event_ids=CASES, gain=dict(zip(CASES, GAIN, strict=True)))
    reader = EventReader(root, mask_cfg=MaskConfig(region_side=64))
    out = {}
    for name, f in (("ref", Scaled(reader, "ref", 0.4, True)), ("ens", Members(reader, "ens", 1.0)),
                    ("exc", WithProbs(reader, "exc", 1.0))):
        out[name] = tmp / "runs" / "eval" / name / "val_indep"
        evaluate(f, reader, list(CASES), "val_indep", out[name], provenance=PROV, deployed="t", writable_roots=[tmp])
    (out["ens"].parent / "speed.json").write_text(json.dumps(
        {"model": "ens", "device": "cuda:0", "n_params": 12_345_678, "vram_peak_gb": 3.21, "n_members": 2,
         "s_per_forecast_median": 1.5, "s_per_member_median": 0.75}))
    return out


def indep_spec(indep) -> dict:
    return {"name": "I", "reference": "ref", "runs": [str(indep[n]) for n in ("ref", "ens", "exc")], "reps": REPS}


def test_ensemble_numbers_with_ci(indep):
    rows = build_report(indep_spec(indep))["splits"]["val_indep"]["runs"]
    ens = rows["ens"]["ensemble"]
    assert ens["crps_fair"]["low"] <= ens["crps_fair"]["estimate"] <= ens["crps_fair"]["high"]
    assert ens["spread_skill"] is not None and abs(sum(ens["rank_hist"]) - 1) < 1e-9
    assert rows["ref"]["ensemble"]["crps_fair"]["estimate"] > 0 and "rank_hist" not in rows["ref"]["ensemble"]


def test_crps_is_paired_between_ensemble_and_deterministic(indep):
    diff = build_report(indep_spec(indep))["splits"]["val_indep"]["vs_reference"]["ens"]["crps_fair"]
    assert diff["estimate"] < 0 and diff["high"] < 0  # the near-truth ensemble beats the 0.4x reference


def test_exceedance_spectra_and_speed_are_reported(indep):
    rep = build_report(indep_spec(indep))
    rows = rep["splits"]["val_indep"]["runs"]
    assert set(rows["exc"]["brier"]) == {"5", "10", "20"} and rows["exc"]["brier"]["10"] < 0.1
    assert rows["ref"].get("brier") is None and set(rows["ens"]["brier"]) == {"5", "10", "20"}  # member fractions
    assert set(rows["ens"]["rapsd_ratio"]) == {str(lead) for lead in (3, 6, 12, 18)}
    assert rows["ens"]["speed"]["n_params"] == 12_345_678 and rows["ref"]["speed"] is None
    md = render_markdown(rep)
    for heading in ("Ensemble (D-32)", "Exceedance probabilities (D-34)", "Spectra", "Speed"):
        assert heading in md


# --- groups (life-cycle stages, D-39) ------------------------------------------------------------------------------

STAGE = {c: ("initiation", "growth", "decay", "steady")[i % 4] for i, c in enumerate(CASES)}


@pytest.fixture(scope="module")
def grouped(tmp_path_factory, root_factory):
    tmp = tmp_path_factory.mktemp("grouped")
    root = root_factory(tmp / "data", event_ids=CASES, gain=dict(zip(CASES, GAIN, strict=True)))
    reader = EventReader(root, mask_cfg=MaskConfig(region_side=64))
    out = {}
    for name, scale, jitter in (("ref", 0.4, True), ("good", 1.0, False)):
        out[name] = tmp / "runs" / "eval" / name / "val"
        evaluate(Scaled(reader, name, scale, jitter), reader, list(CASES), "val", out[name], provenance=PROV,
                 deployed="t", writable_roots=[tmp], groups=STAGE)
    return out


def grouped_spec(g) -> dict:
    return {"name": "G", "reference": "ref", "runs": [str(g["ref"]), str(g["good"])], "reps": REPS,
            "combine": {"initiation+growth": ["initiation", "growth"]}, "exploratory": ["initiation"]}


def test_group_scores_and_the_combined_group(grouped):
    from nhabe.eval.contingency import primary_endpoint

    rep = build_report(grouped_spec(grouped))
    ref = rep["splits"]["val"]["runs"]["ref"]["by_group"]
    by = np.load(grouped["ref"] / "daily_counts_by_group.npz")
    assert ref["decay"]["P"]["estimate"] == pytest.approx(primary_endpoint(by["decay"].sum(axis=0)))
    both = by["initiation"].sum(axis=0) + by["growth"].sum(axis=0)
    assert ref["initiation+growth"]["P"]["estimate"] == pytest.approx(primary_endpoint(both))
    assert ref["initiation+growth"]["n_cases"] == ref["initiation"]["n_cases"] + ref["growth"]["n_cases"]
    assert ref["initiation"]["exploratory"] and not ref["growth"]["exploratory"]
    diff = rep["splits"]["val"]["vs_reference"]["good"]["by_group"]["initiation+growth"]
    assert diff["estimate"] > 0
    assert "By group" in render_markdown(rep) and "exploratory" in render_markdown(rep)


def test_combined_group_skips_parts_without_cases(grouped):
    """A split may have no case in some group (val_indep: no initiation-evening); the combination sums the rest."""
    spec = grouped_spec(grouped) | {"combine": {"initiation+growth": ["initiation", "growth", "hail"],
                                                "none": ["hail"]}}
    rep = build_report(spec)
    ref = rep["splits"]["val"]["runs"]["ref"]["by_group"]
    plain = build_report(grouped_spec(grouped))["splits"]["val"]["runs"]["ref"]["by_group"]
    assert ref["initiation+growth"] == plain["initiation+growth"]
    assert "none" not in ref and "none" not in rep["splits"]["val"]["vs_reference"]["good"]["by_group"]


def test_groups_are_paired_only_with_the_same_assignment(grouped, tmp_path):
    other = tmp_path / "other" / "val"
    shutil.copytree(grouped["good"], other)
    meta = json.loads((other / "meta.json").read_text()) | {"groups": "different", "model": "other"}
    (other / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ProvenanceError):
        build_report(grouped_spec(grouped) | {"runs": [str(grouped["ref"]), str(other)]})


# --- test-split P_QM: the map comes from the same model's full val run (D-30) --------------------------------------

def test_test_split_qm_map_needs_the_matching_full_val_run(tmp_path_factory, root_factory):
    tmp = tmp_path_factory.mktemp("frozen")
    val_cases, test_cases = CASES[:6], ("202304051200", "202305051200", "202306051200")
    root = root_factory(tmp / "data", event_ids=val_cases + test_cases)
    reader = EventReader(root, mask_cfg=MaskConfig(region_side=64))
    base = tmp / "runs" / "eval" / "ref"
    prov = PROV | {"model_id": "m1", "limit": None}
    f = Scaled(reader, "ref", 0.4)
    evaluate(f, reader, list(val_cases), "val", base / "val", provenance=prov, deployed="t", writable_roots=[tmp])
    evaluate(f, reader, list(test_cases), "test", base / "test", provenance=prov, deployed="v1", frozen=True,
             writable_roots=[tmp], test_log=tmp / "test_access.log")
    spec = {"name": "F", "reference": "ref", "runs": [str(base / "test")], "reps": REPS}
    row = build_report(spec)["splits"]["test"]["runs"]["ref"]
    assert row["P_QM"] is not None and row["P_QM"]["in_sample"] is False
    assert row["P_opt"] is not None and row["P_opt"]["out_of_fold"] is False  # thresholds fitted on the val run
    for bad in ({"limit": 50}, {"model_id": "m2"}, {"clutter": "other"}):
        meta = json.loads((base / "val" / "meta.json").read_text())
        (base / "val" / "meta.json").write_text(json.dumps(meta | bad))
        with pytest.raises(ProvenanceError):
            build_report(spec)
        (base / "val" / "meta.json").write_text(json.dumps(meta))


def test_explicit_pairs_for_ablation_steps(runs):
    """Ablation rows are compared with the row above (B1 vs B0, B2 vs B1, ...), not all with one reference."""
    rep = build_report(spec(runs) | {"pairs": [["good", "same"], ["same", "ref"]]})
    pairs = rep["splits"]["val"]["pairs"]
    assert set(pairs) == {"good - same", "same - ref"}
    assert pairs["same - ref"]["P"]["5"]["estimate"] == 0.0 and pairs["good - same"]["P"]["5"]["estimate"] > 0
    assert "Ablation steps" in render_markdown(rep)
    with pytest.raises(KeyError):
        build_report(spec(runs) | {"pairs": [["good", "missing"]]})


def test_a_pair_is_compared_only_in_the_splits_that_have_both_runs(runs, indep):
    """M0-13: LK on blocked-as-no-data input exists on val_indep only; val still reports, without that pair."""
    both = spec(runs) | {"runs": spec(runs)["runs"] + indep_spec(indep)["runs"], "pairs": [["ens", "ref"]]}
    rep = build_report(both)
    assert rep["splits"]["val"]["pairs"] == {} and set(rep["splits"]["val_indep"]["pairs"]) == {"ens - ref"}
    with pytest.raises(KeyError, match="no split"):
        build_report(both | {"pairs": [["ens", "good"]]})  # both exist, but never in the same split


def test_data_section_reads_the_meta_files(runs, tmp_path):
    """M0: clutter map and monthly report come from meta/ (relative to the report root); check-results covers them."""
    shutil.copytree(runs["tmp"] / "runs", tmp_path / "runs")
    (tmp_path / "meta").mkdir()
    clutter = {"n_pixels": 7, "frames": "train days", "echo_dbz": 20.0, "min_freq": 0.1, "ratio": 3.0,
               "window_km": 15, "max_dbz_std": 5.53, "max_dbz_std_rule": "median", "n_candidates": 13,
               "clutter_png_sha256": "795b93fda9d3abc",
               "diagnostic_dry_val": {"pairs": 10, "threshold_mm_h": 1.0, "hits_total": 4, "hits_outside_clutter": 3,
                                      "pixels_hit_ge_5pct_inside": 1, "pixels_hit_ge_5pct_outside": 2}}
    monthly = {"stream": "S", "rainy_cov20": 0.01, "note": "report only",
               "flags": {"rule": "low", "months": {"2021-11": 0.242}},
               "months": {"2021-10": {"frames": 10, "rainy_frac": 0.5, "max_dbz_p50": 50.0, "max_dbz_p99": 55.0,
                                      "cov35_over_cov20_median": 0.1, "cov35_ratio_vs_same_month": 1.0},
                          "2021-11": {"frames": 9, "rainy_frac": 0.2, "cov35_over_cov20_median": 0.02,
                                      "cov35_ratio_vs_same_month": 0.242}}}
    (tmp_path / "meta" / "clutter.json").write_text(json.dumps(clutter))
    (tmp_path / "meta" / "monthly.json").write_text(json.dumps(monthly))
    rel = {"name": "D", "reference": "ref", "runs": ["runs/eval/ref/val"], "reps": 50,
           "data": {"clutter": "meta/clutter.json", "monthly": "meta/monthly.json"}}
    md, js = write_report(rel, tmp_path / "out", root=tmp_path)
    text = md.read_text()
    assert "## Data" in text and "7 pixels masked" in text and "flagged: 2021-11 (0.24)" in text
    assert "| 2021-11 | 9 | 0.20 | — / — | 0.020 | 0.24 | ⚑ |" in text
    assert check_results(rel, md, js, root=tmp_path) == []
    monthly["flags"]["months"] = {}  # a changed meta file is caught like a changed run
    (tmp_path / "meta" / "monthly.json").write_text(json.dumps(monthly))
    assert check_results(rel, md, js, root=tmp_path)

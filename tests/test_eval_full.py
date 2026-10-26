"""The harness records the SPEC §5.2 metrics of the scored field next to the contingency counts (TASKS M0-08):
pooled CSI, FSS, 1-hour totals, QM histograms (P_QM), and RAPSD on the *_indep subsets."""

from __future__ import annotations

import json

import numpy as np
import pytest

from nhabe.data.masks import MaskConfig
from nhabe.data.reader import EventReader
from nhabe.eval.contingency import calendar_days
from nhabe.eval.harness import evaluate, score_cases
from nhabe.eval.protocol import PRIMARY_THRESHOLD, THRESHOLDS
from nhabe.eval.spatial import POOL_KERNELS
from nhabe.eval.spectral import RAPSD_LEADS
from nhabe.forecasters.base import ForecastContractError

CASE = "202108011200"
FULL_KEYS = {"pooled4", "pooled16", "fss", "accum", "accum_abs", "qm_hist", "qm_events"}


class Replay:
    """The truth itself, NaN -> 0: every score is perfect wherever it is defined."""

    name, n_members = "replay", 1

    def __init__(self, reader, scale: float = 1.0):
        self.reader, self.scale = reader, scale

    def predict(self, x, *, event_id, seed):
        return (self.scale * np.nan_to_num(self.reader.load(event_id).y)).astype(np.float32)[None]


def defined(a) -> np.ndarray:
    a = np.array(a, dtype=float)
    assert (~np.isnan(a)).any(), "nothing defined: the test would pass vacuously"
    return a[~np.isnan(a)]


@pytest.fixture
def reader(synthetic_root):
    return EventReader(synthetic_root, mask_cfg=MaskConfig(region_side=64))


def test_perfect_forecast_scores_perfectly_on_every_metric(reader, tmp_path):
    m = evaluate(Replay(reader), reader, [CASE], "val", tmp_path / "o", provenance={}, deployed="t",
                 writable_roots=[tmp_path])
    full = m["full"]
    for k in POOL_KERNELS:
        assert np.all(defined(full["pooled"][str(k)]["csi"]) == 1.0)
    assert np.all(defined(full["fss"]) == 1.0)
    assert np.all(defined(full["accum_1h"]["csi"]) == 1.0)
    assert np.all(defined(full["accum_1h"]["mae_mm"]) == 0.0)
    assert full["P_QM_in_sample"] == pytest.approx(m["P"])
    z = np.load(tmp_path / "o" / "daily_sums.npz")
    assert FULL_KEYS <= set(z.files) and "rapsd" not in z.files


def test_event_histogram_agrees_with_the_contingency_counts(reader, tmp_path):
    """Hits + misses at the primary threshold = all pixels where obs >= 10 = the event histogram's total."""
    evaluate(Replay(reader, scale=0.5), reader, [CASE], "val", tmp_path / "o", provenance={}, deployed="t",
             writable_roots=[tmp_path])
    z = np.load(tmp_path / "o" / "daily_sums.npz")
    counts = np.load(tmp_path / "o" / "daily_counts.npz")["counts"].sum(axis=0)
    k = THRESHOLDS.index(PRIMARY_THRESHOLD)
    np.testing.assert_array_equal(z["qm_events"].sum(axis=(0, 2)), counts[:, k, 0] + counts[:, k, 1])
    np.testing.assert_array_equal(z["qm_hist"].sum(axis=(0, 3))[:, 0], counts[:, k].sum(axis=-1))


def test_indep_split_adds_spectra(reader, tmp_path):
    m = evaluate(Replay(reader), reader, [CASE], "val_indep", tmp_path / "o", provenance={}, deployed="t",
                 writable_roots=[tmp_path])
    ratio = np.array(m["full"]["rapsd_ratio"], dtype=float)
    assert ratio.shape[0] == len(RAPSD_LEADS)
    np.testing.assert_allclose(defined(ratio), 1.0)
    assert "rapsd" in np.load(tmp_path / "o" / "daily_sums.npz").files


def test_metrics_json_is_strict_json(reader, tmp_path):
    evaluate(Replay(reader, scale=0.5), reader, [CASE], "val_indep", tmp_path / "o", provenance={}, deployed="t",
             writable_roots=[tmp_path])
    text = (tmp_path / "o" / "metrics.json").read_text()
    json.loads(text, parse_constant=lambda c: pytest.fail(f"non-standard JSON constant {c}"))


def test_training_validation_stays_contingency_only(reader):
    """score_cases without a `full` accumulator computes only the counts (the loop validates every val_every)."""
    daily = score_cases(Replay(reader), reader, [CASE], calendar_days("val"), log_every=0)
    assert daily.total().shape == (20, len(THRESHOLDS), 4)


class WithExceedance(Replay):
    """B4-style forecaster: the rain field plus P(y >= k) for k = 5/10/20 (D-34). `perfect` gives 0/1 from the
    truth; otherwise 0.5 everywhere. `shape` overrides the probability array's shape (contract test)."""

    exceedance_thresholds = (5.0, 10.0, 20.0)

    def __init__(self, reader, perfect: bool = True, shape: tuple | None = None):
        super().__init__(reader)
        self.perfect, self.shape, self.exceedance_probs = perfect, shape, None

    def predict(self, x, *, event_id, seed):
        y = np.nan_to_num(self.reader.load(event_id).y)
        if self.perfect:
            p = np.stack([(y >= t) for t in self.exceedance_thresholds]).astype(np.float32)
        else:
            p = np.full((3, *y.shape), 0.5, np.float32)
        self.exceedance_probs = p if self.shape is None else np.zeros(self.shape, np.float32)
        return y.astype(np.float32)[None]


def test_exceedance_probabilities_are_scored(reader, tmp_path):
    m = evaluate(WithExceedance(reader), reader, [CASE], "val", tmp_path / "o", provenance={}, deployed="t",
                 writable_roots=[tmp_path])
    exc = m["full"]["exceedance"]
    assert exc["thresholds_mm_h"] == [5.0, 10.0, 20.0]
    np.testing.assert_allclose(np.array(exc["brier"], dtype=float), 0.0)
    m = evaluate(WithExceedance(reader, perfect=False), reader, [CASE], "val", tmp_path / "h", provenance={},
                 deployed="t", writable_roots=[tmp_path])
    np.testing.assert_allclose(np.array(m["full"]["exceedance"]["brier"], dtype=float), 0.25)
    assert {"exc_brier", "exc_reliability"} <= set(np.load(tmp_path / "h" / "daily_sums.npz").files)


def test_exceedance_probabilities_must_match_the_forecast(reader, tmp_path):
    with pytest.raises(ForecastContractError):
        evaluate(WithExceedance(reader, shape=(3, 20, 8, 8)), reader, [CASE], "val", tmp_path / "o", provenance={},
                 deployed="t", writable_roots=[tmp_path])


def test_runs_without_probabilities_have_no_exceedance_block(reader, tmp_path):
    m = evaluate(Replay(reader), reader, [CASE], "val", tmp_path / "o", provenance={}, deployed="t",
                 writable_roots=[tmp_path])
    assert "exceedance" not in m["full"]


def test_groups_split_the_counts_without_changing_them(root_factory, tmp_path):
    """Scores by life-cycle stage (D-39): per-group daily counts that add up to the overall counts."""
    cases = ("202108011200", "202108021200", "202108031200")
    root = root_factory(tmp_path / "data", event_ids=cases, gain={cases[1]: 0.5})
    rd = EventReader(root, mask_cfg=MaskConfig(region_side=64))
    groups = {cases[0]: "growth", cases[1]: "decay", cases[2]: "growth"}
    m = evaluate(Replay(rd, scale=0.7), rd, list(cases), "val", tmp_path / "o", provenance={}, deployed="t",
                 writable_roots=[tmp_path], groups=groups)
    assert m["by_group"]["growth"]["n_cases"] == 2 and m["by_group"]["decay"]["n_cases"] == 1
    by = np.load(tmp_path / "o" / "daily_counts_by_group.npz")
    total = np.load(tmp_path / "o" / "daily_counts.npz")["counts"]
    np.testing.assert_array_equal(by["growth"] + by["decay"], total)
    meta = json.loads((tmp_path / "o" / "meta.json").read_text())
    assert len(meta["groups"]) == 64  # sha256 of the case -> group map, checked before pairing


def test_groups_must_cover_every_case(root_factory, tmp_path):
    cases = ("202108011200", "202108021200")
    rd = EventReader(root_factory(tmp_path / "data", event_ids=cases), mask_cfg=MaskConfig(region_side=64))
    with pytest.raises(KeyError):
        evaluate(Replay(rd), rd, list(cases), "val", tmp_path / "o", provenance={}, deployed="t",
                 writable_roots=[tmp_path], groups={cases[0]: "growth"})

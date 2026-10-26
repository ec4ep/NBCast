"""The harness scores an ensemble through its PMM and records the D-32 sums (TASKS M0-09)."""

from __future__ import annotations

import json

import numpy as np

from nhabe.data.masks import MaskConfig
from nhabe.data.reader import EventReader
from nhabe.eval.harness import evaluate

CASE = "202108011200"


class TwinReplay:
    """Two members, both equal to the truth: a perfect ensemble with no spread."""

    name, n_members = "twin", 2

    def __init__(self, reader):
        self.reader = reader

    def predict(self, x, *, event_id, seed):
        y = np.nan_to_num(self.reader.load(event_id).y).astype(np.float32)
        return np.stack([y, y])


def test_perfect_ensemble_scores(synthetic_root, tmp_path):
    reader = EventReader(synthetic_root, mask_cfg=MaskConfig(region_side=64))
    out = tmp_path / "out"
    m = evaluate(TwinReplay(reader), reader, [CASE], "val_indep", out, provenance={}, deployed="t",
                 writable_roots=[tmp_path])
    csi = np.array(m["scores"]["csi"], dtype=float)
    defined = ~np.isnan(csi)
    assert defined.any() and np.all(csi[defined] == 1.0)
    ens = m["ensemble"]
    assert ens["n_members"] == 2
    assert np.allclose(ens["crps_fair"], 0.0)
    np.testing.assert_array_equal(np.array(ens["member_mean_csi"], dtype=float)[defined], csi[defined])
    z = np.load(out / "daily_ensemble_sums.npz")
    assert {"crps_fair", "rank_hist", "spread_skill", "brier", "reliability", "member_counts"} <= set(z.files)
    assert json.loads((out / "metrics.json").read_text())["ensemble"]["n_members"] == 2


def test_deterministic_run_on_the_full_split_has_no_ensemble_block(synthetic_root, tmp_path):
    from nhabe.forecasters.persistence import Persistence

    reader = EventReader(synthetic_root, mask_cfg=MaskConfig(region_side=64))
    m = evaluate(Persistence(), reader, [CASE], "val", tmp_path / "p", provenance={}, deployed="t",
                 writable_roots=[tmp_path])
    assert "ensemble" not in m and not (tmp_path / "p" / "daily_ensemble_sums.npz").exists()


def test_full_split_scores_ensemble_through_pmm_only(synthetic_root, tmp_path):
    reader = EventReader(synthetic_root, mask_cfg=MaskConfig(region_side=64))
    m = evaluate(TwinReplay(reader), reader, [CASE], "val", tmp_path / "v", provenance={}, deployed="t",
                 writable_roots=[tmp_path])
    assert "ensemble" not in m and m["n_cases"] == 1


def test_deterministic_run_on_indep_gets_crps_as_mae(synthetic_root, tmp_path):
    """D-32: CRPS of a one-member forecast is its absolute error, so A (ensemble) and B (deterministic) can be
    paired on CRPS; the ensemble-only statistics (rank histogram, spread/skill) stay ensemble-only."""
    from nhabe.forecasters.persistence import Persistence

    reader = EventReader(synthetic_root, mask_cfg=MaskConfig(region_side=64))
    m = evaluate(Persistence(), reader, [CASE], "val_indep", tmp_path / "p", provenance={}, deployed="t",
                 writable_roots=[tmp_path])
    ev = reader.load(CASE)
    pred = np.repeat(np.nan_to_num(ev.x[-1:]), 20, axis=0)
    mae = [np.abs(pred[k] - ev.y[k])[ev.eval_mask[k]].mean() for k in range(20)]
    np.testing.assert_allclose(np.array(m["ensemble"]["crps_fair"], dtype=float), mae, rtol=1e-6)
    assert m["ensemble"]["n_members"] == 1 and "rank_hist" not in m["ensemble"]
    assert set(np.load(tmp_path / "p" / "daily_ensemble_sums.npz").files) == {"days", "crps_fair"}


def test_degenerate_cases_are_recorded(synthetic_root, tmp_path):
    from nhabe.forecasters.persistence import Persistence

    class Fallback(Persistence):
        degenerate = ["202108011200"]

    reader = EventReader(synthetic_root, mask_cfg=MaskConfig(region_side=64))
    evaluate(Fallback(), reader, [CASE], "val", tmp_path / "f", provenance={}, deployed="t", writable_roots=[tmp_path])
    assert json.loads((tmp_path / "f" / "meta.json").read_text())["degenerate_cases"] == ["202108011200"]


def test_ensemble_exceedance_and_member_spectrum_on_every_split(synthetic_root, tmp_path):
    """SPEC §5.2: Brier/reliability of the member fractions on the full split (not only *_indep); on *_indep also
    the spectrum of member 1, since the PMM itself smooths."""
    reader = EventReader(synthetic_root, mask_cfg=MaskConfig(region_side=64))
    m = evaluate(TwinReplay(reader), reader, [CASE], "val", tmp_path / "v", provenance={}, deployed="t",
                 writable_roots=[tmp_path])
    assert m["full"]["exceedance"]["thresholds_mm_h"] == [5.0, 10.0, 20.0]
    np.testing.assert_allclose(np.array(m["full"]["exceedance"]["brier"], dtype=float), 0.0)
    m = evaluate(TwinReplay(reader), reader, [CASE], "val_indep", tmp_path / "i", provenance={}, deployed="t",
                 writable_roots=[tmp_path])
    assert "rapsd_member1_ratio" in m["full"]

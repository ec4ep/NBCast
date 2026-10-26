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


def test_deterministic_run_has_no_ensemble_block(synthetic_root, tmp_path):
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

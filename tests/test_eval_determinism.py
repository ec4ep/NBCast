"""CONSTRAINTS C5: the same configuration scores to byte-identical metrics, whatever the case order or global RNG."""

from __future__ import annotations

import numpy as np

from nhabe.data.masks import MaskConfig
from nhabe.data.reader import EventReader
from nhabe.eval.harness import evaluate

CASES = ["202108011200", "202108021200"]  # two val days


class Noisy:
    """A forecaster whose output depends on the case seed only (like the generative models)."""

    name, n_members = "noisy", 1

    def predict(self, x, *, event_id, seed):
        rng = np.random.default_rng(seed)
        return rng.gamma(0.5, 8.0, (1, 20, *x.shape[-2:])).astype(np.float32)


def run(root, out, cases):
    reader = EventReader(root, mask_cfg=MaskConfig(region_side=64))
    return evaluate(Noisy(), reader, cases, "val", out, provenance={"split_manifest": "m", "clutter": "c"},
                    deployed="test", writable_roots=[out.parent])


def test_metrics_identical_across_case_order_and_global_seed(root_factory, tmp_path):
    root = root_factory(tmp_path / "data", event_ids=tuple(CASES))
    np.random.seed(1)
    run(root, tmp_path / "out" / "a", CASES)
    np.random.seed(2)
    run(root, tmp_path / "out" / "b", CASES[::-1])
    a = (tmp_path / "out" / "a" / "metrics.json").read_bytes()
    b = (tmp_path / "out" / "b" / "metrics.json").read_bytes()
    assert a == b
    za = np.load(tmp_path / "out" / "a" / "daily_counts.npz")
    zb = np.load(tmp_path / "out" / "b" / "daily_counts.npz")
    np.testing.assert_array_equal(za["counts"], zb["counts"])
    assert za["counts"].dtype == np.int64

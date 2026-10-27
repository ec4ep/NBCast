"""Scoring with workers gives the same files as sequential scoring (speed only, C5), in both modes:
a CPU forecaster copied into the workers (chunk mode) and an in-process ensemble with metrics in workers (pipeline)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from nhabe.data.masks import MaskConfig
from nhabe.data.reader import EventReader
from nhabe.eval.harness import evaluate
from nhabe.eval.spatial import fss_sums
from nhabe.forecasters.persistence import Persistence

CASES = ["202108011200", "202108011230", "202108011300", "202108021200", "202108021230"]


class NoisyEnsemble:
    """Two members: the last input moved and scaled by case-seeded noise; not CPU-parallel (stays in-process)."""

    name, n_members = "noisy_ens", 2

    def predict(self, x, *, event_id, seed):
        rng = np.random.default_rng(seed)
        base = np.nan_to_num(x[-1])
        out = [np.roll(base * rng.uniform(0.5, 2.0), shift=(i + 1) * 3, axis=-1) + rng.gamma(0.3, 4.0, base.shape)
               for i in range(self.n_members)]
        return np.repeat(np.stack(out)[:, None], 20, axis=1).astype(np.float32)


@pytest.fixture
def reader(tmp_path, root_factory):
    root = root_factory(tmp_path / "data", tuple(CASES), size=64)
    return EventReader(root, mask_cfg=MaskConfig(region_side=48))


def _outputs(out):
    files = {p.name: p for p in out.iterdir()}
    meta = json.loads(files.pop("meta.json").read_text())
    meta.pop("finished_utc"), meta.pop("workers")
    arrays = {}
    for name, p in files.items():
        if p.suffix == ".npz":
            with np.load(p) as z:
                arrays[name] = {k: z[k] for k in z.files}
    return files["metrics.json"].read_text(), meta, arrays


@pytest.mark.parametrize("make", [Persistence, NoisyEnsemble], ids=["chunk", "pipeline"])
@pytest.mark.parametrize("split", ["val", "val_indep"])
def test_workers_change_nothing(reader, tmp_path, make, split):
    runs = {}
    for w in (1, 3):
        out = tmp_path / f"w{w}"
        evaluate(make(), reader, CASES, split, out, provenance={}, deployed="t", workers=w,
                 writable_roots=[tmp_path], test_log=tmp_path / "log")
        runs[w] = _outputs(out)
        assert json.loads((out / "meta.json").read_text())["workers"] == w
    (m1, meta1, a1), (m3, meta3, a3) = runs[1], runs[3]
    assert m1 == m3 and meta1 == meta3 and a1.keys() == a3.keys()
    for name in a1:
        assert a1[name].keys() == a3[name].keys()
        for k in a1[name]:
            assert np.array_equal(a1[name][k], a3[name][k]), (name, k)


def _fss_reference(pred, obs, mask, thresholds, scales):
    """The integral-image FSS before the 26/10 speed-up, kept as the exactness reference."""
    out = np.zeros((pred.shape[0], len(thresholds), len(scales), 3))
    r = max(scales) // 2
    h, w = pred.shape[-2:]
    for t, thr in enumerate(thresholds):
        bf, bo = (pred >= thr) & mask, (obs >= thr) & mask
        for s_i, s in enumerate(scales):
            counts = []
            for b in (bf, bo):
                ii = np.zeros((b.shape[0], h + 2 * r + 1, w + 2 * r + 1), np.int64)
                ii[:, r + 1:r + 1 + h, r + 1:r + 1 + w] = b
                ii = ii.cumsum(1).cumsum(2)
                lo, hi = r - s // 2, r + s // 2 + 1
                counts.append(ii[:, hi:hi + h, hi:hi + w] - ii[:, lo:lo + h, hi:hi + w]
                              - ii[:, hi:hi + h, lo:lo + w] + ii[:, lo:lo + h, lo:lo + w])
            cf, co = counts
            out[:, t, s_i] = np.stack([((cf - co) ** 2 * mask).sum((1, 2)), (cf ** 2 * mask).sum((1, 2)),
                                       (co ** 2 * mask).sum((1, 2))], -1) / s ** 4
    return out


def test_fss_matches_the_reference_exactly():
    rng = np.random.default_rng(3)
    pred = rng.gamma(0.4, 6.0, (5, 70, 60)).astype(np.float32)
    obs = rng.gamma(0.4, 6.0, (5, 70, 60)).astype(np.float32)
    mask = rng.random((5, 70, 60)) > 0.2
    thresholds, scales = (1.0, 5.0, 10.0, 50.0), (1, 5, 9, 17)
    assert np.array_equal(fss_sums(pred, obs, mask, thresholds, scales),
                          _fss_reference(pred, obs, mask, thresholds, scales))
    assert np.array_equal(fss_sums(pred, obs, mask, thresholds, (1,)),
                          _fss_reference(pred, obs, mask, thresholds, (1,)))

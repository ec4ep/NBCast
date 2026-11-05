"""Exceedance probabilities recalibrated with the local climatology (D-61)."""

from __future__ import annotations

import numpy as np

from nhabe.eval.probblend import day_folds, dump, evaluate, fit_logistic, sigmoid
from nhabe.models.context import HourlyClimatology

THR = (5.0, 10.0, 20.0)


def test_logistic_fit_recovers_known_coefficients():
    rng = np.random.default_rng(0)
    feats = np.column_stack([rng.normal(size=20000), rng.normal(size=20000), np.ones(20000)])
    o = rng.random(20000) < sigmoid(feats @ np.array([1.5, -0.7, 0.3]))
    np.testing.assert_allclose(fit_logistic(feats, o), [1.5, -0.7, 0.3], atol=0.08)


def test_day_folds_are_contiguous_blocks_that_cover_every_day_once():
    days = np.array([5, 1, 3, 3, 9, 7, 1, 2, 8, 6, 4, 10])
    folds = day_folds(days, k=5)
    assert len(folds) == 5 and np.all(np.sum(folds, axis=0) == 1)
    for f in folds:
        d = np.unique(days[f])
        assert np.array_equal(d, np.arange(d.min(), d.max() + 1))  # contiguous calendar block


class Fake:
    """A forecaster whose exceedance head says 0.1 everywhere at every threshold."""

    n_members, name, exceedance_thresholds = 1, "fake", THR

    def predict(self, x, *, event_id, seed):
        self.exceedance_probs = np.full((3, 20, *x.shape[-2:]), 0.1, np.float32)
        return np.zeros((1, 20, *x.shape[-2:]), np.float32)


def test_dump_samples_head_climatology_and_truth_at_the_same_scored_pixels(synthetic_root):
    from nhabe.data.masks import MaskConfig
    from nhabe.data.reader import EventReader

    reader = EventReader(synthetic_root, mask_cfg=MaskConfig(region_side=64))
    hours = np.arange(24, dtype=np.float32)[:, None, None] * np.ones((24, 64, 64), np.float32)
    clims = [HourlyClimatology(hours / 100 * (k + 1)) for k in range(3)]
    d = dump(Fake(), reader, ["202108011200"], clims, n_px=50, seed=0, leads=(7, 18))
    assert set(np.unique(d["lead"])) == {7, 18} and len(d["y"]) == 100
    np.testing.assert_allclose(d["p"], 0.1, rtol=1e-3)
    # t0 = 12:00 + 80 min UTC = 20:20 local; lead 7 = +70 min -> 21:30 -> 0.215 at the first threshold
    first = d["lead"] == 7
    np.testing.assert_allclose(d["q"][first, 0], 0.215, rtol=1e-3)
    np.testing.assert_allclose(d["q"][first, 2], 3 * 0.215, rtol=1e-3)
    assert np.isfinite(d["y"]).all() and (d["y"] > 0).all()  # only scored pixels (the synthetic rain is >= 1)


def test_evaluate_reports_out_of_fold_brier_against_the_head_and_the_climatology():
    rng = np.random.default_rng(1)
    n = 30000
    day = rng.integers(0, 60, n)
    q = rng.uniform(0.01, 0.3, (n, 3))
    o = rng.random(n) < q[:, 1]  # the climatology is the truth's probability at 10 mm/h
    y = np.where(o, 15.0, 0.0)
    p = np.full((n, 3), 0.1)  # an uninformative head
    res = evaluate({"p": p, "q": q, "y": y, "lead": np.full(n, 7), "day": day}, THR, reps=200)
    r10 = res["thresholds"]["10"]
    assert r10["brier_blend"] < r10["brier_head"] and r10["rel_change"]["high"] < 0
    assert set(r10["coef"]["7"]) == {"a_head", "b_clim", "c"}

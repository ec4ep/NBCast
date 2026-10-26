"""CONSTRAINTS C8: our counts against pysteps as an external referee.

pysteps' det_cat_fct uses '>' (we use '>='), so it is called at thr - 1e-6 on float64 arrays:
in float32, 50 - 1e-6 rounds back to 50 and the referee would silently fall back to '>'.
"""

from __future__ import annotations

import numpy as np
import pysteps.verification.detcatscores as pysteps_detcat

from nhabe.eval.contingency import contingency
from nhabe.eval.protocol import N_LEADS, THRESHOLDS


def grid_values(rng: np.random.Generator, n: int) -> np.ndarray:
    """Rain on the 0.1 mm/h grid of the PNG codec, with every threshold present exactly."""
    v = np.round(rng.gamma(0.4, 12.0, n), 1)
    v[: len(THRESHOLDS)] = THRESHOLDS
    return v


def test_contingency_matches_pysteps_raw_counts():
    rng = np.random.default_rng(1)
    n = 4000
    obs = grid_values(rng, n)
    pred = grid_values(rng, n)
    pred[len(THRESHOLDS): 2 * len(THRESHOLDS)] = THRESHOLDS  # thresholds on the forecast side too
    ours = contingency(np.tile(pred.astype(np.float32), (N_LEADS, 1, 1)),
                       np.tile(obs.astype(np.float32), (N_LEADS, 1, 1)),
                       np.ones((N_LEADS, 1, n), bool))
    for k, thr in enumerate(THRESHOLDS):
        table = pysteps_detcat.det_cat_fct_init(thr - 1e-6)
        pysteps_detcat.det_cat_fct_accum(table, pred.astype(np.float64), obs.astype(np.float64))
        ref = [table["hits"], table["misses"], table["false_alarms"], table["correct_negatives"]]
        assert ours[0, k].tolist() == ref, f"threshold {thr}"


def test_float32_referee_would_be_wrong_at_50():
    """Documents why the referee runs in float64."""
    assert np.float32(50.0 - 1e-6) == np.float32(50.0)

"""CONSTRAINTS C2: the harness scores persistence exactly like a naive count, and replays of the truth
score perfectly — so a lead shift or a mask slip inside the harness cannot go unnoticed."""

from __future__ import annotations

import numpy as np

from nhabe.data.masks import MaskConfig
from nhabe.data.reader import EventReader
from nhabe.eval.contingency import calendar_days, scores
from nhabe.eval.harness import score_cases
from nhabe.eval.protocol import THRESHOLDS
from nhabe.forecasters.persistence import Persistence

CASE = "202108011200"  # t0 = 2021-08-01 13:20 UTC, a val day


def reader_for(root) -> EventReader:
    return EventReader(root, mask_cfg=MaskConfig(region_side=64))  # the synthetic grid is 64²


class Replay:
    """Returns the truth, optionally shifted by one lead: a stand-in for a perfect (or broken) model."""

    n_members = 1

    def __init__(self, reader: EventReader, shift: int = 0):
        self.reader, self.shift, self.name = reader, shift, f"replay{shift}"

    def predict(self, x, *, event_id, seed):
        y = np.nan_to_num(self.reader.load(event_id).y)
        if self.shift:
            y = np.concatenate([y[:1], y[:-1]])
        return y[None].astype(np.float32)


def test_persistence_matches_naive_loop(synthetic_root):
    reader = reader_for(synthetic_root)
    got = score_cases(Persistence(), reader, [CASE], calendar_days("val")).total()

    ev = reader.load(CASE)
    last = ev.x[-1]
    want = np.zeros_like(got)
    for lead in range(20):
        for i in range(ev.y.shape[1]):
            for j in range(ev.y.shape[2]):
                if not ev.eval_mask[lead, i, j]:
                    continue
                p = 0.0 if np.isnan(last[i, j]) else float(last[i, j])
                o = float(ev.y[lead, i, j])
                for k, thr in enumerate(THRESHOLDS):
                    # index 2·(forecast event) + (observed event) -> R, M, F, H
                    want[lead, k, [3, 1, 2, 0][2 * (p >= thr) + (o >= thr)]] += 1
    np.testing.assert_array_equal(got, want)


def test_truth_replay_scores_one(synthetic_root):
    reader = reader_for(synthetic_root)
    total = score_cases(Replay(reader), reader, [CASE], calendar_days("val")).total()
    assert total[..., 1].sum() == 0 and total[..., 2].sum() == 0  # no miss, no false alarm anywhere
    s = scores(total)
    defined = ~np.isnan(s["csi"])  # CSI is 0/0 where no event was observed or forecast
    assert defined.sum() > 0 and np.all(s["csi"][defined] == 1.0)


def test_replay_shifted_one_lead_fails(synthetic_root):
    reader = reader_for(synthetic_root)
    total = score_cases(Replay(reader, shift=1), reader, [CASE], calendar_days("val")).total()
    k20 = THRESHOLDS.index(20.0)
    assert total[:, k20, 1].sum() + total[:, k20, 2].sum() > 0

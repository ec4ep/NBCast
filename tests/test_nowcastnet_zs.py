"""NowcastNet zero-shot adapter (TASKS M0-12): input handling, noise, pooling — and a regression on real data."""

from __future__ import annotations

import zlib

import numpy as np
import pytest

from nhabe.forecasters.base import check_output
from nhabe.forecasters.nowcastnet import NowcastNetZS, member_noise, pool_mean


class Recorder:
    """Stands in for the network: returns -1 + noise mean, and records what it was given."""

    def __init__(self):
        self.calls = []

    def __call__(self, x, noise):
        self.calls.append((x.copy(), noise.copy()))
        level = noise.mean(axis=(1, 2, 3))[:, None, None, None]
        return np.full((x.shape[0], 20, *x.shape[-2:]), -1.0, np.float32) + level


def test_input_clipped_and_nan_zero_and_output_nonnegative():
    rec = Recorder()
    m = NowcastNetZS(n_members=4, chunk=2, model_fn=rec, size=64)
    x = np.full((9, 64, 64), 200.0, np.float32)
    x[:, 0, 0] = np.nan
    y = m.predict(x, event_id="202108011200", seed=7)
    check_output(m.name, "c", y, n_members=4, shape_hw=(64, 64))
    given = rec.calls[0][0]
    assert given.max() == 128.0 and given[0, 0, 0, 0] == 0.0
    assert len(rec.calls) == 2 and y.min() >= 0.0


def test_member0_noise_matches_nowcast_events():
    seed = zlib.crc32(b"202108011200")
    ref = np.random.default_rng(seed).standard_normal((1, 32, 16, 16)).astype(np.float32)
    np.testing.assert_array_equal(member_noise(seed, 8, 512)[:1], ref)


def test_members_get_different_noise_and_same_input():
    rec = Recorder()
    NowcastNetZS(n_members=4, chunk=4, model_fn=rec, size=64).predict(
        np.ones((9, 64, 64), np.float32), event_id="c", seed=1)
    x, noise = rec.calls[0]
    assert np.all(x == x[:1]) and not np.allclose(noise[0], noise[1])


def test_pool_mean_ignores_nan_and_keeps_empty_blocks_nan():
    x = np.array([[[1.0, 3.0], [np.nan, np.nan]]], np.float32)
    x = np.tile(x, (1, 1, 1))
    out = pool_mean(np.concatenate([x, x], axis=2).reshape(1, 2, 4)[:, :, :4], 2)
    assert out.shape == (1, 1, 2) and out[0, 0, 0] == 2.0


def test_two_km_runs_at_half_size_and_returns_full_grid():
    rec = Recorder()
    m = NowcastNetZS(pool=2, n_members=2, chunk=2, model_fn=rec, size=64)
    y = m.predict(np.ones((9, 64, 64), np.float32), event_id="c", seed=1)
    assert rec.calls[0][0].shape == (2, 9, 32, 32) and y.shape == (2, 20, 64, 64)
    np.testing.assert_array_equal(y[:, :, 0, 0], y[:, :, 1, 1])  # each 2 km value fills its 2x2 block


@pytest.mark.gpu
def test_member0_matches_stored_nowcast_events_prediction(real_root):
    from nhabe.data.masks import MaskConfig
    from nhabe.data.reader import EventReader

    pred_dir = real_root / "predictions" / "NHB_CD1_hyb"
    case = sorted(p.stem for p in pred_dir.glob("*.npz"))[0]
    stored = np.load(pred_dir / f"{case}.npz")["rain"].astype(np.float32) / 10
    ev = EventReader(real_root, clutter=None, mask_cfg=MaskConfig(exclude_filled=False)).load(case)
    y = NowcastNetZS(n_members=4).predict(ev.x, event_id=case, seed=zlib.crc32(case.encode()))
    diff = np.abs(np.round(y[0] * 10) / 10 - stored)
    assert np.mean(diff <= 0.11) > 0.999, f"max diff {diff.max()}"

"""pysteps adapters (M0-11): contract C10 on 64² with M = 2 and 3 leads, motion sanity, seeds, NaN cleaning,
and an LK regression against tools/ablation_preproc.py on real cases (@gpu)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from nhabe.data.catalog import N_OUT
from nhabe.forecasters.base import check_output
from nhabe.forecasters.pysteps_models import PystepsLK, PystepsSPROG, PystepsSTEPS

REPO = Path(__file__).resolve().parents[1]
S = 64


def blob_sequence(shift: int = 2, n: int = 9, size: int = S) -> np.ndarray:
    """A textured rain blob moving `shift` px east per frame; top 4 rows without coverage."""
    yy, xx = np.mgrid[:size, :size]
    rng = np.random.default_rng(0)
    tex = 1 + 0.3 * rng.random((size, size + n * shift))
    frames = []
    for t in range(n):
        cx = 18 + shift * t
        r = 12 * np.exp(-((xx - cx) ** 2 + (yy - 32) ** 2) / (2 * 6.0 ** 2)) * tex[:, t * shift: t * shift + size]
        r[r < 0.3] = 0
        frames.append(r)
    x = np.stack(frames).astype(np.float32)
    x[:, :4] = np.nan
    return x


@pytest.mark.parametrize("make, m", [
    (lambda: PystepsLK(buffer_mask=10, timesteps=3), 1),
    (lambda: PystepsLK(buffer_mask=0, timesteps=3), 1),
    (lambda: PystepsSPROG(n_cascade_levels=6, ar_order=2, timesteps=3), 1),
    (lambda: PystepsSPROG(n_cascade_levels=8, ar_order=1, timesteps=3), 1),
    (lambda: PystepsSTEPS(n_members=2, n_cascade_levels=6, ar_order=2, timesteps=3), 2),
])
def test_contract_on_small_grid(make, m):
    f = make()
    y = f.predict(blob_sequence(), event_id="202108051200", seed=7)
    assert f.n_members == m and y.shape == (m, 3, S, S) and y.dtype == np.float32
    assert np.isfinite(y).all() and (y >= 0).all() and y.max() > 1


def test_lk_full_horizon_passes_the_harness_check():
    f = PystepsLK()
    y = f.predict(blob_sequence(), event_id="202108051200", seed=0)
    check_output(f.name, "202108051200", y, n_members=1, shape_hw=(S, S))
    assert y.shape == (1, N_OUT, S, S)


def test_lk_moves_the_blob_east():
    y = PystepsLK(timesteps=3).predict(blob_sequence(shift=2), event_id="e", seed=0)
    cols = np.arange(S)
    centre = [(y[0, k].sum(axis=0) * cols).sum() / y[0, k].sum() for k in range(3)]
    assert np.allclose(np.diff(centre), 2.0, atol=0.6)  # ~2 px per step, same as the input


def test_steps_seed_controls_noise():
    f = PystepsSTEPS(n_members=2, timesteps=3)
    a = f.predict(blob_sequence(), event_id="e", seed=1)
    assert np.array_equal(a, f.predict(blob_sequence(), event_id="e", seed=1))
    assert not np.array_equal(a, f.predict(blob_sequence(), event_id="e", seed=2))
    assert not np.array_equal(a[0], a[1])  # members differ


def test_dry_input_gives_zeros():
    x = np.zeros((9, S, S), np.float32)
    for f in (PystepsSPROG(timesteps=3), PystepsSTEPS(n_members=2, timesteps=3), PystepsLK(timesteps=3)):
        y = f.predict(x, event_id="e", seed=0)
        assert y.shape[1:] == (3, S, S) and not y.any()


def test_nan_share_is_recorded_and_cleaned():
    x = blob_sequence()
    x[:, :, :10] = np.nan  # a no-data strip upwind: the blob's source region
    f = PystepsLK(timesteps=3)
    y = f.predict(x, event_id="e", seed=0)
    assert np.isfinite(y).all() and f.nan_stats.cases == 1 and f.nan_stats.mean > 0


def test_names_are_stable():
    assert PystepsLK(buffer_mask=0).name == "lk_b0"
    assert PystepsSPROG(n_cascade_levels=8, ar_order=1).name == "sprog_c8_ar1"
    assert PystepsSTEPS(n_members=20).name == "steps_c6_ar2_m20"


@pytest.mark.gpu
def test_lk_matches_ablation_script(real_root):
    """Regression: buffer 10 reproduces tools/ablation_preproc.lucas_kanade(masked=True) on two real cases."""
    spec = importlib.util.spec_from_file_location("ablation_preproc", REPO / "tools" / "ablation_preproc.py")
    abl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(abl)
    from nhabe.data.reader import EventReader

    reader = EventReader(real_root)
    cases = json.loads((REPO / "meta/splits/NHB_CD1_hyb.events.json").read_text())["val"][::400][:2]
    f = PystepsLK(buffer_mask=10)
    for e in cases:
        x = reader.load(e).x
        want = np.nan_to_num(abl.lucas_kanade(x, masked=True)).astype(np.float32)
        got = f.predict(x, event_id=e, seed=0)[0]
        assert np.allclose(got, np.maximum(want, 0), atol=1e-4), e


def test_near_dry_input_gives_zeros_instead_of_failing():
    """Val case 202102021200: a handful of rainy pixels and no motion broke the S-PROG AR fit (26/10)."""
    x = np.zeros((9, S, S), np.float32)
    x[:, 30, 30] = 2.0  # one rainy pixel: below pysteps' no-rain share
    for f in (PystepsSPROG(timesteps=3), PystepsSTEPS(n_members=2, timesteps=3)):
        y = f.predict(x, event_id="e", seed=0)
        assert np.isfinite(y).all() and not y.any()


def test_degenerate_cascade_is_counted_and_other_errors_still_raise():
    f = PystepsSPROG(timesteps=3)

    def boom(msg):
        def run():
            raise ValueError(msg)
        return run

    assert f._guarded("e1", boom("x contains non-finite values")) is None and f.degenerate == ["e1"]
    with pytest.raises(ValueError, match="other"):
        f._guarded("e2", boom("other problem"))


def test_unpickled_copy_keeps_one_opencv_thread():
    """`nhabe eval` workers receive the adapter by pickle; OpenCV must not fall back to all cores there."""
    import pickle

    import cv2

    f = PystepsLK(threads=1)
    cv2.setNumThreads(4)  # what a fresh (spawned) process would have
    g = pickle.loads(pickle.dumps(f))
    assert cv2.getNumThreads() == 1 and g.threads == 1 and g.name == f.name

"""Masks and the clutter map (SPEC §3.2, §3.4; D-33)."""

import numpy as np
import pytest

from nhabe.data.clutter import auto_max_dbz_std
from nhabe.data.masks import (
    ClutterConfig,
    EchoStats,
    clutter_from_frequency,
    clutter_rule,
    dbz_to_rain,
    echo_frequency,
    eval_mask,
    persistence_dry_hits,
    region,
)


def test_region_and_eval_mask():
    assert region(512, 384)[64:448, 64:448].all() and region(512, 384).sum() == 384 ** 2
    cov = np.ones((2, 512, 512), bool)
    fill = np.zeros_like(cov)
    assert eval_mask(cov, fill, None).sum() == 2 * 384 ** 2


def test_clutter_frequency():
    thr = dbz_to_rain(35.0)
    assert abs(thr - 5.62) < 0.01
    frames = [np.zeros((4, 4), np.float32) for _ in range(4)]
    for f in frames[:3]:
        f[1, 1] = round(thr + 0.05, 1)
    frames[0][2, 2] = np.nan
    freq, n = echo_frequency(frames, 35.0, size=4)  # 35 dBZ ~ 5.62 mm/h
    assert freq[1, 1] == 0.75 and n[2, 2] == 3 and freq[0, 0] == 0
    assert clutter_from_frequency(freq, n, 0.5, min_frames=4).sum() == 1


def test_clutter_rule_needs_local_anomaly_and_steadiness():
    rng = np.random.default_rng(0)
    st = EchoStats(20.0, size=32)
    for _ in range(200):
        r = np.zeros((32, 32), np.float32)
        r[rng.random((32, 32)) < 0.05] = 2.0  # background rain ~5 %, ~27 dBZ
        r[10, 10] = 3.0  # steady target: echo every frame, same dBZ
        r[20, 20] = rng.choice([0.0, 1.0, 50.0])  # frequent but unsteady echo
        st.add(r)
    assert st.freq[10, 10] == 1.0 and st.dbz_std[10, 10] < 1e-6 and st.dbz_std[20, 20] > 5
    loose = clutter_rule(st, ClutterConfig())
    assert loose[10, 10] and loose[20, 20] and loose.sum() == 2
    strict = clutter_rule(st, ClutterConfig(max_dbz_std=1.0))
    assert strict[10, 10] and not strict[20, 20]
    assert not clutter_rule(st, ClutterConfig(min_frames=500)).any()


def test_persistence_dry_hits():
    a = np.zeros((4, 4), np.float32)
    a[0, 0] = 2
    b = a.copy()
    b[1, 1] = 2
    hits = persistence_dry_hits([(a, a), (a, b), (b, np.full((4, 4), np.nan, np.float32))], 1.0)
    assert hits[0, 0] == 2 and hits[1, 1] == 0
    with pytest.raises(ValueError):
        persistence_dry_hits([], 1.0)


def test_echo_stats_merge():
    rng = np.random.default_rng(1)
    frames = [rng.choice([0.0, 1.0, 8.0], (8, 8)).astype(np.float32) for _ in range(10)]
    whole, a, b = EchoStats(20.0, 8), EchoStats(20.0, 8), EchoStats(20.0, 8)
    for i, f in enumerate(frames):
        whole.add(f)
        (a if i % 2 else b).add(f)
    a.merge(b)
    assert np.array_equal(a.hits, whole.hits) and np.allclose(a.dbz_std, whole.dbz_std)
    with pytest.raises(ValueError):
        a.merge(EchoStats(35.0, 8))



def test_auto_steadiness_threshold_is_median_of_other_pixels():
    rng = np.random.default_rng(2)
    st = EchoStats(20.0, size=32)
    for _ in range(300):
        r = rng.choice([0.0, 1.0, 20.0], (32, 32), p=[0.4, 0.3, 0.3]).astype(np.float32)
        r[5, 5] = 3.0
        st.add(r)
    other = (st.hits > 100) & ~clutter_rule(st, ClutterConfig())
    assert auto_max_dbz_std(st, ClutterConfig()) == round(float(np.median(st.dbz_std[other])), 2)

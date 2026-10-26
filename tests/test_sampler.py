"""DGMR-style importance sampling weights (SPEC §3.5)."""

import numpy as np
import pytest

from nhabe.data import EventReader, TestSplitError
from nhabe.data.sampler import (
    SamplerConfig,
    WeightedCrops,
    block_sums,
    compute_weights,
    load_weights,
    save_weights,
    window_weights,
)

E = "202108011200"
SMALL = SamplerConfig(crop=32, stride=8)  # 64² synthetic grid -> 5 x 5 origins


def test_weight_formula_matches_brute_force():
    rng = np.random.default_rng(0)
    frames = rng.gamma(0.3, 4, (29, 64, 64)).astype(np.float32)
    frames[:, :5] = np.nan  # masked pixels count 0
    q = window_weights(np.stack([block_sums(f, SMALL) for f in frames]), SMALL)
    assert q.shape == (5, 5)
    g = -np.expm1(-np.nan_to_num(frames))
    for i, j in [(0, 0), (2, 3), (4, 4)]:
        crop = g[:, i * 8:i * 8 + 32, j * 8:j * 8 + 32].sum()
        assert np.isclose(q[i, j], 2e-4 + 0.1 / (29 * 32 ** 2) * crop)


def test_dry_and_saturated_bounds():
    dry = window_weights(np.zeros((29, 16, 16)))
    assert np.allclose(dry, 2e-4) and dry.shape == (9, 9)  # default 256 crop on 512 with stride 32
    wet = window_weights(np.stack([block_sums(np.full((512, 512), 1e4, np.float32))] * 29))
    assert np.allclose(wet, 2e-4 + 0.1)


def test_compute_save_load_and_dataset(synthetic_root, tmp_path):
    reader = EventReader(synthetic_root)
    q = compute_weights(reader, [E], "train", SMALL)
    assert q.shape == (1, 5, 5) and (q > 2e-4).all()
    save_weights(tmp_path, [E], q, SMALL, {"split": "train"})
    ids, q2, cfg = load_weights(tmp_path)
    assert ids == [E] and np.array_equal(q, q2) and cfg == SMALL
    ds = WeightedCrops(reader, ids, q2, "train", cfg=cfg, seed=0)
    assert len(ds) == 25 and ds.sample_weights.shape == (25,)
    item = ds[24]  # last origin (32, 32): the random shift is clipped inside the grid
    assert item["x"].shape == (9, 32, 32) and tuple(item["origin"]) == (32, 32) and item["mask"].dtype == bool
    assert np.array_equal(ds[3]["x"], ds[3]["x"])


def test_sampler_refuses_test(synthetic_root):
    reader = EventReader(synthetic_root)
    with pytest.raises(TestSplitError):
        compute_weights(reader, [E], "test", SMALL)
    with pytest.raises(TestSplitError):
        WeightedCrops(reader, [E], np.ones((1, 5, 5)), "test", cfg=SMALL)
    with pytest.raises(ValueError):
        WeightedCrops(reader, [E, E], np.ones((1, 5, 5)), "train", cfg=SMALL)


def test_parallel_matches_serial(synthetic_root):
    reader = EventReader(synthetic_root)
    assert np.array_equal(compute_weights(reader, [E], "train", SMALL, workers=2),
                          compute_weights(reader, [E], "train", SMALL, workers=1))


def test_select_days_is_nested_and_restrict_keeps_rows():
    from nhabe.data.sampler import restrict, select_days

    ids = [f"202108{d:02d}{h:02d}00" for d in range(5, 25) for h in (0, 6, 12)]
    quarter, half = select_days(ids, 0.25), select_days(ids, 0.5)
    assert len({e[:8] for e in quarter}) == 5 and set(quarter) <= set(half)
    assert select_days(ids, 0.25) == quarter  # fixed seed
    q = np.arange(len(ids) * 4, dtype=np.float32).reshape(len(ids), 2, 2)
    sub_ids, sub_q = restrict(ids, q, quarter)
    assert sub_ids == sorted(quarter) and np.array_equal(sub_q[0], q[ids.index(sub_ids[0])])
    with pytest.raises(KeyError):
        restrict(ids, q, ["209901010000"])
    with pytest.raises(ValueError):
        select_days(ids, 0)

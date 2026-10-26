"""Event reader, masks and training crops on a synthetic radar_prep root."""

import numpy as np
import pytest

from nhabe.data import EventReader, MaskConfig, TrainCrops

E = "202108011200"


def test_reader_values_and_masks(synthetic_root):
    ev = EventReader(synthetic_root, mask_cfg=MaskConfig(region_side=64)).load(E)
    assert ev.x.shape == (9, 64, 64) and ev.y.shape == (20, 64, 64) and ev.x.dtype == np.float32
    assert np.isnan(ev.x[:, :4]).all() and np.allclose(ev.x[3, 4:], 4.0)
    assert np.allclose(ev.y[0, 4:], 10.0)  # frame 9 holds 1 + 9 mm/h
    assert not ev.loss_mask[:, :4].any()  # no coverage
    assert not ev.loss_mask[:, 4:, :8].any()  # cmax-filled sector is excluded
    assert ev.loss_mask[:, 4:, 8:].all()
    assert np.array_equal(ev.eval_mask, ev.loss_mask)
    assert ev.loss_mask.dtype == bool and ev.eval_mask.dtype == bool  # uint8 masks would fancy-index silently


def test_filled_kept_when_not_excluded(synthetic_root):
    ev = EventReader(synthetic_root, mask_cfg=MaskConfig(exclude_filled=False)).load(E)
    assert ev.loss_mask[:, 4:, :8].all()


def test_clutter_is_nan_everywhere_and_outside_masks(synthetic_root):
    clutter = np.zeros((64, 64), bool)
    clutter[30, 30] = True
    ev = EventReader(synthetic_root, clutter=clutter).load(E)
    assert np.isnan(ev.x[:, 30, 30]).all() and np.isnan(ev.y[:, 30, 30]).all()
    assert not ev.loss_mask[:, 30, 30].any()


def test_missing_slot_is_an_error(synthetic_root):
    with pytest.raises(KeyError):
        EventReader(synthetic_root).load("202108011210")


def test_train_crops_are_reproducible(synthetic_root):
    ds = TrainCrops(EventReader(synthetic_root), [E], "train", crop=32, seed=1)
    a, b = ds[0], ds[0]
    assert a["x"].shape == (9, 32, 32) and a["mask"].shape == (20, 32, 32) and a["mask"].dtype == bool
    assert np.array_equal(a["x"], b["x"]) and not np.isnan(a["x"]).any()
    masks = set()
    for epoch in range(20):  # the crop moves between epochs: top 4 uncovered rows enter/leave the window
        ds.set_epoch(epoch)
        masks.add(int(ds[0]["mask"].sum()))
    assert len(masks) > 1


def test_missing_ppi_frame_is_an_error(synthetic_root):
    import csv

    p = synthetic_root / "index" / "NHB_CD1_ppi.csv"
    rows = list(csv.DictReader(open(p)))
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows[:-1])
    with pytest.raises(KeyError, match="without a PPI"):
        EventReader(synthetic_root).load(E)

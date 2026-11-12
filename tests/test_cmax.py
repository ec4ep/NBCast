"""B4-cmax (D-62): column-maximum frames as a per-pixel FiLM input of B4."""

from __future__ import annotations

import csv

import numpy as np
import pytest
import torch

from nhabe.data.catalog import N_IN, EventWindow
from nhabe.data.cmax import CMAX_STREAM, N_CMAX, CmaxCrops, CmaxReader
from nhabe.data.codec import T, encode_png
from nhabe.models.model_b import ModelB
from nhabe.train.api import TrainConfig

SMALL = {"hid_s": 8, "hid_t": 16, "n_s": 2, "n_t": 2}
CASE = "202108011200"


def write_cmax(root, event_id=CASE, size=16, skip=()):
    """cmax frames of the event's last three input slots (rain = 2, 4, 6 mm/h), except the slots in `skip`."""
    import cv2

    rows = []
    for k, s in enumerate(EventWindow.from_id(event_id).slots[N_IN - 3:N_IN]):
        if s in skip:
            continue
        rel = f"frames/{CMAX_STREAM}/{s[:8]}/{s}.png"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(root / rel), encode_png(np.full((size, size), 2.0 * (k + 1), np.float32)))
        rows.append({"slot": s, "png": rel})
    (root / "index").mkdir(exist_ok=True)
    with open(root / "index" / f"{CMAX_STREAM}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["slot", "png"])
        w.writeheader()
        w.writerows(rows)
    return root


def test_reader_gives_t_of_the_last_three_cmax_frames_and_their_availability(tmp_path):
    a = CmaxReader(write_cmax(tmp_path)).input(CASE)
    assert a.shape == (N_CMAX, 16, 16) and a.dtype == np.float32
    np.testing.assert_allclose(a[:3, 0, 0], T(np.array([2.0, 4.0, 6.0])), rtol=1e-3)
    np.testing.assert_array_equal(a[3], 1.0)


def test_a_missing_cmax_frame_is_zero_and_clears_the_availability(tmp_path):
    missing = EventWindow.from_id(CASE).slots[N_IN - 2]
    a = CmaxReader(write_cmax(tmp_path, skip=(missing,))).input(CASE)
    np.testing.assert_array_equal(a[1], 0.0)
    np.testing.assert_array_equal(a[3], 0.0)
    assert a[0, 0, 0] > 0 and a[2, 0, 0] > 0


def test_cmax_crops_are_cut_at_the_rain_crop(tmp_path):
    reader = CmaxReader(write_cmax(tmp_path))

    class Crops:
        ids, sample_weights = [CASE], np.ones(1)

        class cfg:  # noqa: N801 — mimics SamplerConfig
            crop = 4

        def __len__(self):
            return 1

        def __getitem__(self, k):
            return {"event_id": CASE, "x": np.zeros((9, 4, 4), np.float32), "origin": np.array([3, 5])}

    item = CmaxCrops(Crops(), reader)[0]
    np.testing.assert_array_equal(item["cmax"], reader.input(CASE)[:, 3:7, 5:9])


def model(**kw) -> ModelB:
    torch.manual_seed(0)
    return ModelB(TrainConfig(run="b", model="model_b", lr=1e-3), loss="wl1", prior="random", exceedance=True,
                  **SMALL, **kw)


def test_b4_cmax_starts_as_b4_and_then_reads_the_cmax():
    src = model().eval()
    m = model(cmax_film=True, film_lr_ratio=1.0)
    m.load_init(src.state_dict())
    m.eval()
    g = torch.Generator().manual_seed(1)
    x, cmax = torch.rand(2, 9, 32, 32, generator=g) * 20, torch.rand(2, N_CMAX, 32, 32, generator=g)
    with torch.no_grad():
        torch.testing.assert_close(m.predict_mm(x, cmax=cmax), src.predict_mm(x), rtol=1e-4, atol=1e-4)
        torch.nn.init.normal_(m.cfilm.out.weight, std=0.05)
        assert not torch.allclose(m.predict_mm(x, cmax=cmax), m.predict_mm(x, cmax=torch.zeros_like(cmax)))
    with pytest.raises(ValueError, match="cmax"):
        m.predict_mm(x)
    groups = m.param_groups(m.cfg)["main"]
    branch = [g for g in groups if {id(p) for p in g["params"]} == {id(p) for p in m.cfilm.parameters()}]
    assert len(branch) == 1 and branch[0]["lr"] == pytest.approx(m.cfg.lr) and branch[0]["weight_decay"] == 0.0


def test_one_per_pixel_branch_at_a_time_but_the_time_film_may_join():
    with pytest.raises(ValueError, match="one per-pixel"):
        model(cmax_film=True, sat_film=True)
    model(cmax_film=True, film_ctx=True)  # the channel-wise time FiLM adds to the per-pixel branch (D-66)


def test_forecaster_reads_the_case_cmax(tmp_path):
    m = model(cmax_film=True).eval()
    m.cmax_reader = CmaxReader(write_cmax(tmp_path, size=32))
    x = np.random.default_rng(0).random((9, 32, 32), dtype=np.float32) * 10
    y = m.forecaster().predict(x, event_id=CASE, seed=0)
    with torch.no_grad():
        ref = m.predict_mm(torch.from_numpy(x)[None], cmax=torch.from_numpy(m.cmax_reader.input(CASE))[None])
    np.testing.assert_allclose(y, ref.clamp(min=0).numpy(), rtol=1e-5, atol=1e-6)

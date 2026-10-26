"""CONSTRAINTS C1: frame codec and T round-trips."""

import numpy as np
import pytest

from nhabe.data.codec import (
    MIN_COVERED_CODE,
    T,
    T_inv,
    decode_png,
    decode_pred,
    encode_png,
    encode_pred,
    load_pred,
    save_pred,
)


def test_every_valid_code_round_trips():
    png = np.concatenate([[0], np.arange(MIN_COVERED_CODE, 65536)]).astype(np.uint16)
    assert np.array_equal(encode_png(decode_png(png)), png)


def test_decode_marks_no_coverage_and_never_negative():
    r = decode_png(np.array([0, 30, 31, 33, 1030], np.uint16))
    assert np.isnan(r[0])
    assert np.allclose(r[1:], [0.0, 0.1, 0.3, 100.0], atol=1e-5)


def test_rain_round_trip_within_quantisation():
    r = np.random.default_rng(0).uniform(0, 6000, 100_000).astype(np.float32)
    assert np.abs(decode_png(encode_png(r)) - r).max() <= 0.05 + 1e-3  # float32 at 6000 mm/h


def test_nan_and_negative_rain_encode():
    assert encode_png(np.array([np.nan, -2.0, 0.0], np.float32)).tolist() == [0, 30, 30]


def test_prediction_codec():
    r = np.array([0, 0.04, 0.06, 12.34, 7000], np.float32)
    assert np.allclose(decode_pred(encode_pred(r)), [0, 0, 0.1, 12.3, 6553.5], atol=1e-4)
    assert encode_pred(np.array([-1.0], np.float32))[0] == 0


def test_transform_round_trip_numpy():
    r = np.concatenate([[0.0], np.logspace(-2, 3, 1000)])
    assert np.allclose(T_inv(T(r)), r, rtol=1e-6, atol=0)
    assert np.isnan(T(np.array([np.nan])))[0]
    assert T_inv(np.array([-5.0]))[0] == 0  # any network output maps to rain >= 0


def test_transform_round_trip_torch():
    torch = pytest.importorskip("torch")
    r = torch.cat([torch.zeros(1), torch.logspace(-2, 3, 1000)]).double()
    assert torch.allclose(T_inv(T(r)), r, rtol=1e-6, atol=0)
    assert T_inv(torch.tensor([-5.0])).item() == 0


def test_prediction_file_round_trip(tmp_path):
    r = np.random.default_rng(0).gamma(0.5, 5, (2, 20, 8, 8)).astype(np.float32)
    save_pred(tmp_path / "p.npz", r)
    back = load_pred(tmp_path / "p.npz")
    assert back.shape == r.shape and back.dtype == np.float32
    assert np.abs(back - r).max() <= 0.05 + 1e-5
    with np.load(tmp_path / "p.npz") as z:
        assert z["rain"].dtype == np.uint16 and np.isclose(z["scale"], 0.1) and z["offset"] == 0

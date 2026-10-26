"""RAPSD of forecast and truth (TASKS M0-08): central window, identical fill, Tukey taper, pysteps rapsd."""

from __future__ import annotations

import numpy as np
import pysteps.utils.spectral as pysteps_spectral
import pytest
from scipy.signal.windows import tukey

from nhabe.eval.spectral import rapsd_pair


def rain(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    return np.round(rng.gamma(0.5, 8.0, shape), 1).astype(np.float32)


def reference(field: np.ndarray, alpha: float) -> np.ndarray:
    w = tukey(field.shape[0], alpha)
    return pysteps_spectral.rapsd(field.astype(np.float64) * np.outer(w, w), fft_method=np.fft)


def test_rapsd_matches_pysteps_full_field_alpha0():
    """Full, NaN-free field, rectangular window: exactly pysteps on the central 256x256 crop of 300x320."""
    rng = np.random.default_rng(0)
    pred, obs = rain(rng, (300, 320)), rain(rng, (300, 320))
    psd_p, psd_o = rapsd_pair(pred, obs, np.ones(pred.shape, bool), side=256, alpha=0.0)
    assert psd_p.dtype == np.float64 and psd_p.shape == psd_o.shape == (128,)
    for field, psd in ((pred, psd_p), (obs, psd_o)):
        ref = pysteps_spectral.rapsd(field[22:278, 32:288].astype(np.float64), fft_method=np.fft)
        np.testing.assert_allclose(psd, ref, rtol=1e-12)


def test_rapsd_tukey_applied():
    rng = np.random.default_rng(1)
    pred, obs = rain(rng, (64, 64)), rain(rng, (64, 64))
    valid = np.ones(pred.shape, bool)
    psd_p, psd_o = rapsd_pair(pred, obs, valid, side=64)  # default alpha = 0.25 (SPEC §5.2)
    np.testing.assert_allclose(psd_p, reference(pred, 0.25), rtol=1e-12)
    np.testing.assert_allclose(psd_o, reference(obs, 0.25), rtol=1e-12)
    flat = rapsd_pair(pred, obs, valid, side=64, alpha=0.0)[0]
    assert not np.allclose(psd_p, flat, rtol=1e-3)


def test_rapsd_fills_masked_identically():
    """The truth is NaN at the clutter pixels next to the radar; the forecast must be filled there too."""
    rng = np.random.default_rng(2)
    pred = rain(rng, (80, 80))
    obs = pred.copy()
    valid = np.ones(pred.shape, bool)
    clutter = (np.array([38, 39, 39, 40, 40, 41, 42]), np.array([40, 39, 41, 40, 42, 39, 40]))
    obs[clutter], valid[clutter] = np.nan, False
    pred[clutter] = 80.0  # forecast rain where the truth has no data
    pred[10, 12] = np.nan  # a NaN at a valid pixel is filled in both fields as well
    psd_p, psd_o = rapsd_pair(pred, obs, valid, side=64)
    assert np.isfinite(psd_p).all()
    np.testing.assert_array_equal(psd_p, psd_o)
    filled = np.nan_to_num(obs)
    filled[10, 12] = 0.0
    np.testing.assert_allclose(psd_o, reference(filled[8:72, 8:72], 0.25), rtol=1e-12)


def test_rapsd_valid_must_be_bool():
    pred = np.zeros((64, 64), np.float32)
    with pytest.raises(TypeError, match="bool"):
        rapsd_pair(pred, pred, np.ones(pred.shape, np.uint8), side=64)


@pytest.mark.parametrize(("shape", "side"), [((64, 64), 128), ((2, 64, 64), 32)])
def test_rapsd_bad_shape_raises(shape, side):
    pred = np.zeros(shape, np.float32)
    with pytest.raises(ValueError):
        rapsd_pair(pred, pred, np.ones(shape, bool), side=side)

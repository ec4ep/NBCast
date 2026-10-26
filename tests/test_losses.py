"""PCPSD spectral loss (TASKS M2-01): SDIR's code version, checked against a numpy reference."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.ndimage import gaussian_filter

from nhabe.models.losses import pcpsd_loss, radial_psd


def reference_radial_psd(field: np.ndarray, nbins: int, hann: bool) -> np.ndarray:
    """Plain numpy version of the same steps, written independently of nhabe.models.losses."""
    h, w = field.shape
    x = np.log1p(50.0 * field)
    if hann:
        x = x * np.outer(np.hanning(h), np.hanning(w))
    p = np.abs(np.fft.rfft2(x)) ** 2 / (h * w)
    p[:, 1: (w + 1) // 2] *= 2  # positive, non-Nyquist columns stand for their negative twins
    ky, kx = np.meshgrid(np.fft.fftfreq(h), np.fft.rfftfreq(w), indexing="ij")
    r = np.sqrt(ky**2 + kx**2)
    b = np.minimum((r / r.max() * nbins).astype(int), nbins - 1)
    s = np.array([p[b == k].mean() if np.any(b == k) else 0.0 for k in range(nbins)])
    return s / s.sum()


def rain_field(seed: int, n: int = 32) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return gaussian_filter(rng.gamma(0.3, 10.0, (n, n)), 1.0).astype(np.float32)


@pytest.mark.parametrize("hann", [True, False])
def test_radial_psd_matches_numpy_reference(hann):
    f = rain_field(0)
    ours = radial_psd(torch.from_numpy(f)[None], nbins=16, hann=hann)[0].numpy()
    np.testing.assert_allclose(ours, reference_radial_psd(f, 16, hann), rtol=1e-4, atol=1e-7)


def test_pcpsd_zero_for_identical_fields_and_positive_for_blur():
    y = torch.from_numpy(rain_field(1))[None, None]
    mask = torch.ones_like(y, dtype=torch.bool)
    assert pcpsd_loss(y, y, mask).item() == pytest.approx(0.0, abs=1e-8)
    blurred = torch.from_numpy(gaussian_filter(y[0, 0].numpy(), 2.0))[None, None]
    assert pcpsd_loss(blurred, y, mask).item() > 1e-3


def test_pcpsd_monotone_in_sigma():
    y = rain_field(2)
    t = torch.from_numpy(y)[None, None]
    mask = torch.ones_like(t, dtype=torch.bool)
    losses = [pcpsd_loss(torch.from_numpy(gaussian_filter(y, s))[None, None], t, mask).item() for s in (0.5, 1, 2, 4)]
    assert all(a < b for a, b in zip(losses, losses[1:], strict=False))


def test_pcpsd_phase_blind():
    y = rain_field(3)
    t = torch.from_numpy(y)[None, None]
    rolled = torch.from_numpy(np.roll(y, (5, -7), axis=(0, 1)))[None, None]
    mask = torch.ones_like(t, dtype=torch.bool)
    assert pcpsd_loss(rolled, t, mask, hann=False).item() == pytest.approx(0.0, abs=1e-6)


def test_pcpsd_all_dry_finite_grad():
    pred = torch.rand(2, 3, 16, 16, requires_grad=True)
    y = torch.zeros(2, 3, 16, 16)
    loss = pcpsd_loss(pred, y, torch.ones_like(y, dtype=torch.bool))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(pred.grad).all()


def test_pcpsd_ignores_pixels_outside_mask():
    y = torch.from_numpy(rain_field(4))[None, None]
    mask = torch.ones_like(y, dtype=torch.bool)
    mask[..., :8] = False
    pred = y.clone()
    pred[..., :8] = 99.0  # garbage where there is no data
    assert pcpsd_loss(pred, y, mask).item() == pytest.approx(0.0, abs=1e-8)


def test_pcpsd_runs_under_bf16_autocast():
    y = torch.rand(1, 2, 16, 16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = pcpsd_loss(y.bfloat16(), y, torch.ones_like(y, dtype=torch.bool))
    assert loss.dtype == torch.float32 and torch.isfinite(loss)

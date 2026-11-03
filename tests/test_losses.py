"""PCPSD spectral loss (TASKS M2-01): SDIR's code version, checked against a numpy reference."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.ndimage import gaussian_filter

from nhabe.models.losses import facl_loss, facl_uses_fal, fal_fcl, pcpsd_loss, radial_psd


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


def test_facl_terms_zero_for_identical_fields_and_fcl_blind_to_scale():
    t = torch.from_numpy(np.log1p(rain_field(0)))[None, None]
    mask = torch.ones_like(t, dtype=torch.bool)
    fal, fcl = fal_fcl(t, t, mask)
    assert fal.item() == pytest.approx(0.0, abs=1e-10) and fcl.item() == pytest.approx(0.0, abs=1e-6)
    fal2, fcl2 = fal_fcl(2 * t, t, mask)
    assert fal2.item() > 1e-4 and fcl2.item() == pytest.approx(0.0, abs=1e-6)  # FCL: correlation only


def test_fal_phase_blind_fcl_not():
    t = torch.from_numpy(np.log1p(rain_field(1)))[None, None]
    rolled = torch.roll(t, shifts=(5, 7), dims=(-2, -1))  # circular shift: same amplitudes, other phases
    fal, fcl = fal_fcl(rolled, t, torch.ones_like(t, dtype=torch.bool))
    assert fal.item() == pytest.approx(0.0, abs=1e-8) and fcl.item() > 0.05


def test_fal_fcl_match_numpy_reference():
    p, t = (np.log1p(rain_field(s)) / np.log1p(100.0) for s in (2, 3))
    fp, ft = np.fft.fft2(p, norm="ortho"), np.fft.fft2(t, norm="ortho")
    fal_ref = np.mean((np.abs(fp) - np.abs(ft)) ** 2)
    fcl_ref = 1 - np.real(np.sum(np.conj(fp) * ft)) / np.sqrt(np.sum(np.abs(fp) ** 2) * np.sum(np.abs(ft) ** 2))
    ones = torch.ones(1, 1, *p.shape, dtype=torch.bool)
    fal, fcl = fal_fcl(torch.from_numpy(np.log1p(rain_field(2)))[None, None],
                       torch.from_numpy(np.log1p(rain_field(3)))[None, None], ones)
    assert fal.item() == pytest.approx(fal_ref, rel=1e-4) and fcl.item() == pytest.approx(fcl_ref, rel=1e-4)


def test_facl_schedule_fcl_first_fal_last_and_reproducible():
    total, alpha = 1000, 0.1
    first = [facl_uses_fal(s, total, alpha) for s in range(50)]
    last = [facl_uses_fal(s, total, alpha) for s in range(900, 1000)]
    assert sum(first) <= 5 and all(last)  # P(t) ≈ 1 at the start, 0 over the last α of the steps
    mid = np.mean([facl_uses_fal(s, total, alpha) for s in range(400, 500)])
    assert 0.3 < mid < 0.7  # P ≈ 0.5 half-way through the ramp
    assert [facl_uses_fal(s, total, alpha, seed=3) for s in range(300)] == \
        [facl_uses_fal(s, total, alpha, seed=3) for s in range(300)]


def test_facl_loss_picks_the_term_and_scales_by_sqrt_hw():
    p, t = (torch.from_numpy(np.log1p(rain_field(s)))[None, None] for s in (4, 5))
    mask = torch.ones_like(t, dtype=torch.bool)
    fal, fcl = fal_fcl(p, t, mask)
    assert facl_loss(p, t, mask, True).item() == pytest.approx(32 * fal.item(), rel=1e-6)
    assert facl_loss(p, t, mask, False).item() == pytest.approx(32 * fcl.item(), rel=1e-6)

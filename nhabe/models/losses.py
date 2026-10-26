"""PCPSD spectral loss for B2 (SPEC §7.4, ADR-0004), following SDIR's code (model/psdloss.py):
log1p(50·x), Hann window, |rFFT|²/(HW) with positive non-Nyquist columns doubled, 64 radial bins over the
radius normalised by its maximum, each spectrum normalised to unit sum ("shape"), weights Ω = (k + 0.1).

Changes for this thesis: no frequency curriculum (SDIR's s and its 0.2 low-frequency weight belong to its
progressive-refinement training); forecast and truth are multiplied by the loss mask first, so areas
without data do not shape the spectrum; samples whose masked truth is completely dry are skipped
(their spectrum is 0 and the unit-sum normalisation would divide by zero).
"""

from __future__ import annotations

import torch

EPS = 1e-12


def _hann2d(h: int, w: int, device) -> torch.Tensor:
    return torch.outer(torch.hann_window(h, periodic=False, device=device),
                       torch.hann_window(w, periodic=False, device=device))


def radial_psd(fields: torch.Tensor, nbins: int = 64, hann: bool = True) -> torch.Tensor:
    """(N, H, W) rain fields in mm/h -> (N, nbins) radial power spectra normalised to unit sum."""
    n, h, w = fields.shape
    x = torch.log1p(50.0 * fields.float().clamp(min=0))
    if hann:
        x = x * _hann2d(h, w, x.device)
    p = torch.fft.rfft2(x).abs() ** 2 / (h * w)
    doubled = torch.ones(p.shape[-1], device=x.device)
    doubled[1: (w + 1) // 2] = 2.0
    p = p * doubled
    # float64 radius: in float32, pixels on a bin edge fall on either side depending on rounding
    ky = torch.fft.fftfreq(h, device=x.device, dtype=torch.float64)[:, None]
    kx = torch.fft.rfftfreq(w, device=x.device, dtype=torch.float64)[None, :]
    r = torch.sqrt(ky**2 + kx**2)
    bins = torch.clamp((r / r.max() * nbins).long(), max=nbins - 1).reshape(-1)
    counts = torch.bincount(bins, minlength=nbins).clamp(min=1).float()
    s = torch.zeros(n, nbins, device=x.device).index_add_(1, bins, p.reshape(n, -1)) / counts
    return s / (s.sum(dim=1, keepdim=True) + EPS)


def pcpsd_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, *, nbins: int = 64,
               hann: bool = True) -> torch.Tensor:
    """(..., H, W) forecast and truth in mm/h -> weighted squared log-spectrum distance (float32 scalar)."""
    h, w = pred.shape[-2:]
    m = mask.float()
    p = radial_psd((pred.float() * m).reshape(-1, h, w), nbins, hann)
    t = radial_psd((target.float() * m).reshape(-1, h, w), nbins, hann)
    wet = (target.float() * m).reshape(-1, h * w).amax(dim=1) > 0
    if not wet.any():
        return pred.float().sum() * 0.0  # keeps the graph; nothing to compare
    centres = (torch.arange(nbins, device=p.device, dtype=torch.float32) + 0.5) / nbins
    omega = centres + 0.1
    d = (torch.log(p[wet] + EPS) - torch.log(t[wet] + EPS)) ** 2
    return ((d * omega).sum(dim=1) / omega.sum()).mean()

"""Spectral losses of the B ablation (SPEC §7.4, ADR-0004): PCPSD (B2) and FACL (B2-FACL, D-45).

PCPSD follows SDIR's code (model/psdloss.py):
log1p(50·x), Hann window, |rFFT|²/(HW) with positive non-Nyquist columns doubled, 64 radial bins over the
radius normalised by its maximum, each spectrum normalised to unit sum ("shape"), weights Ω = (k + 0.1).

Changes for this thesis: no frequency curriculum (SDIR's s and its 0.2 low-frequency weight belong to its
progressive-refinement training); forecast and truth are multiplied by the loss mask first, so areas
without data do not shape the spectrum; samples whose masked truth is completely dry are skipped
(their spectrum is 0 and the unit-sum normalisation would divide by zero).

FACL (Yan et al., NeurIPS 2024) follows the authors' code (github.com/argenycw/FACL, utilspp.RandomScheduling):
orthonormal 2-D FFT per frame; FAL = mean squared difference of the Fourier amplitudes, FCL = 1 − Re⟨F_pred, F_true⟩ /
(‖F_pred‖ ‖F_true‖) over the whole batch; each step uses FAL with probability 1 − P(t), P falling linearly from 1 to 0
over the first (1 − α) of the steps and 0 after (pure FCL first, pure FAL for the last α); the loss is scaled by
√(HW). Changes: fields are T(R) / T(100 mm/h) (≈ linear in dBZ, like the paper's [0, 1] HKO-7 pixels) times the loss
mask, and the FAL/FCL draw is a function of the step (seeded), so a resumed run repeats it.
"""

from __future__ import annotations

import random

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


FACL_SCALE = float(torch.log1p(torch.tensor(100.0)))  # T(100 mm/h)


def facl_uses_fal(step: int, total: int, alpha: float, seed: int = 0) -> bool:
    """The authors' random schedule: FAL when u > P(step), P = 1 − step / ((1 − α)·total), floored at 0."""
    ramp = max(1, int(total - int(total * alpha)))
    p = max(0.0, 1.0 - step / ramp)
    return random.Random(seed * 1_000_003 + step).random() > p


def fal_fcl(pred_t: torch.Tensor, target_t: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(..., H, W) forecast and truth in T space -> (FAL, FCL), unscaled, float32."""
    m = mask.float()
    fp = torch.fft.fftn(pred_t.float() * m / FACL_SCALE, dim=(-2, -1), norm="ortho")
    ft = torch.fft.fftn(target_t.float() * m / FACL_SCALE, dim=(-2, -1), norm="ortho")
    fal = ((fp.abs() - ft.abs()) ** 2).mean()
    num = (torch.conj(fp) * ft).sum().real
    den = torch.sqrt((ft.abs() ** 2).sum() * (fp.abs() ** 2).sum())
    return fal, 1.0 - num / (den + EPS)


def facl_loss(pred_t: torch.Tensor, target_t: torch.Tensor, mask: torch.Tensor, use_fal: bool) -> torch.Tensor:
    """FACL of one step: √(HW) · (FAL if use_fal else FCL)."""
    h, w = pred_t.shape[-2:]
    fal, fcl = fal_fcl(pred_t, target_t, mask)
    return (fal if use_fal else fcl) * (h * w) ** 0.5

"""Radially averaged power spectra of forecast and truth (SPEC §5.2), for the forecast/observed PSD ratio.

The 7 clutter pixels sit at the radar, inside the central window, so the truth always has NaN there and pysteps
rapsd raises on NaN. Gaps are therefore filled with 0 at the same pixels in BOTH fields: filling only the truth
would put spurious power into the ratio. The Tukey taper keeps the window edges from leaking power to all
wavelengths (the FFT treats the crop as periodic).
"""

from __future__ import annotations

import numpy as np

RAPSD_SIDE = 256
TUKEY_ALPHA = 0.25
RAPSD_LEADS = (3, 6, 12, 18)  # +30/+60/+120/+180 min


def rapsd_pair(pred2d: np.ndarray, obs2d: np.ndarray, valid2d: np.ndarray, side: int = RAPSD_SIDE,
               alpha: float = TUKEY_ALPHA) -> tuple[np.ndarray, np.ndarray]:
    """(psd_pred, psd_obs) float64 of length side // 2 on the central side x side window of one lead.

    Pixels not valid, or not finite in either field, are 0 in both; then a 2-D Tukey window (outer product)
    multiplies both before pysteps rapsd with fft_method=np.fft (None would skip the FFT silently).
    """
    from pysteps.utils.spectral import rapsd
    from scipy.signal.windows import tukey

    if valid2d.dtype != bool:
        raise TypeError(f"valid2d must be bool, got {valid2d.dtype}")
    if not (pred2d.shape == obs2d.shape == valid2d.shape) or pred2d.ndim != 2:
        raise ValueError(f"shape mismatch: pred {pred2d.shape}, obs {obs2d.shape}, valid {valid2d.shape}")
    h, w = pred2d.shape
    if not 1 <= side <= min(h, w):
        raise ValueError(f"window side {side} does not fit in a {h}x{w} field")
    r0, c0 = (h - side) // 2, (w - side) // 2
    win = (slice(r0, r0 + side), slice(c0, c0 + side))
    p, o = pred2d[win].astype(np.float64), obs2d[win].astype(np.float64)
    keep = valid2d[win] & np.isfinite(p) & np.isfinite(o)
    taper = tukey(side, alpha)
    taper = np.outer(taper, taper)
    psd_pred, psd_obs = (rapsd(np.where(keep, f, 0.0) * taper, fft_method=np.fft) for f in (p, o))
    return psd_pred, psd_obs

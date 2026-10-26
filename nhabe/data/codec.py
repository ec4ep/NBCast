"""Frame encodings and the shared rain transform T (SPEC §3.1, §3.5).

Between modules rain is always float32 mm/h with NaN = no data. Per-model normalisation (NowcastNet clipping,
pysteps dB, STLDM pixels) belongs to the adapters in `nhabe.forecasters`; only T / T⁻¹ live here because
SimVP-v2, B, A and C all train in the same T space.
"""

from __future__ import annotations

import numpy as np

# radar_prep frames: uint16 PNG = round((R + 3) * 10), 0 = no coverage (grid.json "encoding")
FRAME_OFFSET = 3.0
FRAME_SCALE = 10.0
MIN_COVERED_CODE = 30  # R = 0 mm/h
# stored forecasts (tools/nowcast_events.py, SPEC §3.1): uint16 = round(R * 10), no "no data" value
PRED_SCALE = 10.0
UINT16_MAX = np.iinfo(np.uint16).max


def decode_png(png: np.ndarray) -> np.ndarray:
    """uint16 frame PNG -> mm/h float32, NaN where there is no coverage."""
    rain = np.maximum(png.astype(np.float32) / FRAME_SCALE - FRAME_OFFSET, 0)
    rain[png == 0] = np.nan
    return rain


def encode_png(rain: np.ndarray) -> np.ndarray:
    """mm/h (NaN = no coverage) -> uint16 frame PNG.

    Inverse of `decode_png` on every valid code, i.e. 0 and >= MIN_COVERED_CODE: rain is never negative, so
    radar_prep never writes codes 1..29 and dry covered pixels are always code 30.
    """
    code = np.rint((np.maximum(np.nan_to_num(rain, nan=0.0), 0) + FRAME_OFFSET) * FRAME_SCALE)
    code[np.isnan(rain)] = 0
    return np.minimum(code, UINT16_MAX).astype(np.uint16)


def encode_pred(rain: np.ndarray) -> np.ndarray:
    """Forecast mm/h (finite, >= 0) -> uint16 for predictions/<model>/<event>.npz."""
    return np.minimum(np.rint(np.maximum(rain, 0) * PRED_SCALE), UINT16_MAX).astype(np.uint16)


def decode_pred(code: np.ndarray) -> np.ndarray:
    return code.astype(np.float32) / PRED_SCALE


def save_pred(path, rain: np.ndarray) -> None:
    """Write `rain` (M, 20, H, W) mm/h as uint16 with its decoding attributes (scale, offset) in the npz."""
    np.savez_compressed(path, rain=encode_pred(rain), scale=np.float32(1 / PRED_SCALE), offset=np.float32(0))


def load_pred(path) -> np.ndarray:
    with np.load(path) as z:
        return z["rain"].astype(np.float32) * z["scale"] + z["offset"]


def T(rain):  # noqa: N802 — named after the SPEC's T(R)
    """Training transform log1p(R); works on numpy arrays and torch tensors, keeps NaN."""
    return rain.log1p() if hasattr(rain, "log1p") else np.log1p(rain)


def T_inv(z):  # noqa: N802 — named after the SPEC's T⁻¹
    """Inverse of `T`, clamped to >= 0 so any network output maps to a valid rain rate."""
    if hasattr(z, "expm1"):
        return z.expm1().clamp_min(0)
    return np.maximum(np.expm1(z), 0)

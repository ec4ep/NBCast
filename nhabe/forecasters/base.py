"""The `Forecaster` contract (SPEC §6) and the check the harness applies to every output (CONSTRAINTS C10)."""

from __future__ import annotations

import zlib
from typing import Protocol

import numpy as np

from nhabe.data.catalog import N_OUT


class ForecastContractError(RuntimeError):
    """An adapter returned something the scorer must not use; scoring stops instead of skipping the case."""


class Forecaster(Protocol):
    name: str  # stable; names the result directory
    n_members: int  # 1 = deterministic

    def predict(self, x: np.ndarray, *, event_id: str, seed: int) -> np.ndarray:
        """x: float32 (9, H, W) mm/h, NaN = no data. Returns float32 (n_members, 20, H, W) mm/h, finite, >= 0."""
        ...


def case_seed(event_id: str) -> int:
    """Noise seed of a case, as in tools/nowcast_events.py: reruns give the same forecast."""
    return zlib.crc32(event_id.encode())


def check_output(model: str, event_id: str, y: object, *, n_members: int, shape_hw: tuple[int, int]) -> np.ndarray:
    def fail(why: str) -> ForecastContractError:
        return ForecastContractError(f"{model} on case {event_id}: {why}")

    if not isinstance(y, np.ndarray):
        raise fail(f"expected a numpy array, got {type(y).__name__}")
    if y.dtype != np.float32:
        raise fail(f"dtype {y.dtype}, expected float32")
    expected = (n_members, N_OUT, *shape_hw)
    if y.shape != expected:
        raise fail(f"shape {y.shape}, expected {expected}")
    if not np.isfinite(y).all():
        raise fail("non-finite values")
    if (y < 0).any():
        raise fail("negative rain rates")
    return y

"""CONSTRAINTS C10: every forecaster output is checked at the harness boundary."""

from __future__ import annotations

import numpy as np
import pytest

from nhabe.forecasters.base import ForecastContractError, check_output

HW = (8, 8)


def good(m: int = 1) -> np.ndarray:
    return np.ones((m, 20, *HW), np.float32)


def test_valid_output_passes():
    assert check_output("m", "202108011200", good(), n_members=1, shape_hw=HW) is not None


@pytest.mark.parametrize("bad, why", [
    (good().astype(np.float64), "float64"),
    (good()[0], "missing member axis"),
    (good(2), "n_members mismatch"),
    (np.ones((1, 19, *HW), np.float32), "19 leads"),
    (np.ones((1, 20, 8, 9), np.float32), "wrong grid"),
    ([[0.0]], "not an array"),
])
def test_wrong_type_or_shape_rejected(bad, why):
    with pytest.raises(ForecastContractError):
        check_output("m", "202108011200", bad, n_members=1, shape_hw=HW)


@pytest.mark.parametrize("value", [np.nan, np.inf, -0.5])
def test_non_finite_or_negative_rejected(value):
    y = good()
    y[0, 5, 2, 3] = value
    with pytest.raises(ForecastContractError, match="202108011200"):
        check_output("m", "202108011200", y, n_members=1, shape_hw=HW)

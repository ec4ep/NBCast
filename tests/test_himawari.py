"""Himawari slots, encoding and tile mosaic (tools/himawari.py, D-66); the geometry test needs pyproj."""

from __future__ import annotations

import datetime as dt
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("himawari", Path(__file__).parents[1] / "tools" / "himawari.py")
him = importlib.util.module_from_spec(spec)
spec.loader.exec_module(him)


def test_a_case_uses_the_slots_80_50_and_20_minutes_before_t0():
    start = dt.datetime(2021, 7, 15, 9, 30)  # t0 = 10:50
    assert him.case_slots(start) == [dt.datetime(2021, 7, 15, 9, 30), dt.datetime(2021, 7, 15, 10, 0),
                                     dt.datetime(2021, 7, 15, 10, 30)]
    t0 = start + dt.timedelta(minutes=80)
    assert all(t0 - s >= dt.timedelta(minutes=20) for s in him.case_slots(start))  # latency 11-17 min
    with pytest.raises(ValueError):
        him.case_slots(dt.datetime(2021, 7, 15, 9, 10))


def test_overlapping_cases_share_slots():
    starts = [dt.datetime(2021, 7, 15, 9, 0) + dt.timedelta(minutes=30 * k) for k in range(4)]
    assert len(him.slots_of_events(starts)) == 6  # 4 cases x 3 slots, consecutive cases share two


def test_satellite_switch_at_jma_handover():
    assert him.satellite(dt.datetime(2022, 12, 13, 4, 50)) == 8
    assert him.satellite(dt.datetime(2022, 12, 13, 5, 0)) == 9


def test_encoding_round_trips_within_half_a_step_and_keeps_missing():
    k = np.array([150.0, 190.0, 250.3, 300.0, 400.0, np.nan])
    code = him.encode(k)
    assert code.dtype == np.uint8 and code[-1] == 0 and (code[:-1] >= 1).all()
    back = him.decode(code)
    assert np.isnan(back[-1])
    np.testing.assert_allclose(back[1:4], k[1:4], atol=him.DK / 2 + 1e-6)


def tile(r0, c0, data, step=10.0):
    """A tile whose first row/column sit at fixed-grid row r0 / column c0 (x grows east, y falls south)."""
    return him.Tile(np.asarray(data, np.float32), x0=c0 * step, dx=step, y0=-r0 * step, dy=-step)


def test_mosaic_samples_each_target_pixel_from_its_tile_by_angle():
    tiles = [tile(0, 0, np.full((4, 4), 1.0)), tile(0, 4, np.full((4, 5), 2.0)),  # widths may differ (687/688)
             tile(4, 0, np.arange(16).reshape(4, 4) + 100)]
    row = np.array([[0, 1], [5, 6]])
    col = np.array([[0, 8], [1, 3]])
    xr, yr = col * 10.0 + 0.3, -row * 10.0 - 0.4  # off-centre angles round to the nearest pixel
    np.testing.assert_array_equal(him.mosaic(xr, yr, tiles), [[1.0, 2.0], [105.0, 111.0]])
    with pytest.raises(ValueError, match="outside"):
        him.mosaic(np.array([[70.0]]), np.array([[-70.0]]), tiles)


def test_tiles_are_picked_for_the_76_and_the_88_tile_layouts():
    old = [f"x/OR_HFD-020-B12-M1C13-T{t:03d}_GH8_s2020.nc" for t in range(1, 77)]
    new = [f"x/OR_HFD-020-B12-M1C13-T{t:03d}_GH8_s2021.nc" for t in range(1, 89)]
    assert sorted(him.pick_tiles(old, "13")) == ["024", "032"]
    assert sorted(him.pick_tiles(new, "13")) == ["026", "027", "036", "037"]
    assert him.pick_tiles([k for k in new if "T036" not in k], "13") == {}  # a missing tile: no partial mosaic
    assert him.pick_tiles([], "13") == {}


def test_radar_grid_lands_in_the_four_tiles_and_a_tile_centre_on_its_centre_pixel():
    pytest.importorskip("pyproj")
    grid = {"size": 512, "res_km": 1.0, "lat_0": 10.659610088914633, "lon_0": 106.72833329066634}
    row, col = him.grid_index(grid)
    assert row.min() >= 1650 and row.max() < 2750 and col.min() >= 550 and col.max() < 1650
    assert abs(row[256, 256] - 2186) <= 1 and abs(col[256, 256] - 1060) <= 1
    from pyproj import Proj

    xm, ym = Proj(proj="geos", h=him.H_SAT, lon_0=him.LON_SAT, sweep="y", a=6378137.0, b=6356752.31414)(
        99.27322287338222, 15.978252548033472)  # tile T026's centre, from its file attributes
    assert round((xm / him.H_SAT * 1e6 + him.OFFSET) / him.STEP) == 550 + 275
    assert round((him.OFFSET - ym / him.H_SAT * 1e6) / him.STEP) == 1650 + 275

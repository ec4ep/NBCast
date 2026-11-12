"""Himawari-8/9 AHI brightness temperature on the Nha Be radar grid (D-66), from NOAA's open ISatSS tiles.

    python tools/himawari.py slots OUT_DIR [--events CSV]     # OUT_DIR/slots.txt: half-hour slots of every case
    python tools/himawari.py fetch OUT_DIR [--workers 16]     # download, resample, save; resumable
    python tools/himawari.py check OUT_DIR                    # counts, failures, BT statistics per satellite

Run with a Python that has netCDF4 and pyproj (on the GPU host: ~/radar-tools/.venv) and https_proxy set.

Bands: C09 (6.9 um, mid-level water vapour), C13 (10.4 um, clean IR window: cloud-top temperature), C15 (12.4 um;
C13 - C15 is the split-window difference that separates thin cirrus from thick cloud).
A slot is the nominal start of a 10-min full-disk scan; the scan reaches 10 deg N ~4-5 min later and the tiles appear
on S3 11-17 min after the slot (measured 07/11), so a forecast issued at t0 may use slots <= t0 - 20 min. Cases start
at :00/:30 and t0 = start + 80 min, so each case uses the slots start, start + 30, start + 60 (= t0 - 80/50/20 min).
Per slot: OUT_DIR/YYYYMMDD/YYYYMMDDHHMM.npz, `bt` uint8 (3, 512, 512) = round((K - 170) / 0.6) clipped to 1..255,
0 = missing; `sat` = 8 or 9. Grid = the radar grid (data/nhabe/grid.json): azimuthal equidistant at the radar,
512 x 1 km, row 0 north; nearest neighbour from the 2 km fixed grid. No parallax correction: deep tops (12-15 km)
appear ~10-13 km away from the radar's view of the same cell, in a fixed direction the network can learn.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

BANDS = ("09", "13", "15")
# Tiles covering the radar grid (fixed-grid rows ~2064-2309, cols ~954-1173). NOAA changed the tiling: 76 tiles of
# 550 x 687/688 px (8 per row, the 4 corner tiles absent; seen in 2020) and later 88 tiles of 550 x 550 (10 per row,
# 12 corners absent). The layout of a slot is told by its highest tile number; checked against each tile's own
# coordinates when the mosaic is built.
TILES = {76: ("024", "032"), 88: ("026", "027", "036", "037")}
BUCKETS = {8: "noaa-himawari8", 9: "noaa-himawari9"}
H9_START = dt.datetime(2022, 12, 13, 5, 0)  # JMA: Himawari-9 operational from 05:00 UTC, 13/12/2022
PREFIX = "AHI-L2-FLDK-ISatSS"
K0, DK = 170.0, 0.6  # uint8 code = round((K - K0) / DK) in 1..255 (170-322.4 K); 0 = missing
# 2 km fixed grid of the 88-tile files: angle (microradian) of pixel k = -OFFSET + STEP * k in x, OFFSET - STEP * k
# in y (the 76-tile files number pixels from one step further in; positions are always taken from each file's x/y)
OFFSET, STEP = 153719.91730803743, 55.88799029559623
H_SAT, LON_SAT = 35785831.0, 140.7
_NC_LOCK = threading.Lock()  # the netCDF4/HDF5 library is not thread-safe (it crashed the first run, 07/11)
DEFAULT_EVENTS = Path.home() / "nowcastnet-rewritten/data/nhabe/events/NHB_CD1_hyb/events.csv"
DEFAULT_GRID = Path.home() / "nowcastnet-rewritten/data/nhabe/grid.json"
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


# --- slots ----------------------------------------------------------------------------------------------------------

def case_slots(start: dt.datetime) -> list[dt.datetime]:
    """The three half-hour slots a case starting at `start` (t0 = start + 80 min) may use: t0 - 80, - 50, - 20 min."""
    if start.minute % 30 or start.second:
        raise ValueError(f"cases start at :00 or :30, got {start:%H:%M:%S}")
    return [start + dt.timedelta(minutes=m) for m in (0, 30, 60)]


def slots_of_events(starts: Iterable[dt.datetime]) -> list[dt.datetime]:
    return sorted({s for start in starts for s in case_slots(start)})


def satellite(slot: dt.datetime) -> int:
    return 9 if slot >= H9_START else 8


# --- encoding and mosaic --------------------------------------------------------------------------------------------

def encode(kelvin: np.ndarray) -> np.ndarray:
    """uint8 codes; NaN (missing) -> 0, everything else clipped to 1..255."""
    k = np.asarray(kelvin, np.float64)
    code = np.clip(np.rint((np.nan_to_num(k, nan=K0) - K0) / DK), 1, 255).astype(np.uint8)
    code[np.isnan(k)] = 0
    return code


def decode(code: np.ndarray) -> np.ndarray:
    """Brightness temperature in K, NaN where missing."""
    k = K0 + DK * np.asarray(code, np.float32)
    return np.where(np.asarray(code) == 0, np.nan, k).astype(np.float32)


class Tile:
    """One tile: data (rows, cols) in K with NaN for missing; x0/y0 = angles (microradian) of its first column/row,
    dx/dy = steps (dy < 0: rows go south)."""

    def __init__(self, data: np.ndarray, x0: float, dx: float, y0: float, dy: float):
        self.data, self.x0, self.dx, self.y0, self.dy = data, x0, dx, y0, dy


def mosaic(xr: np.ndarray, yr: np.ndarray, tiles: Sequence[Tile]) -> np.ndarray:
    """Nearest-neighbour samples at the fixed-grid angles (xr, yr, microradian) of every target pixel. Raises if a
    target pixel is in no tile."""
    out = np.full(xr.shape, np.nan, np.float32)
    covered = np.zeros(xr.shape, bool)
    for t in tiles:
        i = np.rint((yr - t.y0) / t.dy).astype(np.int64)
        j = np.rint((xr - t.x0) / t.dx).astype(np.int64)
        inside = (i >= 0) & (i < t.data.shape[0]) & (j >= 0) & (j < t.data.shape[1]) & ~covered
        out[inside] = t.data[i[inside], j[inside]]
        covered |= inside
    if not covered.all():
        raise ValueError(f"{(~covered).sum()} target pixels fall outside the tiles")
    return out


# --- geometry (pyproj) ----------------------------------------------------------------------------------------------

def grid_angles(grid: dict) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-grid scan angles (x, y in microradian) of every pixel centre of the radar grid."""
    from pyproj import Proj

    n, res = int(grid["size"]), float(grid["res_km"]) * 1000.0
    c = (np.arange(n) + 0.5 - n / 2) * res
    x, y = np.meshgrid(c, -c)  # row 0 = north edge
    lon, lat = Proj(proj="aeqd", lat_0=grid["lat_0"], lon_0=grid["lon_0"], datum="WGS84")(x, y, inverse=True)
    geos = Proj(proj="geos", h=H_SAT, lon_0=LON_SAT, sweep="y", a=6378137.0, b=6356752.31414)
    xm, ym = geos(lon, lat)
    return np.asarray(xm) / H_SAT * 1e6, np.asarray(ym) / H_SAT * 1e6


def grid_index(grid: dict) -> tuple[np.ndarray, np.ndarray]:
    """(row, col) of the nearest pixel of the 88-tile fixed grid for every pixel of the radar grid."""
    xr, yr = grid_angles(grid)
    return np.rint((OFFSET - yr) / STEP).astype(np.int64), np.rint((xr + OFFSET) / STEP).astype(np.int64)


# --- S3 -------------------------------------------------------------------------------------------------------------

def _get(url: str, tries: int = 4, timeout: float = 90.0) -> bytes:
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except Exception:  # noqa: BLE001 - network: retry, then let the last error out
            if k == tries - 1:
                raise
            time.sleep(2.0 * (k + 1))
    raise AssertionError("unreachable")


def list_keys(bucket: str, prefix: str) -> list[str]:
    keys, token = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            q["continuation-token"] = token
        root = ET.fromstring(_get(f"https://{bucket}.s3.amazonaws.com/?{urllib.parse.urlencode(q)}"))
        keys += [e.text for e in root.iter(f"{NS}Key")]
        nxt = root.find(f"{NS}NextContinuationToken")
        if nxt is None:
            return keys
        token = nxt.text


_DEPTH = {"09": "B11", "13": "B12", "15": "B12"}  # bit-depth field of the file name, seen 07/11; re-listed if absent


def pick_tiles(keys: Iterable[str], band: str) -> dict[str, str]:
    """tile -> key of the tiles covering the radar grid, for the tiling the slot uses ({} if any is missing)."""
    by_tile = {k.split(f"-M1C{band}-T")[1][:3]: k for k in keys if f"-M1C{band}-T" in k}
    if not by_tile:
        return {}
    wanted = TILES[88 if max(int(t) for t in by_tile) > 76 else 76]
    return {t: by_tile[t] for t in wanted} if all(t in by_tile for t in wanted) else {}


def band_keys(bucket: str, slot: dt.datetime, band: str) -> dict[str, str]:
    """tile -> key of the wanted tiles of one band in one slot ({} when the slot or a tile is missing)."""
    base = f"{PREFIX}/{slot:%Y/%m/%d/%H%M}/OR_HFD-020-"
    keys = list_keys(bucket, f"{base}{_DEPTH[band]}-M1C{band}-T")
    if not keys:
        keys = [k for k in list_keys(bucket, f"{base}B") if f"-M1C{band}-T" in k]
    return pick_tiles(keys, band)


def read_tile(blob: bytes) -> Tile:
    import netCDF4

    with _NC_LOCK, netCDF4.Dataset("tile.nc", memory=blob) as d:
        x = np.asarray(d.variables["x"][:], np.float64)
        y = np.asarray(d.variables["y"][:], np.float64)
        data = np.ma.filled(d.variables["Sectorized_CMI"][:].astype(np.float32), np.nan)
    dx, dy = x[1] - x[0], y[1] - y[0]
    if not (np.isclose(dx, STEP, rtol=1e-4) and np.isclose(dy, -STEP, rtol=1e-4)):
        raise ValueError(f"unexpected fixed-grid step {dx}, {dy}")
    return Tile(np.asarray(data), x[0], dx, y[0], dy)


def fetch_slot(slot: dt.datetime, xr: np.ndarray, yr: np.ndarray) -> tuple[np.ndarray, int]:
    sats = [satellite(slot)] + ([9 if satellite(slot) == 8 else 8] if abs(slot - H9_START) < dt.timedelta(days=45)
                                else [])
    keys: dict = {}
    for sat in sats:
        bucket = BUCKETS[sat]
        keys = {b: band_keys(bucket, slot, b) for b in BANDS}
        if all(keys[b] for b in BANDS):
            planes = []
            for b in BANDS:
                tiles = [read_tile(_get(f"https://{bucket}.s3.amazonaws.com/{k}")) for k in keys[b].values()]
                planes.append(encode(mosaic(xr, yr, tiles)))
            return np.stack(planes), sat
    raise FileNotFoundError(f"{slot:%Y-%m-%d %H:%M}: tiles missing ({ {b: sorted(keys.get(b, {})) for b in BANDS} })")


def out_path(root: Path, slot: dt.datetime) -> Path:
    return root / f"{slot:%Y%m%d}" / f"{slot:%Y%m%d%H%M}.npz"


# --- commands -------------------------------------------------------------------------------------------------------

def cmd_slots(root: Path, events: Path) -> None:
    with events.open() as f:
        starts = [dt.datetime.fromisoformat(r["start_utc"]) for r in csv.DictReader(f)]
    slots = slots_of_events(starts)
    root.mkdir(parents=True, exist_ok=True)
    (root / "slots.txt").write_text("".join(f"{s:%Y%m%d%H%M}\n" for s in slots))
    print(f"{len(starts)} cases -> {len(slots)} slots ({slots[0]} .. {slots[-1]}) -> {root / 'slots.txt'}")


def cmd_fetch(root: Path, grid_path: Path, workers: int) -> None:
    slots = [dt.datetime.strptime(s, "%Y%m%d%H%M") for s in (root / "slots.txt").read_text().split()]
    todo = [s for s in slots if not out_path(root, s).exists()]
    xr, yr = grid_angles(json.loads(grid_path.read_text()))
    print(f"{len(slots)} slots, {len(todo)} to fetch, {workers} workers", flush=True)
    failed = (root / "failed.csv").open("a")
    t0, done = time.time(), 0

    def work(slot: dt.datetime) -> str:
        bt, sat = fetch_slot(slot, xr, yr)
        p = out_path(root, slot)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, bt=bt, sat=np.int8(sat))
        tmp.replace(p)
        return f"{slot:%Y%m%d%H%M}"

    with ThreadPoolExecutor(workers) as ex:
        futures = {ex.submit(work, s): s for s in todo}
        for fut in as_completed(futures):
            slot = futures[fut]
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001 - record and go on; `fetch` again retries the failures
                failed.write(f"{slot:%Y%m%d%H%M},{type(e).__name__}: {str(e)[:300]}\n")
                failed.flush()
            done += 1
            if done % 200 == 0 or done == len(todo):
                rate = done / (time.time() - t0)
                print(f"{dt.datetime.utcnow():%H:%M:%S}Z {done}/{len(todo)}  {rate:.2f} slot/s  "
                      f"eta {(len(todo) - done) / max(rate, 1e-9) / 3600:.1f} h", flush=True)
    failed.close()


def cmd_check(root: Path) -> None:
    slots = (root / "slots.txt").read_text().split()
    have = [s for s in slots if out_path(root, dt.datetime.strptime(s, "%Y%m%d%H%M")).exists()]
    print(f"{len(have)}/{len(slots)} slots on disk")
    stats: dict[int, list] = {8: [], 9: []}
    for s in have[:: max(1, len(have) // 400)]:
        z = np.load(out_path(root, dt.datetime.strptime(s, "%Y%m%d%H%M")))
        k = decode(z["bt"])
        stats[int(z["sat"])].append([np.nanmean(k[i]) for i in range(len(BANDS))] + [np.mean(z["bt"] == 0)])
    for sat, rows in stats.items():
        if rows:
            m = np.nanmean(np.array(rows), axis=0)
            print(f"H{sat}: {len(rows)} sampled slots, mean BT " + " ".join(f"C{b} {v:.1f} K" for b, v in
                                                                              zip(BANDS, m[:-1], strict=True))
                  + f", missing {100 * m[-1]:.2f} %")


def cmd_ready(root: Path, need: float) -> int:
    """0 when at least `need` of the slots are on disk and no fetch is running (pid file gone or dead), else 1: the
    queue's satellite jobs must not train on a half-downloaded archive."""
    pid = root / "fetch.pid"
    if pid.exists():
        try:
            import os

            os.kill(int(pid.read_text().split()[0]), 0)
            print("a fetch is still running")
            return 1
        except (ProcessLookupError, ValueError):
            pass
    slots = (root / "slots.txt").read_text().split()
    have = sum(out_path(root, dt.datetime.strptime(s, "%Y%m%d%H%M")).exists() for s in slots)
    print(f"{have}/{len(slots)} slots on disk ({100 * have / len(slots):.2f} %, need {100 * need:.1f} %)")
    return 0 if have >= need * len(slots) else 1


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("slots")
    s.add_argument("root", type=Path)
    s.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    f = sub.add_parser("fetch")
    f.add_argument("root", type=Path)
    f.add_argument("--grid", type=Path, default=DEFAULT_GRID)
    f.add_argument("--workers", type=int, default=16)
    c = sub.add_parser("check")
    c.add_argument("root", type=Path)
    r = sub.add_parser("ready")
    r.add_argument("root", type=Path)
    r.add_argument("--need", type=float, default=0.99)
    a = p.parse_args(argv)
    if a.cmd == "slots":
        cmd_slots(a.root, a.events)
    elif a.cmd == "fetch":
        cmd_fetch(a.root, a.grid, a.workers)
    elif a.cmd == "ready":
        return cmd_ready(a.root, a.need)
    else:
        cmd_check(a.root)
    return 0


if __name__ == "__main__":
    sys.exit(main())

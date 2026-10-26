"""Turn Vaisala IRIS radar data (RAW volumes and Cartesian products) into NowcastNet samples.

Three resumable steps:

  frames  Read IRIS files from directories or .rar/.zip archives (unpacked chunk-wise in RAM),
          grid every usable horizontal map onto a radar-centred SIZE x SIZE grid (azimuthal
          equidistant, RES km/pixel), convert to rain rate and write one PNG per 10-minute slot:
              OUT/frames/<stream>/<YYYYMMDD>/<YYYYMMDDHHMM>.png
          Per-frame statistics go to OUT/index/<stream>.csv, the grid to OUT/grid.json, files
          that are not usable to OUT/index/ignored.csv (counts per reason).
  hybrid  Combine the frames of <site>_<task>_ppi and _cmax into <site>_<task>_hyb: a surface-rain proxy
          in the spirit of MRMS's seamless hybrid scan (the lowest sweep wherever it has coverage, its
          no-data holes - the blanked 0.5 deg sector - filled from the column maximum).
  events  Group 29 consecutive slots into NowcastNet samples, as directories of symlinks:
              OUT/events/<stream>/<event>/<event>-00..28.png
          Point `dataset_path` of the inference config at OUT/events/<stream>.

<stream> is "<site>_<task>_<field>", e.g. NHB_CD1_cmax. What each IRIS file type becomes, decided
from its header (product type + data type), not from the file extension:

  RAW volume (DBZH)          -> cmax (max over sweeps) and ppi (sweep closest to --elevation)
  MAX product, dBZ           -> cmax
  PPI product, dBZ           -> ppi
  CAPPI product, dBZ         -> cappi  (lowest level)
  CAPPI product, rain rate   -> rate   (lowest level, already mm/h: no Z-R)
  PPI product, velocity      -> vel    (radial velocity, m/s; also from RAW VRADH at --elevation)
  anything else (CAPPI shear, RAIN1 accumulations, VAD, TRACK, RHI, BEAM, ...)
                             -> not a horizontal map: counted in ignored.csv
Velocity with a Nyquist velocity below 10 m/s (e.g. the 300 Hz long-range task) is skipped: too folded.

Reflectivity maps are cleaned of radial interference (RLAN and other emitters, frequent in 2021-05/06)
before conversion, see remove_interference(); --no-qc keeps it. Index columns qc_rays / qc_removed
tell how many rays were flagged and how many echo pixels removed.

PNG encoding matches nowcastnet.datasets.RadarDataset: uint16 = round((R[mm/h] + 3) * 10),
0 = outside radar coverage. Velocity frames (*_vel) use uint16 = round((v[m/s] + 100) * 100), 0 = no
echo / not scanned, and their index columns mean: cov20 = fraction with an echo, cov35 = fraction with
|v| >= 10 m/s, max_dbz = max |v|, mean_rain = mean |v|. Times are UTC, from the file name
(<site><yymmddHHMMSS>.<ext>).

Usage (on the GPU host, inside ~/radar-tools/.venv):
  python tools/radar_prep.py frames OUT SRC [SRC ...] [--tasks all] [--fields all] [--workers 8]
  python tools/radar_prep.py hybrid OUT [--workers 8]
  python tools/radar_prep.py events OUT [--stream all] [--stride 3] [--min-rainy 20]

Requires numpy, opencv-python-headless, xradar, wradlib; RAR/7z archives also need the official
7-Zip binary `7zz` (~/radar-tools/bin/7zz, on PATH, or $SEVENZIP).
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import functools
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import warnings
import zipfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

FILE_RE = re.compile(r"^([A-Z]{3})(\d{12})\.([A-Z0-9]{3})", re.IGNORECASE)
ARCHIVE_SUFFIXES = {".rar", ".zip", ".7z"}
SLOT_MINUTES = 10
EVENT_LENGTH = 29  # RadarDataset always loads 29 frames per sample
FIELDS = ("cmax", "ppi", "cappi", "rate", "vel")
MIN_NYQUIST = 10.0  # m/s; below this the radial velocity is too folded to be useful
INDEX_FIELDS = ["slot", "png", "source", "kind", "valid_frac", "cov20", "cov35", "max_dbz", "mean_rain",
                "qc_rays", "qc_removed"]
SHM = "/dev/shm" if os.path.isdir("/dev/shm") else None

# IRIS product_hdr layout (little endian): product_configuration starts at byte 12
PRODUCT_TYPES = dict(enumerate(  # IRIS programmer's manual, product type codes
    "NULL PPI RHI CAPPI CROSS TOPS TRACK RAIN1 RAINN VVP VIL SHEAR WARN CATCH RTI RAW MAX USER USERV "
    "OTHER STATUS SLINE WIND BEAM TEXT FCAST NDOP IMAGE COMP TDWR GAGE DWELL SRI BASE HMAX VAD".split()))
REFLECTIVITY = {"DB_DBZ", "DB_DBZ2", "DB_DBT", "DB_DBT2"}
RAIN_RATE = {"DB_RAINRATE2"}
VELOCITY = {"DB_VEL"}
MIN_RAYS = 280  # a complete sweep has 360 rays (the 0.5 deg one ~309: blanked sector)


def parse_header(head: bytes) -> dict:
    from xradar.io.backends.iris import SIGMET_DATA_TYPES

    ptype, = struct.unpack("<H", head[24:26])
    dtype, = struct.unpack("<H", head[142:144])
    return {
        "product": PRODUCT_TYPES.get(ptype, f"type{ptype}"),
        "name": head[74:86].decode("ascii", errors="replace").strip(),
        "task": head[86:98].decode("ascii", errors="replace").strip().upper() or "NA",
        "dtype": SIGMET_DATA_TYPES.get(dtype, {}).get("name", f"dtype{dtype}"),
    }


def fields_for(h: dict) -> tuple[list[str], str | None]:
    """Fields a file can provide, or the reason it is not usable."""
    p, d = h["product"], h["dtype"]
    if p == "RAW":
        return ["cmax", "ppi", "vel"], None
    if p == "PPI" and d in VELOCITY:
        return ["vel"], None
    if p == "MAX" and d in REFLECTIVITY:
        return ["cmax"], None
    if p == "PPI" and d in REFLECTIVITY:
        return ["ppi"], None
    if p == "CAPPI" and d in REFLECTIVITY:
        return ["cappi"], None
    if p == "CAPPI" and d in RAIN_RATE:
        return ["rate"], None
    return [], f"{p} {d}"


# ---------------------------------------------------------------------------- grid + conversion


def target_grid(size: int, res_km: float) -> tuple[np.ndarray, np.ndarray]:
    """x (east) and y (north) of pixel centres in km; row 0 is the northern edge."""
    c = (np.arange(size) + 0.5 - size / 2) * res_km
    return np.meshgrid(c, -c)


def dbz_to_rain(dbz: np.ndarray, cfg: dict) -> np.ndarray:
    z = np.minimum(dbz, cfg["max_dbz"])
    rain = (10 ** (z / 10) / cfg["zr_a"]) ** (1 / cfg["zr_b"])
    rain[dbz < cfg["min_dbz"]] = 0
    return rain  # NaN stays NaN (no coverage)


def rain_to_dbz(rain: np.ndarray, cfg: dict) -> np.ndarray:
    """Equivalent reflectivity of a rain-rate product, only used for the statistics."""
    with np.errstate(divide="ignore"):
        return np.where(rain > 0, 10 * np.log10(cfg["zr_a"] * rain ** cfg["zr_b"]), -32.0)


def rain_to_png(rain: np.ndarray) -> np.ndarray:
    png = np.round((rain + 3) * 10)
    png[np.isnan(rain)] = 0
    return np.clip(png, 0, 65535).astype(np.uint16)


@functools.lru_cache(maxsize=4)
def polar_lookup(size: int, res_km: float, n_az: int = 360):
    """Grid <-> polar (1 deg x res) lookups: remap maps for grid->polar and (ray, range bin) of each pixel."""
    r = np.arange(1, int(size / 2 * np.sqrt(2))) * res_km
    az = np.radians(np.arange(n_az) + 0.5)
    col = (size / 2 + np.outer(np.sin(az), r) / res_km - 0.5).astype(np.float32)
    row = (size / 2 - np.outer(np.cos(az), r) / res_km - 0.5).astype(np.float32)
    x, y = target_grid(size, res_km)
    ray = (np.degrees(np.arctan2(x, y)) % 360).astype(int) % n_az
    rbin = np.clip(np.round(np.hypot(x, y) / res_km).astype(int) - 1, 0, len(r) - 1)
    return r, col, row, ray, rbin, np.maximum(np.hypot(x, y), res_km)


def remove_interference(dbz: np.ndarray, size: int, res_km: float, echo_dbz: float = 10.0):
    """Remove radial interference (RLAN and other emitters); returns (dbz, flagged rays, removed pixels).

    A constant-power emitter shows up as rays whose echo follows dBZ = a + b*20log10(r) with b ~ 1;
    rain does not. Rays with enough echo beyond 40 km, slope 0.5-1.6, correlation >= 0.75 and residual
    std <= 5 dB are flagged and their echo within 6 dB of the fitted line removed. Then weak (< 30 dBZ)
    echo only 1-3 degrees wide (thin spokes) beyond 30 km is removed. Tuned on Nha Be 2020-2021: the
    interference wedges of 2021-05/06 drop from ~36 % to ~3 % of the area, rain stays (< 1 % change).
    """
    import cv2

    r, col, row, ray, rbin, rp = polar_lookup(size, res_km)
    pol = cv2.remap(np.nan_to_num(dbz, nan=-99).astype(np.float32), col, row, cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=-99)
    valid, echo_all = pol > -90, pol >= echo_dbz
    lr = 20 * np.log10(r)
    a, b = np.full(len(pol), np.nan), np.full(len(pol), np.nan)
    for i in range(len(pol)):
        sel = valid[i] & (r >= 40)
        echo = sel & echo_all[i]
        if sel.sum() < 60 or echo.sum() < max(0.25 * sel.sum(), 30):
            continue
        bb, aa = np.polyfit(lr[echo], pol[i][echo], 1)
        if (0.5 <= bb <= 1.6 and np.corrcoef(lr[echo], pol[i][echo])[0, 1] >= 0.75
                and np.std(pol[i][echo] - (aa + bb * lr[echo])) <= 5):
            a[i], b[i] = aa, bb
    out = dbz.copy()
    flagged = ~np.isnan(a)
    if flagged.any():
        line = a[ray] + b[ray] * 20 * np.log10(rp)
        out[flagged[ray] & (dbz >= echo_dbz) & (np.abs(dbz - line) <= 6)] = -32.0
        echo_all = cv2.remap(np.nan_to_num(out, nan=-99).astype(np.float32), col, row, cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=-99)
        pol, echo_all = echo_all, echo_all >= echo_dbz
    side = np.roll(echo_all, 2, axis=0) | np.roll(echo_all, -2, axis=0)
    thin = echo_all & ~side & (pol < 30) & (r[None, :] >= 30)
    out[thin[ray, rbin] & (out >= echo_dbz)] = -32.0
    return out, int(flagged.sum()), int(((dbz >= echo_dbz) & ~(out >= echo_dbz)).sum())


def vel_to_png(v: np.ndarray) -> np.ndarray:
    png = np.round((v + 100) * 100)
    png[np.isnan(v)] = 0
    return np.clip(png, 1, 65535).astype(np.uint16) * ~np.isnan(v)


def vel_stats(v: np.ndarray, covered: np.ndarray) -> dict:
    n = max(int(covered.sum()), 1)
    echo = ~np.isnan(v)
    return {"valid_frac": round(n / v.size, 4), "cov20": round(float(echo.sum()) / n, 5),
            "cov35": round(float((np.abs(v) >= 10).sum()) / n, 5),
            "max_dbz": round(float(np.nanmax(np.abs(v))) if echo.any() else 0.0, 1),
            "mean_rain": round(float(np.nanmean(np.abs(v))) if echo.any() else 0.0, 3)}


def frame_stats(dbz: np.ndarray, rain: np.ndarray) -> dict:
    valid = ~np.isnan(dbz)
    n = max(int(valid.sum()), 1)
    return {
        "valid_frac": round(n / dbz.size, 4),
        "cov20": round(float((dbz >= 20).sum()) / n, 5),
        "cov35": round(float((dbz >= 35).sum()) / n, 5),
        "max_dbz": round(float(np.nanmax(dbz)) if valid.any() else -32.0, 1),
        "mean_rain": round(float(np.nanmean(rain)) if valid.any() else 0.0, 4),
    }


# ---------------------------------------------------------------------------- IRIS readers


class LowNyquist(Exception):
    """Radial velocity too folded to be useful (see MIN_NYQUIST)."""


def nyquist(product_end: dict) -> float:
    return product_end["wavelength"] / 1e4 * product_end["prf"] / 4  # wavelength in 1/100 cm -> m


def check_product_size(path: str) -> None:
    """Reject truncated Cartesian products: xradar's record reader loops forever on them.

    Size = 640-byte product header + x * y * z values of the header's data type.
    """
    from xradar.io.backends.iris import SIGMET_DATA_TYPES

    with open(path, "rb") as fh:
        head = fh.read(160)
    if len(head) < 160:
        raise ValueError(f"truncated product: {len(head)} bytes")
    nx, ny, nz = struct.unpack("<3i", head[112:124])
    dtype, = struct.unpack("<H", head[142:144])
    itemsize = np.dtype(SIGMET_DATA_TYPES.get(dtype, {}).get("dtype", "uint8")).itemsize
    want, have = 640 + nx * ny * max(nz, 1) * itemsize, os.path.getsize(path)
    if have < want:
        raise ValueError(f"truncated product: {have} of {want} bytes")


def grid_product(path: str, x: np.ndarray, y: np.ndarray, velocity: bool = False):
    """Cartesian product (PPI / MAX / CAPPI) -> (values on the target grid, covered mask, lat, lon).

    Velocity is decoded from the raw bytes: wradlib maps byte 0 (no echo) to 0 m/s, like a real 0.
    """
    from wradlib.io.iris import IrisCartesianProductFile

    check_product_size(path)
    p = IrisCartesianProductFile(path, rawdata=velocity)
    pc, pe = p.product_hdr["product_configuration"], p.product_hdr["product_end"]
    data = p.data[0] if isinstance(p.data, dict) else p.data
    img = np.asarray(data, dtype=np.float32).reshape(-1, pc["y_size"], pc["x_size"])[0]  # lowest level
    side = pc["product_specific_info"].get("side_panels_num_pixels", 0) if p.product_type == "MAX" else 0
    n = pc["x_size"] - side  # MAX: main panel is the top-left n x n block, side panels right/bottom
    img = img[:n, :n]
    if velocity:
        nyq = nyquist(pe)
        if nyq < MIN_NYQUIST:
            raise LowNyquist(f"{nyq:.1f}")
        raw, img = img, (img - 128) / 127 * nyq
        covered_src = raw != 255  # 255 = not scanned
        img[(raw == 0) | (raw == 255)] = np.nan  # 0 = no echo
    scale_km = pc["x_scale"] / 1e5
    col = np.floor(x / scale_km + n / 2).astype(int)
    row = np.floor(-y / scale_km + n / 2).astype(int)
    ok = (col >= 0) & (col < n) & (row >= 0) & (row < n)
    out = np.full(x.shape, np.nan, np.float32)
    out[ok] = img[row[ok], col[ok]]
    covered = np.zeros(x.shape, bool)
    covered[ok] = covered_src[row[ok], col[ok]] if velocity else True
    return out, covered, pe["latitude"], pe["longitude"]


def grid_sweep(elev, az, rng, z, s_km, az_t, max_gap_deg=1.0, no_echo=-32.0):
    """One polar sweep -> values on the target grid (nearest ray/gate). NaN outside coverage,
    `no_echo` where covered but without echo (dBZ: -32; velocity: NaN)."""
    order = np.argsort(az)
    az_s, z = az[order], z[order]
    i = np.searchsorted(az_s, az_t)
    lo, hi = (i - 1) % len(az_s), i % len(az_s)
    d_lo = np.abs((az_t - az_s[lo] + 180) % 360 - 180)
    d_hi = np.abs((az_s[hi] - az_t + 180) % 360 - 180)
    ray = np.where(d_lo <= d_hi, lo, hi)
    dr = float(rng[1] - rng[0])
    gate = np.floor((s_km * 1000 / np.cos(np.radians(elev)) - (rng[0] - dr / 2)) / dr).astype(int)
    ok = (np.minimum(d_lo, d_hi) <= max_gap_deg) & (gate >= 0) & (gate < len(rng))
    out = np.full(s_km.shape, np.nan, np.float32)
    vals = z[ray[ok], gate[ok]]
    out[ok] = np.where(np.isnan(vals), no_echo, vals)
    return out, ok


def grid_raw(path: str, elevation: float, x: np.ndarray, y: np.ndarray, velocity: bool):
    """RAW volume -> ({"cmax": dBZ, "ppi": dBZ[, "vel": m/s]}, covered mask, lat, lon) on the target grid.

    Sweeps are read one by one (open_iris_datatree fails on aborted volumes, whose unfinished
    sweeps have a ray or two and garbage times); a volume with an incomplete sweep is rejected.
    Raises LowNyquist after the reflectivity maps when velocity is asked but too folded.
    """
    import xarray as xr
    from xradar.io.backends.iris import IrisRawFile

    s_km, az_t = np.hypot(x, y), np.degrees(np.arctan2(x, y)) % 360
    head = IrisRawFile(path, loaddata=False)
    sweeps, lat, lon = [], None, None
    for s in range(head.nsweeps):
        ds = xr.open_dataset(path, engine="iris", group=f"sweep_{s}", decode_times=False)
        if ds.sizes["azimuth"] < MIN_RAYS:
            raise ValueError(f"incomplete volume: sweep_{s} has {ds.sizes['azimuth']} rays")
        var = "DBZH" if "DBZH" in ds else "DBTH"
        lat, lon = float(ds.latitude), float(ds.longitude)
        vel = ds["VRADH"].values if "VRADH" in ds else None
        sweeps.append((float(ds.sweep_fixed_angle), ds.azimuth.values, ds.range.values, ds[var].values, vel))
    if not sweeps:
        raise ValueError("no sweeps")
    grids = [grid_sweep(e, a, r, z, s_km, az_t)[0] for e, a, r, z, _ in sweeps]
    nearest = min(range(len(sweeps)), key=lambda i: abs(sweeps[i][0] - elevation))
    maps = {"cmax": np.fmax.reduce(grids), "ppi": grids[nearest]}
    covered = ~np.isnan(grids[nearest])
    if velocity:
        e, a, r, _, v = sweeps[nearest]
        nyq = nyquist(head.product_hdr["product_end"])
        if v is None or nyq < MIN_NYQUIST:
            raise LowNyquist(f"{nyq:.1f}", maps, covered, lat, lon)
        v = np.where(np.abs(v) <= 100, v, np.nan)  # -327.68 = no data
        maps["vel"] = grid_sweep(e, a, r, v, s_km, az_t, no_echo=np.nan)[0]
    return maps, covered, lat, lon


FILE_TIMEOUT = 120  # s per file; a normal one takes < 2 s


def _timeout(signum, frame):
    raise TimeoutError(f"no result after {FILE_TIMEOUT} s")


def make_frames(job: dict) -> dict:
    """Worker: one IRIS file -> one PNG per requested field; returns their index rows."""
    import cv2

    cfg, tmp = job["cfg"], None
    signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(FILE_TIMEOUT)  # last line of defence against files that hang the readers
    try:
        path = job.get("path")
        if path is None:  # archive member: parsers want a file, keep it in RAM-backed /dev/shm
            fd, tmp = tempfile.mkstemp(dir=SHM, prefix="radar_prep_", suffix=".iris")
            with os.fdopen(fd, "wb") as fh:
                fh.write(job["data"])
            path = tmp
        x, y = target_grid(cfg["size"], cfg["res_km"])
        fields = [f["field"] for f in job["fields"]]
        low_nyquist = None
        if job["product"] == "RAW":
            try:
                maps, covered, lat, lon = grid_raw(path, cfg["elevation"], x, y, velocity="vel" in fields)
            except LowNyquist as e:  # keep the reflectivity, drop the velocity
                low_nyquist, (maps, covered, lat, lon) = e.args[0], e.args[1:]
        else:
            img, covered, lat, lon = grid_product(path, x, y, velocity=fields[0] == "vel")
            if fields[0] == "rate":
                img[img >= 10000] = np.nan  # 13420 = no data; the rest is already mm/h
            elif fields[0] != "vel":
                img[img >= 95] = np.nan  # 95.5 dBZ = not scanned
            maps = {fields[0]: img}
        rows = []
        for f in job["fields"]:
            if f["field"] not in maps:
                continue
            m = maps[f["field"]]
            qc = {"qc_rays": 0, "qc_removed": 0}
            if f["field"] == "vel":
                png, stats = vel_to_png(m), vel_stats(m, covered)
            else:
                if f["field"] == "rate":
                    rain, dbz = m, rain_to_dbz(m, cfg)
                    dbz[np.isnan(m)] = np.nan
                else:
                    dbz = m
                    if cfg["qc"]:
                        dbz, qc["qc_rays"], qc["qc_removed"] = remove_interference(m, cfg["size"], cfg["res_km"])
                    rain = dbz_to_rain(dbz, cfg)
                png, stats = rain_to_png(rain), frame_stats(dbz, rain)
            out = Path(f["png"])
            out.parent.mkdir(parents=True, exist_ok=True)
            part = out.with_suffix(".part.png")
            if not cv2.imwrite(str(part), png):
                raise OSError(f"cannot write {part}")
            part.replace(out)
            row = {"slot": job["slot"], "png": f["png_rel"], "source": job["name"], "kind": job["product"]}
            rows.append((f["stream"], row | stats | qc))
        return {"rows": rows, "lat": lat, "lon": lon, "low_nyquist": low_nyquist, "task": job["task"]}
    except LowNyquist as e:
        return {"rows": [], "low_nyquist": e.args[0], "task": job["task"], "lat": None, "lon": None}
    except Exception as e:  # noqa: BLE001 - one bad file must not stop a 230 GB run
        return {"error": f"{type(e).__name__}: {e}", "name": job["name"]}
    finally:
        signal.alarm(0)
        if tmp:
            os.unlink(tmp)


# ---------------------------------------------------------------------------- sources


def find_7zz() -> str:
    for c in (os.environ.get("SEVENZIP"), str(Path.home() / "radar-tools/bin/7zz"), shutil.which("7zz")):
        if c and os.access(c, os.X_OK):
            return c
    sys.exit("RAR needs the official 7-Zip binary (7zz, from https://www.7-zip.org); set SEVENZIP=/path/to/7zz")


def iter_7z(src: Path, chunk: int = 500):
    """Extract an archive in chunks into RAM (/dev/shm), yield each member's bytes, then delete.

    Ubuntu's `7z` has no RAR codec and libarchive mis-reads some RAR5 blocks, hence 7zz.
    """
    exe = find_7zz()
    listing = subprocess.run([exe, "l", "-slt", "-ba", str(src)], capture_output=True, text=True, check=True).stdout
    members = [line[7:] for line in listing.splitlines()
               if line.startswith("Path = ") and FILE_RE.match(os.path.basename(line[7:]))]
    for i in range(0, len(members), chunk):
        tmp = tempfile.mkdtemp(dir=SHM, prefix="radar_prep_")
        try:
            listfile = Path(tmp) / "members.txt"
            listfile.write_text("\n".join(members[i:i + chunk]) + "\n")
            r = subprocess.run([exe, "x", "-y", "-bso0", "-bsp0", f"-o{tmp}/x", str(src), f"@{listfile}"],
                               capture_output=True, text=True)
            if r.returncode != 0:  # keep whatever was extracted; bad members are simply missing
                print(f"WARNING 7zz exit {r.returncode} on {src.name} chunk {i // chunk}: "
                      f"{r.stderr.strip()[-300:]}", flush=True)
            for m in members[i:i + chunk]:
                f = Path(tmp) / "x" / m
                if f.is_file():
                    yield f.name, None, f.read_bytes()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def iter_files(src: Path):
    """Yield (name, path, data) for IRIS files in a directory tree or an archive (never extracted to disk)."""
    if src.is_file() and src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src) as zf:
            for info in zf.infolist():
                name = os.path.basename(info.filename)
                if not info.is_dir() and FILE_RE.match(name):
                    yield name, None, zf.read(info)
        return
    if src.is_file() and src.suffix.lower() in ARCHIVE_SUFFIXES:
        yield from iter_7z(src)
        return
    if src.is_file():
        if FILE_RE.match(src.name):
            yield src.name, str(src), None
        return
    for p in sorted(src.rglob("*")):
        if p.is_file() and p.suffix.lower() in ARCHIVE_SUFFIXES:
            yield from iter_files(p)
        elif p.is_file() and FILE_RE.match(p.name):
            yield p.name, str(p), None


def load_index(out: Path) -> dict[str, dict[str, dict]]:
    index = {}
    for f in (out / "index").glob("*.csv"):
        if f.name == "ignored.csv":
            continue
        with open(f, newline="") as fh:
            index[f.stem] = {r["slot"]: r for r in csv.DictReader(fh)}
    return index


# ---------------------------------------------------------------------------- frames command


def cmd_frames(args) -> None:
    out = Path(args.out).resolve()
    missing = [s for s in args.sources if not s.strip() or not Path(s).exists()]
    if missing:
        sys.exit(f"sources not found: {missing}")
    (out / "index").mkdir(parents=True, exist_ok=True)
    cfg = {k: getattr(args, k) for k in ("size", "res_km", "elevation", "zr_a", "zr_b", "min_dbz", "max_dbz", "qc")}
    grid_file = out / "grid.json"
    if grid_file.exists():
        old = json.loads(grid_file.read_text())
        changed = {k: (old.get(k), v) for k, v in cfg.items() if old.get(k) != v}
        if changed:
            sys.exit(f"{grid_file} was made with different settings {changed}; use another OUT directory")
    tasks = None if args.tasks.lower() == "all" else {t.strip().upper() for t in args.tasks.split(",")}
    fields = set(FIELDS) if args.fields == "all" else {f.strip() for f in args.fields.split(",")}
    if fields - set(FIELDS):
        sys.exit(f"unknown fields {fields - set(FIELDS)}; choose from {FIELDS}")
    index = load_index(out)
    no_vel_file = out / "index" / "no_vel_tasks.json"  # tasks whose velocity is too folded: not retried
    no_vel = json.loads(no_vel_file.read_text()) if no_vel_file.exists() else {}
    writers, handles, seen = {}, {}, set()
    counts = collections.Counter()
    ignored = collections.Counter()
    site = None
    t0 = last_report = time.time()

    def log_error(what: str, err: str) -> None:
        counts["errors"] += 1
        with open(out / "index" / "errors.log", "a") as fh:
            fh.write(f"{what}\t{err}\n")

    def write_row(stream: str, row: dict) -> None:
        if stream not in writers:
            f = out / "index" / f"{stream}.csv"
            handles[stream] = open(f, "a", newline="")
            writers[stream] = csv.DictWriter(handles[stream], fieldnames=INDEX_FIELDS)
            if f.stat().st_size == 0:
                writers[stream].writeheader()
        writers[stream].writerow(row)
        handles[stream].flush()

    def guarded(files, src):
        try:
            yield from files
        except Exception as e:  # noqa: BLE001 - unreadable archive/dir: log it, go on with the next source
            print(f"ERROR reading {src}: {type(e).__name__}: {e}", flush=True)
            log_error(src, f"{type(e).__name__}: {e}")

    def collect(fut) -> None:
        nonlocal site
        r = fut.result()
        if "error" in r:
            log_error(r["name"], r["error"])
            return
        if r.get("low_nyquist") and r["task"] not in no_vel:
            no_vel[r["task"]] = float(r["low_nyquist"])
            no_vel_file.write_text(json.dumps(no_vel, indent=2))
            print(f"  task {r['task']}: Nyquist {r['low_nyquist']} m/s < {MIN_NYQUIST}, no velocity frames", flush=True)
        for stream, row in r["rows"]:
            counts["frames"] += 1
            write_row(stream, row)
        # some products (the velocity PPIs from 2021-08) carry garbage coordinates in their header; gridding
        # never uses them (products are centred on the image), so only sane values are checked
        if r["lat"] is None or not (-90 <= r["lat"] <= 90 and -180 <= r["lon"] <= 180):
            return
        if site is None:
            site = (r["lat"], r["lon"])
            if not grid_file.exists():
                grid_file.write_text(json.dumps(cfg | {
                    "projection": "azimuthal equidistant, centred on the radar",
                    "lat_0": r["lat"], "lon_0": r["lon"],
                    "rows": "row 0 = north edge; x east, y north; pixel centre = ((i + 0.5 - size/2) * res_km)",
                    "encoding": "uint16 PNG = round((rain_mm_per_h + 3) * 10); 0 = no coverage",
                }, indent=2))
        elif abs(r["lat"] - site[0]) > 0.01 or abs(r["lon"] - site[1]) > 0.01:
            counts["site_mismatch"] += 1
            if counts["site_mismatch"] <= 5:
                print(f"WARNING {r['rows'][0][1]['source']}: radar at {r['lat']:.4f},{r['lon']:.4f} "
                      "differs from grid centre", flush=True)

    pending = set()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for src in args.sources:
            print(f"== {src}", flush=True)
            for name, path, data in guarded(iter_files(Path(src)), src):
                counts["files"] += 1
                try:
                    h = parse_header(data[:160] if data is not None else open(path, "rb").read(160))
                except Exception as e:  # noqa: BLE001 - vanished / truncated file
                    log_error(name, f"header: {type(e).__name__}: {e}")
                    continue
                usable, why = fields_for(h)
                if why:
                    ignored[why] += 1
                    continue
                if tasks is not None and h["task"] not in tasks:
                    ignored[f"task {h['task']} not selected"] += 1
                    continue
                m = FILE_RE.match(name)
                t = dt.datetime.strptime(m.group(2), "%y%m%d%H%M%S")
                t -= dt.timedelta(minutes=t.minute % SLOT_MINUTES, seconds=t.second)
                slot = t.strftime("%Y%m%d%H%M")
                todo = []
                for field in usable:
                    if field not in fields or (field == "vel" and h["task"] in no_vel):
                        continue
                    stream = f"{m.group(1).upper()}_{h['task']}_{field}"
                    png_rel = f"frames/{stream}/{slot[:8]}/{slot}.png"
                    if (stream, slot) in seen or (slot in index.get(stream, {}) and (out / png_rel).exists()):
                        counts["skipped"] += 1  # duplicate timestamp, or done in an earlier run
                        continue
                    seen.add((stream, slot))
                    todo.append({"field": field, "stream": stream, "png": str(out / png_rel), "png_rel": png_rel})
                if not todo:
                    continue
                job = {"cfg": cfg, "name": name, "path": path, "data": data, "product": h["product"],
                       "task": h["task"], "slot": slot, "fields": todo}
                pending.add(pool.submit(make_frames, job))
                if len(pending) >= args.workers * 4:  # bound memory: archives are read lazily
                    finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in finished:
                        collect(fut)
                if time.time() - last_report > 60:
                    last_report = time.time()
                    rate = counts["frames"] / max(last_report - t0, 1e-6)
                    print(f"  {dict(counts)}  {rate:.1f} frames/s", flush=True)
        for fut in wait(pending).done:
            collect(fut)
    for h in handles.values():
        h.close()

    old = {}
    ign_file = out / "index" / "ignored.csv"
    if ign_file.exists():
        with open(ign_file, newline="") as fh:
            old = {r["reason"]: int(r["files"]) for r in csv.DictReader(fh)}
    with open(ign_file, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["reason", "files"])
        for reason, n in sorted((collections.Counter(old) + ignored).items()):
            w.writerow([reason, n])
    print(f"finished in {time.time() - t0:.0f}s: {dict(counts)}")
    print(f"not reflectivity maps (this run): {dict(ignored)}")
    if counts["errors"]:
        print(f"see {out / 'index' / 'errors.log'}")


# ---------------------------------------------------------------------------- hybrid command


def hybrid_png(ppi: np.ndarray, cmax: np.ndarray | None) -> np.ndarray:
    """PNG-encoded surface-rain proxy: the low sweep (ppi) where it has coverage (PNG > 0), its no-data
    holes taken from the column maximum. Not a true next-tilt fill: inside the hole it reads high."""
    return ppi if cmax is None else np.where(ppi > 0, ppi, cmax)


def read_rain(path: str) -> np.ndarray:
    """PNG frame -> rain rate in mm/h, NaN outside coverage."""
    import cv2

    png = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if png is None:
        raise OSError(f"cannot read {path}")
    rain = np.maximum(png.astype(np.float32) / 10 - 3, 0)
    rain[png == 0] = np.nan
    return rain


def make_hybrid(job: dict) -> dict:
    """Worker: one slot's ppi (+ cmax) PNG -> hybrid PNG; returns its index row."""
    import cv2

    try:
        ppi = cv2.imread(job["ppi"], cv2.IMREAD_UNCHANGED)
        cmax = cv2.imread(job["cmax"], cv2.IMREAD_UNCHANGED) if job["cmax"] else None
        if ppi is None or (job["cmax"] and cmax is None):
            raise OSError(f"cannot read {job['ppi']} / {job['cmax']}")
        png = hybrid_png(ppi, cmax)
        rain = np.maximum(png.astype(np.float32) / 10 - 3, 0)
        rain[png == 0] = np.nan
        dbz = rain_to_dbz(rain, job["cfg"])
        dbz[png == 0] = np.nan
        out = Path(job["png"])
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_suffix(".part.png")
        if not cv2.imwrite(str(part), png):
            raise OSError(f"cannot write {part}")
        part.replace(out)
        return job["row"] | frame_stats(dbz, rain)
    except Exception as e:  # noqa: BLE001 - a failed frame goes to errors.log, the pool goes on
        return {"error": f"{type(e).__name__}: {e}", "name": job["row"]["slot"]}


def cmd_hybrid(args) -> None:
    out = Path(args.out).resolve()
    cfg = json.loads((out / "grid.json").read_text())
    index = load_index(out)
    for ppi_stream in sorted(s for s in index if s.endswith("_ppi")):
        prefix = ppi_stream[: -len("_ppi")]
        cmax_idx, stream = index.get(f"{prefix}_cmax", {}), f"{prefix}_hyb"
        done = index.get(stream, {})
        jobs = []
        for slot, r in sorted(index[ppi_stream].items()):
            png_rel = f"frames/{stream}/{slot[:8]}/{slot}.png"
            if slot in done and (out / png_rel).exists():
                continue
            c = cmax_idx.get(slot)
            row = {"slot": slot, "png": png_rel, "source": r["source"] + (f"+{c['source']}" if c else ""),
                   "kind": "HYB" if c else "PPI", "qc_rays": r["qc_rays"], "qc_removed": r["qc_removed"]}
            jobs.append({"ppi": str(out / r["png"]), "cmax": str(out / c["png"]) if c else None,
                         "png": str(out / png_rel), "row": row, "cfg": cfg})
        print(f"{stream}: {len(jobs)} frames to make ({len(done)} done)", flush=True)
        if not jobs:
            continue
        f = out / "index" / f"{stream}.csv"
        new_file = not f.exists() or f.stat().st_size == 0
        errors = 0
        with open(f, "a", newline="") as fh, ProcessPoolExecutor(max_workers=args.workers) as pool:
            w = csv.DictWriter(fh, fieldnames=INDEX_FIELDS)
            if new_file:
                w.writeheader()
            for k, row in enumerate(pool.map(make_hybrid, jobs, chunksize=64), 1):
                if "error" in row:
                    errors += 1
                    with open(out / "index" / "errors.log", "a") as eh:
                        eh.write(f"hybrid {row['name']}\t{row['error']}\n")
                    continue
                w.writerow(row)
                if k % 10000 == 0:
                    fh.flush()
                    print(f"  {k}/{len(jobs)}", flush=True)
        print(f"{stream}: done, {errors} errors", flush=True)


# ---------------------------------------------------------------------------- hybrid command


def hybrid_png(ppi: np.ndarray, cmax: np.ndarray | None) -> np.ndarray:
    """PNG-encoded surface-rain proxy: the low sweep (ppi) where it has coverage (PNG > 0), its no-data
    holes taken from the column maximum. Not a true next-tilt fill: inside the hole it reads high."""
    return ppi if cmax is None else np.where(ppi > 0, ppi, cmax)


def make_hybrid(job: dict) -> dict:
    """Worker: one slot's ppi (+ cmax) PNG -> hybrid PNG; returns its index row."""
    import cv2

    try:
        ppi = cv2.imread(job["ppi"], cv2.IMREAD_UNCHANGED)
        cmax = cv2.imread(job["cmax"], cv2.IMREAD_UNCHANGED) if job["cmax"] else None
        if ppi is None or (job["cmax"] and cmax is None):
            raise OSError(f"cannot read {job['ppi']} / {job['cmax']}")
        png = hybrid_png(ppi, cmax)
        rain = np.maximum(png.astype(np.float32) / 10 - 3, 0)
        rain[png == 0] = np.nan
        dbz = rain_to_dbz(rain, job["cfg"])
        dbz[png == 0] = np.nan
        out = Path(job["png"])
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_suffix(".part.png")
        if not cv2.imwrite(str(part), png):
            raise OSError(f"cannot write {part}")
        part.replace(out)
        return job["row"] | frame_stats(dbz, rain)
    except Exception as e:  # noqa: BLE001 - a failed frame goes to errors.log, the pool goes on
        return {"error": f"{type(e).__name__}: {e}", "name": job["row"]["slot"]}


def cmd_hybrid(args) -> None:
    out = Path(args.out).resolve()
    cfg = json.loads((out / "grid.json").read_text())
    index = load_index(out)
    for ppi_stream in sorted(s for s in index if s.endswith("_ppi")):
        prefix = ppi_stream[: -len("_ppi")]
        cmax_idx, stream = index.get(f"{prefix}_cmax", {}), f"{prefix}_hyb"
        done = index.get(stream, {})
        jobs = []
        for slot, r in sorted(index[ppi_stream].items()):
            png_rel = f"frames/{stream}/{slot[:8]}/{slot}.png"
            if slot in done and (out / png_rel).exists():
                continue
            c = cmax_idx.get(slot)
            row = {"slot": slot, "png": png_rel, "source": r["source"] + (f"+{c['source']}" if c else ""),
                   "kind": "HYB" if c else "PPI", "qc_rays": r["qc_rays"], "qc_removed": r["qc_removed"]}
            jobs.append({"ppi": str(out / r["png"]), "cmax": str(out / c["png"]) if c else None,
                         "png": str(out / png_rel), "row": row, "cfg": cfg})
        print(f"{stream}: {len(jobs)} frames to make ({len(done)} done)", flush=True)
        if not jobs:
            continue
        f = out / "index" / f"{stream}.csv"
        new_file = not f.exists() or f.stat().st_size == 0
        errors = 0
        with open(f, "a", newline="") as fh, ProcessPoolExecutor(max_workers=args.workers) as pool:
            w = csv.DictWriter(fh, fieldnames=INDEX_FIELDS)
            if new_file:
                w.writeheader()
            for k, row in enumerate(pool.map(make_hybrid, jobs, chunksize=64), 1):
                if "error" in row:
                    errors += 1
                    with open(out / "index" / "errors.log", "a") as eh:
                        eh.write(f"hybrid {row['name']}\t{row['error']}\n")
                    continue
                w.writerow(row)
                if k % 10000 == 0:
                    fh.flush()
                    print(f"  {k}/{len(jobs)}", flush=True)
        print(f"{stream}: done, {errors} errors", flush=True)


# ---------------------------------------------------------------------------- events command


def build_events(out: Path, stream: str, index: dict, args) -> None:
    step = dt.timedelta(minutes=SLOT_MINUTES)
    times = {dt.datetime.strptime(s, "%Y%m%d%H%M"): r for s, r in index.items()}
    lo = dt.datetime.strptime(args.start, "%Y-%m-%d") if args.start else min(times)
    hi = dt.datetime.strptime(args.end, "%Y-%m-%d") + dt.timedelta(days=1) if args.end else max(times) + step

    dest = out / "events" / stream
    if dest.exists():
        if not args.overwrite:
            sys.exit(f"{dest} exists; pass --overwrite to rebuild it")
        for d in dest.iterdir():  # only remove what this command creates: symlinks + their dirs
            if d.is_dir() and not d.is_symlink():
                for link in d.iterdir():
                    if link.is_symlink():
                        link.unlink()
                d.rmdir()
        (dest / "events.csv").unlink(missing_ok=True)
    dest.mkdir(parents=True, exist_ok=True)

    rows, t = [], min(times)
    t += dt.timedelta(minutes=(-t.minute) % (SLOT_MINUTES * args.stride))  # align starts to the stride
    while t + step * (EVENT_LENGTH - 1) < hi:
        window = [t + step * i for i in range(EVENT_LENGTH)]
        if t >= lo and all(w in times for w in window):
            covs = [float(times[w]["cov20"]) for w in window]
            valid = [float(times[w]["valid_frac"]) for w in window]
            if sum(c >= args.min_coverage for c in covs) >= args.min_rainy and min(valid) >= 0.5:
                name = t.strftime("%Y%m%d%H%M")
                d = dest / name
                d.mkdir()
                for i, w in enumerate(window):
                    target = out / times[w]["png"]
                    os.symlink(os.path.relpath(target, d), d / f"{name}-{i:02d}.png")
                rows.append({"event": name, "start_utc": t.isoformat(), "mean_cov20": round(np.mean(covs), 4),
                             "max_cov20": round(max(covs), 4)})
        t += step * args.stride
    with open(dest / "events.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["event", "start_utc", "mean_cov20", "max_cov20"])
        w.writeheader()
        w.writerows(rows)
    print(f"{stream}: {len(rows)} events  (frames indexed: {len(times)})  -> {dest}")


def cmd_events(args) -> None:
    out = Path(args.out).resolve()
    index = load_index(out)
    # velocity streams carry no rain: they are viewer-only, never NowcastNet samples
    streams = sorted(s for s in index if not s.endswith("_vel")) if args.stream == "all" else [args.stream]
    for s in streams:
        if not index.get(s):
            sys.exit(f"no frames indexed for stream {s!r} in {out / 'index'} (have: {sorted(index)})")
        build_events(out, s, index[s], args)


# ---------------------------------------------------------------------------- cli


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("frames", help="IRIS files/archives -> one PNG per stream and 10-minute slot")
    f.add_argument("out", help="output root (frames/, index/, grid.json)")
    f.add_argument("sources", nargs="+", help="directories and/or .rar/.zip archives")
    f.add_argument("--tasks", default="all", help="IRIS tasks to keep, comma separated (e.g. CD1), or 'all'")
    f.add_argument("--fields", default="all", help=f"comma separated subset of {','.join(FIELDS)}, or 'all'")
    f.add_argument("--elevation", type=float, default=0.5,
                   help="RAW sweep used for the ppi field (default 0.5, like the PPI products)")
    f.add_argument("--size", type=int, default=512)
    f.add_argument("--res-km", type=float, default=1.0)
    f.add_argument("--zr-a", type=float, default=200.0, help="Z = a R^b (default Marshall-Palmer 200, 1.6)")
    f.add_argument("--zr-b", type=float, default=1.6)
    f.add_argument("--min-dbz", type=float, default=15.0, help="below this: no rain")
    f.add_argument("--max-dbz", type=float, default=55.0, help="cap before Z-R (hail)")
    f.add_argument("--no-qc", dest="qc", action="store_false",
                   help="keep radial interference (default: removed, see remove_interference)")
    f.add_argument("--workers", type=int, default=8)
    f.set_defaults(func=cmd_frames)

    h = sub.add_parser("hybrid", help="<site>_<task>_ppi + _cmax frames -> <site>_<task>_hyb frames")
    h.add_argument("out")
    h.add_argument("--workers", type=int, default=8)
    h.set_defaults(func=cmd_hybrid)

    e = sub.add_parser("events", help="group 29 consecutive slots into NowcastNet samples (symlinks)")
    e.add_argument("out")
    e.add_argument("--stream", default="all", help="e.g. NHB_CD1_cmax, or 'all' (see OUT/index/)")
    e.add_argument("--stride", type=int, default=3, help="slots between event starts (default 3 = 30 min)")
    e.add_argument("--min-coverage", type=float, default=0.01, help="a frame is rainy if >= this area >= 20 dBZ")
    e.add_argument("--min-rainy", type=int, default=20, help="rainy frames needed out of 29")
    e.add_argument("--start", help="YYYY-MM-DD (UTC), inclusive")
    e.add_argument("--end", help="YYYY-MM-DD (UTC), inclusive")
    e.add_argument("--overwrite", action="store_true", help="rebuild OUT/events/<stream>")
    e.set_defaults(func=cmd_events)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

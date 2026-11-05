"""Context of a case for the context rows (D-46, D-50): when (time of t0) and where (hourly rain climatology).

Time features, 4 numbers:

    [sin, cos](2π · hour / 24), [sin, cos](2π · (day of year − 1) / 365.25)

hour = local time of t0 (UTC+7, fractional), t0 = the last input frame = first frame + 80 min; the case / window id
is the slot of its first frame (YYYYMMDDHHMM, UTC; nhabe.data.catalog). Motivation (30/10, val_indep with
persistence as reference): B4's frequency bias swings with the time of day even within one life-cycle stage
(steady cases, ≥5 mm/h: 0.41 morning … 2.04 midday, persistence 0.93–1.16), information no radar-only model has.
B4-time (D-46) fed them to SimVP as 4 constant one-channel frames; its encoder's per-frame GroupNorm normalises
their size away, so B4-ctx (D-50) feeds them through FiLM instead (ModelB(film_ctx=True)).

Hourly climatology (D-50): per pixel and local hour, the frequency of R ≥ 5 mm/h over the frames of the TRAIN days
only (no val / test / buffer day), pixels without coverage and clutter left out, smoothed (Gauss σ = 4 px = 4 km,
and [¼, ½, ¼] over neighbouring hours, circularly). A case gets the maps at t0 + 1, 2, 3 h (linear between hours):
3 spatial frames, cut with the crop (ContextCrops), which tell where rain usually forms at that time of day.

    python -m nhabe.models.context build [--every 2] [--out meta/context/hourly_climatology.npz]
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

N_TIME = 4
N_CLIM = 3  # maps at t0 + 1, 2, 3 h
CLIM_LEADS_H = (1.0, 2.0, 3.0)
CLIM_THRESHOLD = 5.0  # mm/h, ≈ the 35 dBZ of the life-cycle stages
CLIM_PATH = Path("meta/context/hourly_climatology.npz")  # relative to the repo
T0_OFFSET = dt.timedelta(minutes=80)  # first frame -> t0 (9 input frames, 10 min apart)
LOCAL = dt.timedelta(hours=7)  # Asia/Ho_Chi_Minh, no daylight saving


def _t0_local(event_id: str) -> dt.datetime:
    return dt.datetime.strptime(event_id[:12], "%Y%m%d%H%M") + T0_OFFSET + LOCAL


def time_features(event_id: str) -> np.ndarray:
    """Window / case id (first frame slot, UTC) -> (4,) float32: hour and season of t0 in local time."""
    t0 = _t0_local(event_id)
    hour = t0.hour + t0.minute / 60
    doy = t0.timetuple().tm_yday - 1 + hour / 24
    a, b = 2 * np.pi * hour / 24, 2 * np.pi * doy / 365.25
    return np.array([np.sin(a), np.cos(a), np.sin(b), np.cos(b)], dtype=np.float32)


class HourlyClimatology:
    """(24, H, W) rain frequency by local hour; `at(case)` -> the (3, H, W) maps at t0 + 1, 2, 3 h."""

    def __init__(self, maps: np.ndarray, meta: dict | None = None):
        if maps.ndim != 3 or maps.shape[0] != 24:
            raise ValueError(f"expected (24, H, W) maps, got {maps.shape}")
        self.maps, self.meta = maps.astype(np.float32), meta or {}

    @classmethod
    def load(cls, path: Path) -> HourlyClimatology:
        with np.load(path) as d:
            return cls(d["maps"], json.loads(str(d["meta"])))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, maps=self.maps.astype(np.float16), meta=json.dumps(self.meta, sort_keys=True))

    def at_hour(self, hour: float) -> np.ndarray:
        """Local hour (fractional, any real) -> (H, W), linear between the hourly maps, circular."""
        h0 = int(np.floor(hour)) % 24
        f = float(hour - np.floor(hour))
        return (1 - f) * self.maps[h0] + f * self.maps[(h0 + 1) % 24]

    def at(self, event_id: str) -> np.ndarray:
        t0 = _t0_local(event_id)
        hour = t0.hour + t0.minute / 60
        return np.stack([self.at_hour(hour + lead) for lead in CLIM_LEADS_H]).astype(np.float32)


def train_days(manifest: dict) -> set[str]:
    """YYYYMMDD of the train cases' days minus every val, test and buffer day (the climatology's frames)."""
    def days(ids: Iterable[str]) -> set[str]:
        return {i[:8] for i in ids}
    excluded = days(manifest["val"]) | days(manifest["test"]) | {d.replace("-", "") for d in manifest["buffer_days"]}
    return days(manifest["train"]) - excluded


def accumulate(frames: Iterable[tuple[str, np.ndarray]], shape: tuple[int, int],
               threshold: float = CLIM_THRESHOLD) -> tuple[np.ndarray, np.ndarray]:
    """(slot UTC, rain mm/h with NaN = no data) pairs -> (wet, valid) counts by local hour, each (24, H, W)."""
    wet, valid = np.zeros((24, *shape), np.float64), np.zeros((24, *shape), np.float64)
    for slot, rain in frames:
        h = (dt.datetime.strptime(slot[:12], "%Y%m%d%H%M") + LOCAL).hour
        ok = ~np.isnan(rain)
        valid[h] += ok
        wet[h] += ok & (np.nan_to_num(rain) >= threshold)
    return wet, valid


def smooth(wet: np.ndarray, valid: np.ndarray, sigma_px: float = 4.0) -> np.ndarray:
    """Counts -> frequency, smoothed in space (counts, so pixels with little data weigh less) and over hours."""
    from scipy.ndimage import gaussian_filter

    w = np.stack([gaussian_filter(m, sigma_px, mode="constant") for m in wet])
    v = np.stack([gaussian_filter(m, sigma_px, mode="constant") for m in valid])
    k = (0.25, 0.5, 0.25)
    w = k[0] * np.roll(w, 1, 0) + k[1] * w + k[2] * np.roll(w, -1, 0)
    v = k[0] * np.roll(v, 1, 0) + k[1] * v + k[2] * np.roll(v, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(v > 0, w / v, 0.0)


class ContextCrops:
    """A crop dataset (WeightedCrops, VelocityCrops) plus "tctx" (4,), the time features of the item's window, and,
    with a climatology, "clim" (3, crop, crop): its maps at t0 + 1, 2, 3 h cut at the crop's origin."""

    def __init__(self, crops, climatology: HourlyClimatology | None = None):
        self.crops, self.clim = crops, climatology
        self.sample_weights = crops.sample_weights

    def set_epoch(self, epoch: int) -> None:
        self.crops.set_epoch(epoch)

    def __len__(self) -> int:
        return len(self.crops)

    def __getitem__(self, k: int) -> dict:
        item = self.crops[k]
        item["tctx"] = time_features(item["event_id"])
        if self.clim is not None:
            r0, c0 = (int(v) for v in item["origin"])
            c = item["x"].shape[-1]
            item["clim"] = self.clim.at(item["event_id"])[:, r0:r0 + c, c0:c0 + c]
        return item


TimeContextCrops = ContextCrops  # B4-time (D-46) used the time features only


def build(out: Path, every: int = 2, threshold: float = CLIM_THRESHOLD) -> HourlyClimatology:
    """The climatology of the train days from the radar_prep frames (every `every`-th 10-min slot): frequency of
    rain >= `threshold` mm/h (5 for B4-ctx, D-50; 10 and 20 too for the recalibrated probabilities, D-61)."""
    from nhabe.data.codec import decode_png
    from nhabe.data.masks import load_clutter
    from nhabe.data.reader import EventReader
    from nhabe.paths import DATA_ROOT, REPO

    manifest = json.loads((REPO / "meta/splits/NHB_CD1_hyb.json").read_text())
    days = train_days(manifest)
    reader = EventReader(Path(DATA_ROOT).expanduser(), clutter=load_clutter(REPO / "meta" / "clutter"))
    slots = sorted(s for s in reader.hyb if s[:8] in days)[::every]

    def frames():
        for i, s in enumerate(slots):
            rain = decode_png(reader._png(reader.hyb, s)[None])[0]
            if reader.clutter is not None:
                rain[reader.clutter] = np.nan
            if i % 2000 == 0:
                print(f"  {i}/{len(slots)} frames", flush=True)
            yield s, rain

    first = decode_png(reader._png(reader.hyb, slots[0])[None])[0]
    wet, valid = accumulate(frames(), first.shape, threshold)
    clim = HourlyClimatology(smooth(wet, valid), {
        "threshold_mm_h": threshold, "sigma_px": 4.0, "hour_kernel": [0.25, 0.5, 0.25], "every": every,
        "n_days": len(days), "n_frames": len(slots), "split_manifest_sha256": manifest.get("sha256"),
        "frames_per_hour": valid.max(axis=(1, 2)).astype(int).tolist(), "built": dt.date.today().isoformat()})
    clim.save(out)
    print(f"{len(slots)} frames of {len(days)} train days -> {out}; mean frequency by local hour:",
          np.round(clim.maps.mean(axis=(1, 2)), 4).tolist())
    return clim


def main() -> None:
    import argparse

    from nhabe.paths import REPO

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("build",))
    p.add_argument("--every", type=int, default=2, help="use every n-th 10-min slot")
    p.add_argument("--out", type=Path, default=CLIM_PATH)
    args = p.parse_args()
    build(args.out if args.out.is_absolute() else REPO / args.out, args.every)


if __name__ == "__main__":
    main()

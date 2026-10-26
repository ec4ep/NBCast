"""CD2 Doppler radial velocity for direction C (D-06, D-19; SPEC §7.6; TASKS M4-01).

Frames come from radar_prep stream NHB_CD2_vel: uint16 = round((v + 100) * 100), 0 = no echo or not scanned,
on the same 512² 1 km grid as the rain frames; the velocity task reaches ~120 km. v > 0 is away from the radar.

The velocities are NOT dealiased. The Nyquist velocity is 31.6 m/s for the 2020 RAW volumes and 15.8 m/s for
the 2021-2023 PPI products, so gust fronts and strong outflow fold. Derivatives therefore use differences
wrapped into [−Vn, Vn) (`wrap`), which is exact as long as the true change between neighbouring pixels stays
below Vn. The model sees Vr as the phase pair (sin, cos)(π·v/Vn) (`phase`), which is continuous across folds
and has the same scale for both Nyquist velocities; no echo is (0, 0), distinct from v = 0, which is (0, 1).

Features per input frame (dimensionless and m/s per km, i.e. 1e-3 s⁻¹):
    sin, cos  phase of the radial velocity, (sin, cos)(π·v/Vn)
    dr   ∂Vr/∂r          > 0 divergence along the beam, < 0 convergence
    daz  (1/r) ∂Vr/∂φ    φ = azimuth clockwise from north; > 0 for cyclonic (counter-clockwise) rotation,
                         about half the vertical vorticity of a solid-body vortex
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .catalog import N_IN, EventWindow, index_csv, read_index, sha256
from .reader import read_png

VEL_STREAM = "NHB_CD2_vel"
NYQUIST = {"RAW": 31.6, "PPI": 15.8}  # m/s by index `kind`; measured as the largest |v| of each kind
VEL_FRAMES = (N_IN - 3, N_IN - 2, N_IN - 1)  # the last three input frames
RANGE_KM = 120.0
RES_KM = 1.0


def decode_vel(png: np.ndarray) -> np.ndarray:
    v = png.astype(np.float32) / 100 - 100
    v[png == 0] = np.nan
    return v


def encode_vel(v: np.ndarray) -> np.ndarray:
    """Same rule as radar_prep.vel_to_png (only used by tests and synthetic data)."""
    code = np.clip(np.rint((np.nan_to_num(v) + 100) * 100), 1, 65535)
    code[np.isnan(v)] = 0
    return code.astype(np.uint16)


def wrap(d: np.ndarray, nyquist: float) -> np.ndarray:
    """Fold a velocity difference into [−Vn, Vn)."""
    return (d + nyquist) % (2 * nyquist) - nyquist


@lru_cache(maxsize=4)
def geometry(size: int = 512, res_km: float = RES_KM) -> dict[str, np.ndarray]:
    """Pixel-centre coordinates (x east, y north, km; row 0 = north) and unit vectors e_r, e_φ (φ clockwise)."""
    c = (np.arange(size) + 0.5 - size / 2) * res_km
    x, y = np.meshgrid(c, -c)
    r = np.hypot(x, y)
    return {"x": x, "y": y, "r": r, "er": (x / r, y / r), "ephi": (y / r, -x / r)}


def coverage(size: int = 512, range_km: float = RANGE_KM) -> np.ndarray:
    return geometry(size)["r"] <= range_km


def _smooth(field: np.ndarray, sigma: float, min_weight: float = 0.3) -> np.ndarray:
    """Normalised convolution: Gaussian mean over valid pixels; NaN where too little support."""
    from scipy.ndimage import gaussian_filter

    if sigma <= 0:
        return field
    ok = ~np.isnan(field)
    num = gaussian_filter(np.where(ok, field, 0.0), sigma, mode="constant")
    den = gaussian_filter(ok.astype(np.float64), sigma, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[den < min_weight] = np.nan
    return out.astype(np.float32)


def shear(v: np.ndarray, nyquist: float, sigma: float = 1.5, res_km: float = RES_KM) -> tuple[np.ndarray, np.ndarray]:
    """(∂Vr/∂r, (1/r)∂Vr/∂φ) in m/s per km from a folded Vr field (NaN = no echo)."""
    dx = np.full(v.shape, np.nan, np.float32)
    dy = np.full(v.shape, np.nan, np.float32)
    dx[:, 1:-1] = wrap(v[:, 2:] - v[:, :-2], nyquist) / (2 * res_km)
    dy[1:-1, :] = wrap(v[:-2, :] - v[2:, :], nyquist) / (2 * res_km)  # row 0 = north, so north minus south
    dx, dy = _smooth(dx, sigma), _smooth(dy, sigma)
    g = geometry(v.shape[0], res_km)
    dr = dx * g["er"][0] + dy * g["er"][1]
    daz = dx * g["ephi"][0] + dy * g["ephi"][1]
    return dr.astype(np.float32), daz.astype(np.float32)


def phase(v: np.ndarray, nyquist: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(sin, cos)(π·v/Vn): invariant to folding (v and v ± 2Vn map to the same pair); NaN -> (0, 0)."""
    a = np.pi * v / nyquist
    return np.nan_to_num(np.sin(a)).astype(np.float32), np.nan_to_num(np.cos(a)).astype(np.float32)


@dataclass
class VelocityArrays:
    event_id: str
    vr: np.ndarray  # (3, H, W) m/s, NaN = no echo
    dr: np.ndarray  # (3, H, W) m/s per km
    daz: np.ndarray  # (3, H, W) m/s per km
    nyquist: np.ndarray  # (3,) m/s


class VelocityReader:
    """Separate from EventReader so the rain reader stays as fast when velocity is not needed."""

    def __init__(self, root: Path, *, frames: Sequence[int] = VEL_FRAMES, sigma: float = 1.5,
                 stream: str = VEL_STREAM):
        self.root, self.frames, self.sigma = Path(root), tuple(frames), sigma
        self.index = read_index(self.root, stream)

    def slots(self, event_id: str) -> list[str]:
        ev = EventWindow.from_id(event_id)
        return [ev.slots[i] for i in self.frames]

    def has(self, event_id: str) -> bool:
        return all(s in self.index for s in self.slots(event_id))

    def load(self, event_id: str) -> VelocityArrays:
        slots = self.slots(event_id)
        missing = [s for s in slots if s not in self.index]
        if missing:
            raise KeyError(f"case {event_id}: no velocity frame for {missing}")
        vr, dr, daz, nyq = [], [], [], []
        for s in slots:
            row = self.index[s]
            vn = NYQUIST[row["kind"]]
            v = decode_vel(read_png(self.root / row["png"]))
            if np.nanmax(np.abs(v), initial=0) > vn + 0.1:
                raise ValueError(f"{s}: |v| exceeds the Nyquist velocity {vn} assumed for kind {row['kind']}")
            a, b = shear(v, vn, self.sigma)
            vr.append(v), dr.append(a), daz.append(b), nyq.append(vn)
        return VelocityArrays(event_id, np.stack(vr), np.stack(dr), np.stack(daz), np.array(nyq, np.float32))


CHANNELS = ("sin", "cos", "dr", "daz")  # per input frame; then one static coverage channel


def velocity_channels(va: VelocityArrays, range_km: float = RANGE_KM) -> np.ndarray:
    """float32 (3·len(CHANNELS) + 1, H, W) = 13 channels: per frame sin, cos, dr, daz (NaN -> 0), then the
    static 120 km coverage disk."""
    feats = []
    for k in range(va.vr.shape[0]):
        feats += [*phase(va.vr[k], float(va.nyquist[k])), np.nan_to_num(va.dr[k]), np.nan_to_num(va.daz[k])]
    feats.append(coverage(va.vr.shape[-1], range_km).astype(np.float32))
    return np.stack(feats).astype(np.float32)


def velocity_subset(manifest: Path, root: Path, *, splits: Sequence[str] = ("train", "val", "test", "val_indep",
                                                                            "test_indep")) -> dict:
    """Cases of each split whose last three input frames all have a velocity frame (SPEC §7.6)."""
    m = json.loads(Path(manifest).read_text())
    reader = VelocityReader(root)
    lists = {k: [e for e in m[k] if reader.has(e)] for k in splits}
    return {
        "stream": m["stream"], "velocity_stream": VEL_STREAM, "source": m["source"],
        "rule": "all of input frames 7, 8, 9 (the last three) have a velocity frame",
        "sha256": {"manifest": sha256(Path(manifest)), "velocity_index.csv": sha256(index_csv(root, VEL_STREAM))},
        "nyquist_m_s": NYQUIST,
        "counts": {k: len(v) for k, v in lists.items()},
        **lists,
    }


# ------------------------------------------------------------------- model C inputs (M4-02, data side)


def velocity_input(reader: VelocityReader, event_id: str) -> np.ndarray:
    """Full-grid velocity channels of one case (13, H, W) for a direction-C forecaster's predict()."""
    return velocity_channels(reader.load(event_id))


def velocity_windows(window_ids: Sequence[str], weights: np.ndarray, subset: Path,
                     split: str = "train") -> tuple[list[str], np.ndarray]:
    """Train windows (and their precomputed sampler weights) that have velocity, from the subset manifest."""
    from .sampler import restrict

    keep = set(json.loads(Path(subset).read_text())[split])
    return restrict(list(window_ids), weights, [e for e in window_ids if e in keep])


class VelocityCrops:
    """`WeightedCrops` plus "vel" (13, crop, crop): the velocity channels cut at the same window as the rain crop.
    Every window must have velocity (use `velocity_windows` first); C and its base model train on these windows."""

    def __init__(self, crops, reader: VelocityReader):
        missing = [e for e in crops.ids if not reader.has(e)]
        if missing:
            raise ValueError(f"{len(missing)} windows have no velocity, e.g. {missing[:3]}; "
                             "filter them with velocity_windows")
        self.crops, self.reader = crops, reader
        self.sample_weights = crops.sample_weights

    def set_epoch(self, epoch: int) -> None:
        self.crops.set_epoch(epoch)

    def __len__(self) -> int:
        return len(self.crops)

    def __getitem__(self, k: int) -> dict:
        item = self.crops[k]
        r0, c0 = (int(v) for v in item["origin"])
        c = self.crops.cfg.crop
        item["vel"] = velocity_input(self.reader, item["event_id"])[:, r0:r0 + c, c0:c0 + c]
        return item

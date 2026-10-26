"""Masks of the data contract (SPEC §3.2, ADR-0001) and the static clutter map (§3.4).

Defaults follow the draft SPEC; region, the cmax-filled exclusion and the clutter threshold are still open
(SPEC §14), so each is a parameter rather than a constant.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

SIZE = 512
ZR_A, ZR_B = 200.0, 1.6  # Marshall–Palmer, as in grid.json


def dbz_to_rain(dbz: float) -> float:
    return float((10 ** (dbz / 10) / ZR_A) ** (1 / ZR_B))


def cover(png_hyb: np.ndarray) -> np.ndarray:
    return png_hyb > 0


def filled(png_hyb: np.ndarray, png_ppi: np.ndarray | None) -> np.ndarray:
    """Pixels of the hybrid frame taken from the column maximum (blocked sector; reads high).

    `png_ppi` is None when the 0.5° PPI frame is missing, which cannot happen for a hybrid frame
    (radar_prep builds hybrid from PPI); kept for callers that read other streams.
    """
    if png_ppi is None:
        return np.zeros(png_hyb.shape, bool)
    return (png_ppi == 0) & (png_hyb > 0)


def region(size: int = SIZE, side: int = 384) -> np.ndarray:
    """Central `side` x `side` km square used for scoring (rows/cols 64:448 for 384 on 512)."""
    m = np.zeros((size, size), bool)
    a = (size - side) // 2
    m[a:a + side, a:a + side] = True
    return m


@dataclass(frozen=True)
class MaskConfig:
    exclude_filled: bool = True  # SPEC §14.3, open
    region_side: int = 384  # SPEC §14.2, open; 512 = whole grid
    use_clutter: bool = True


def loss_mask(cov: np.ndarray, fill: np.ndarray, clutter: np.ndarray | None,
              cfg: MaskConfig = MaskConfig()) -> np.ndarray:
    m = cov.copy()
    if cfg.exclude_filled:
        m &= ~fill
    if cfg.use_clutter and clutter is not None:
        m &= ~clutter
    return m


def eval_mask(cov: np.ndarray, fill: np.ndarray, clutter: np.ndarray | None,
              cfg: MaskConfig = MaskConfig()) -> np.ndarray:
    return loss_mask(cov, fill, clutter, cfg) & region(cov.shape[-1], cfg.region_side)


# ---------------------------------------------------------------------------------------- clutter map


def rain_to_dbz(rain: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return 10 * np.log10(ZR_A * np.power(rain, ZR_B))


@dataclass(frozen=True)
class ClutterConfig:
    """SPEC §3.4 (after review): a pixel is clutter when its echo frequency on train frames is anomalously high
    against its neighbourhood AND the echo is steady in time. Final thresholds are picked from the distributions
    and reported with figures before a map is written."""

    echo_dbz: float = 20.0
    ratio: float = 3.0  # freq >= ratio * median freq in the window around the pixel
    window_km: int = 15  # = pixels on the 1 km grid
    min_freq: float = 0.10
    max_dbz_std: float | None = None  # dBZ std over echo frames; None = not applied (threshold still open)
    min_frames: int = 100
    dry_cov20_max: float | None = None  # only frames with index cov20 below this; None = all train frames


@dataclass
class EchoStats:
    """Running per-pixel counts over decoded frames (NaN = no coverage)."""

    echo_dbz: float
    size: int = SIZE

    def __post_init__(self):
        shape = (self.size, self.size)
        self.n, self.hits = np.zeros(shape, np.int64), np.zeros(shape, np.int64)
        self.dbz_sum, self.dbz_sq = np.zeros(shape), np.zeros(shape)

    def add(self, rain: np.ndarray) -> None:
        ok = ~np.isnan(rain)
        echo = ok & (np.nan_to_num(rain) >= dbz_to_rain(self.echo_dbz) - 1e-6)  # frames hold multiples of 0.1
        d = np.where(echo, rain_to_dbz(np.where(echo, rain, 1.0)), 0.0)
        self.n += ok
        self.hits += echo
        self.dbz_sum += d
        self.dbz_sq += d * d

    def merge(self, other: EchoStats) -> None:
        if other.echo_dbz != self.echo_dbz:
            raise ValueError("cannot merge statistics with different echo thresholds")
        self.n += other.n
        self.hits += other.hits
        self.dbz_sum += other.dbz_sum
        self.dbz_sq += other.dbz_sq

    @property
    def freq(self) -> np.ndarray:
        return self.hits / np.maximum(self.n, 1)

    @property
    def dbz_std(self) -> np.ndarray:
        k = np.maximum(self.hits, 1)
        return np.sqrt(np.maximum(self.dbz_sq / k - (self.dbz_sum / k) ** 2, 0))


def echo_frequency(frames: Iterable[np.ndarray], echo_dbz: float, size: int = SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel: (fraction of covered frames with echo >= echo_dbz, number of covered frames)."""
    st = EchoStats(echo_dbz, size)
    for r in frames:
        st.add(r)
    return st.freq, st.n


def clutter_rule(st: EchoStats, cfg: ClutterConfig) -> np.ndarray:
    from scipy.ndimage import median_filter

    local = median_filter(st.freq, size=cfg.window_km, mode="nearest")
    m = (st.freq >= cfg.ratio * local) & (st.freq >= cfg.min_freq) & (st.n >= cfg.min_frames)
    if cfg.max_dbz_std is not None:
        m &= st.dbz_std <= cfg.max_dbz_std
    return m


def clutter_from_frequency(freq: np.ndarray, n: np.ndarray, freq_threshold: float, min_frames: int = 100) -> np.ndarray:
    """Plain frequency threshold (no neighbourhood test); kept for the threshold-distribution report."""
    return (freq >= freq_threshold) & (n >= min_frames)


def persistence_dry_hits(pairs: Iterable[tuple[np.ndarray, np.ndarray]], threshold: float) -> np.ndarray:
    """Residual-clutter diagnostic (SPEC §3.4): per pixel, how often persistence scores a hit (>= threshold in both
    the last input and the target) on dry val frames. Real rain is rare there, so steady hits point at clutter."""
    hits = None
    for last, target in pairs:
        h = (np.nan_to_num(last) >= threshold) & (np.nan_to_num(target) >= threshold)
        hits = h.astype(np.int64) if hits is None else hits + h
    if hits is None:
        raise ValueError("no frame pairs")
    return hits


def save_clutter(out_dir: Path, mask: np.ndarray, cfg: ClutterConfig, extra: dict) -> None:
    import hashlib

    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "clutter.png"), mask.astype(np.uint8) * 255)
    digest = hashlib.sha256((out_dir / "clutter.png").read_bytes()).hexdigest()
    meta = asdict(cfg) | extra | {"n_pixels": int(mask.sum()), "clutter_png_sha256": digest}
    (out_dir / "clutter.json").write_text(json.dumps(meta, indent=1) + "\n")


def load_clutter(out_dir: Path) -> np.ndarray:
    import cv2

    m = cv2.imread(str(Path(out_dir) / "clutter.png"), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(Path(out_dir) / "clutter.png")
    return m > 0

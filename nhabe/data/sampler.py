"""Importance sampling of training crops after DGMR (Ravuri et al. 2021, Supplement A.1; SPEC §3.5).

A candidate is (window, 256² crop whose origin lies on a 32-px lattice); at load time the crop is shifted by a
random 0–32 px. Its weight is

    q = q_min + (m / C) · Σ_c (1 − exp(−x_c / s)),   C = 29 · 256²,

summed over all 29 frames and the valid pixels of the crop (masked pixels count 0). q is a sampling weight for
`torch.utils.data.WeightedRandomSampler`, never a loss weight. Because inputs count as much as targets, decaying
and initiating rain keep weight, and q_min keeps dry windows in play.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .catalog import N_FRAMES, EventWindow
from .codec import decode_png
from .reader import EventReader, read_png
from .splits import require_not_test


@dataclass(frozen=True)
class SamplerConfig:
    crop: int = 256
    stride: int = 32  # origin lattice and maximum random shift
    s: float = 1.0
    m: float = 0.1
    q_min: float = 2e-4


def block_sums(rain: np.ndarray, cfg: SamplerConfig = SamplerConfig()) -> np.ndarray:
    """(H, W) mm/h, NaN = masked -> (H/stride, W/stride) block sums of 1 − exp(−x/s)."""
    g = -np.expm1(-np.nan_to_num(rain, nan=0.0) / cfg.s)
    h, w = g.shape
    b = cfg.stride
    return g.reshape(h // b, b, w // b, b).sum(axis=(1, 3), dtype=np.float64)


def window_weights(frame_blocks: np.ndarray, cfg: SamplerConfig = SamplerConfig()) -> np.ndarray:
    """(29, nb, nb) per-frame block sums -> q for every lattice origin, shape (nb − k + 1, nb − k + 1)."""
    k = cfg.crop // cfg.stride
    total = frame_blocks.sum(axis=0)
    ii = np.pad(total, ((1, 0), (1, 0))).cumsum(0).cumsum(1)  # integral image
    crop_sum = ii[k:, k:] - ii[:-k, k:] - ii[k:, :-k] + ii[:-k, :-k]
    return cfg.q_min + cfg.m / (N_FRAMES * cfg.crop ** 2) * crop_sum


def _weights_chunk(job: tuple[EventReader, list[str], SamplerConfig]) -> np.ndarray:
    reader, ids, cfg = job
    cache: dict[str, np.ndarray] = {}

    def blocks(slot: str) -> np.ndarray:
        if slot not in cache:
            rain = decode_png(read_png(reader.root / reader.hyb[slot]["png"]))
            if reader.clutter is not None and reader.mask_cfg.use_clutter:
                rain[reader.clutter] = np.nan
            cache[slot] = block_sums(rain, cfg)
        return cache[slot]

    out = []
    for e in ids:
        slots = EventWindow.from_id(e).slots
        out.append(window_weights(np.stack([blocks(s) for s in slots]), cfg))
        for s in [s for s in cache if s < slots[0]]:  # ids are sorted: earlier frames are no longer needed
            del cache[s]
    return np.asarray(out, np.float32)


def compute_weights(reader: EventReader, window_ids: Sequence[str], split: str,
                    cfg: SamplerConfig = SamplerConfig(), workers: int = 1) -> np.ndarray:
    """q for every (window, origin): float32 (n_windows, n_origins, n_origins), rows in sorted id order.

    Windows are split into contiguous chunks, one per worker; inside a chunk each frame is read once.
    """
    require_not_test(split, "training")
    ids = sorted(window_ids)
    chunks = [c for c in np.array_split(np.asarray(ids), max(1, workers)) if len(c)]
    jobs = [(reader, [str(x) for x in c], cfg) for c in chunks]
    if workers <= 1:
        parts = [_weights_chunk(j) for j in jobs]
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers) as ex:
            parts = list(ex.map(_weights_chunk, jobs))
    return np.concatenate(parts).astype(np.float32)


def select_days(window_ids: Sequence[str], fraction: float, seed: int = 0) -> list[str]:
    """Windows whose t0 day is among a random `fraction` of the distinct days (D-27 axis D: 25 % of train days).

    Days are drawn by one fixed permutation, so smaller fractions are subsets of larger ones."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    days = sorted({EventWindow.from_id(e).day for e in window_ids})
    order = np.random.default_rng(seed).permutation(len(days))
    keep = {days[i] for i in order[:max(1, round(fraction * len(days)))]}
    return [e for e in window_ids if EventWindow.from_id(e).day in keep]


def restrict(window_ids: Sequence[str], weights: np.ndarray, keep: Sequence[str]) -> tuple[list[str], np.ndarray]:
    """Rows of a precomputed weight table for a subset of its windows (no recomputation)."""
    pos = {e: i for i, e in enumerate(window_ids)}
    missing = [e for e in keep if e not in pos]
    if missing:
        raise KeyError(f"{len(missing)} windows have no weights, e.g. {missing[:3]}")
    rows = sorted(pos[e] for e in keep)
    return [window_ids[i] for i in rows], weights[rows]


def save_weights(out_dir: Path, window_ids: Sequence[str], weights: np.ndarray, cfg: SamplerConfig,
                 extra: dict) -> Path:
    import hashlib

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "weights.npz"
    np.savez_compressed(path, window_ids=np.asarray(sorted(window_ids)), q=weights)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (out_dir / "weights.json").write_text(json.dumps(asdict(cfg) | extra | {"weights_sha256": digest}, indent=1) + "\n")
    return path


def load_weights(out_dir: Path) -> tuple[list[str], np.ndarray, SamplerConfig]:
    meta = json.loads((Path(out_dir) / "weights.json").read_text())
    with np.load(Path(out_dir) / "weights.npz") as z:
        ids, q = [str(x) for x in z["window_ids"]], z["q"]
    return ids, q, SamplerConfig(**{k: meta[k] for k in SamplerConfig.__dataclass_fields__})


class WeightedCrops:
    """Map-style dataset over every (window, origin) candidate; pair it with
    `WeightedRandomSampler(ds.sample_weights, num_samples, replacement=True)`.
    """

    def __init__(self, reader: EventReader, window_ids: Sequence[str], weights: np.ndarray, split: str, *,
                 cfg: SamplerConfig = SamplerConfig(), seed: int = 0):
        require_not_test(split, "training")
        self.reader, self.ids, self.cfg, self.seed, self.epoch = reader, sorted(window_ids), cfg, seed, 0
        if weights.shape[0] != len(self.ids):
            raise ValueError(f"{weights.shape[0]} weight rows for {len(self.ids)} windows")
        self.n_orig = weights.shape[1]
        self.sample_weights = weights.reshape(-1).astype(np.float64)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.sample_weights)

    def __getitem__(self, k: int) -> dict[str, np.ndarray | str]:
        w, o = divmod(int(k), self.n_orig ** 2)
        oi, oj = divmod(o, self.n_orig)
        ev = self.reader.load(self.ids[w])
        h, wd = ev.x.shape[-2:]
        c, b = self.cfg.crop, self.cfg.stride
        di, dj = np.random.default_rng((self.seed, self.epoch, k)).integers(0, b + 1, 2)
        r0, c0 = min(oi * b + int(di), h - c), min(oj * b + int(dj), wd - c)
        win = (slice(None), slice(r0, r0 + c), slice(c0, c0 + c))
        return {"event_id": ev.event_id, "x": np.nan_to_num(ev.x[win]), "y": np.nan_to_num(ev.y[win]),
                "mask": ev.loss_mask[win], "origin": np.array([r0, c0])}

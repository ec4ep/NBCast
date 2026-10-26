"""Static clutter map from train-day frames (D-33, SPEC §3.4): statistics, threshold report, diagnostic.

Two steps, both on the GPU host (CPU only):
    python -m nhabe.data clutter-stats <root>                # echo statistics of every train frame -> stats.npz
    python -m nhabe.data clutter <root> [--max-dbz-std auto]  # mask, figure, persistence diagnostic on dry val
"""

from __future__ import annotations

import datetime as dt
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .catalog import slot_time
from .codec import decode_png
from .masks import SIZE, ClutterConfig, EchoStats, clutter_rule, persistence_dry_hits
from .reader import read_png
from .splits import FIRST_DAY, TEST_LAST, day_sets


def train_slots(index: dict[str, dict[str, str]], dry_cov20_max: float | None = None) -> list[str]:
    """Slots on train days (not val, buffer or test; inside the data period)."""
    val, buf, test = day_sets()
    out = []
    for s, row in index.items():
        d = slot_time(s).date()
        if FIRST_DAY <= d <= TEST_LAST and d not in val | buf | test:
            if dry_cov20_max is None or float(row["cov20"]) < dry_cov20_max:
                out.append(s)
    return sorted(out)


def _stats_chunk(job: tuple[Path, list[str], float]) -> EchoStats:
    root, paths, echo_dbz = job
    st = EchoStats(echo_dbz, SIZE)
    for p in paths:
        st.add(decode_png(read_png(root / p)))
    return st


def echo_stats(root: Path, slots: list[str], index: dict, echo_dbz: float, workers: int = 16) -> EchoStats:
    paths = [index[s]["png"] for s in slots]
    chunks = [(Path(root), paths[i::workers], echo_dbz) for i in range(workers)]
    total = EchoStats(echo_dbz, SIZE)
    with ProcessPoolExecutor(workers) as ex:
        for st in ex.map(_stats_chunk, chunks):
            total.merge(st)
    return total


def save_stats(path: Path, st: EchoStats, extra: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, n=st.n, hits=st.hits, dbz_sum=st.dbz_sum, dbz_sq=st.dbz_sq,
                        echo_dbz=np.float64(st.echo_dbz), **{k: np.asarray(v) for k, v in extra.items()})


def load_stats(path: Path) -> EchoStats:
    with np.load(path) as z:
        st = EchoStats(float(z["echo_dbz"]), z["n"].shape[0])
        st.n, st.hits, st.dbz_sum, st.dbz_sq = z["n"], z["hits"], z["dbz_sum"], z["dbz_sq"]
    return st


def auto_max_dbz_std(st: EchoStats, cfg: ClutterConfig) -> float:
    """Steadiness threshold from the data: the median dBZ std of pixels that are NOT neighbourhood anomalies
    (and have > 100 echoes), i.e. a clutter pixel must be steadier than typical rain at a typical pixel."""
    from dataclasses import replace

    cand = clutter_rule(st, replace(cfg, max_dbz_std=None))
    other = (st.hits > 100) & ~cand
    if not other.any():
        raise ValueError("no reference pixels with > 100 echoes; pass an explicit --max-dbz-std")
    return round(float(np.median(st.dbz_std[other])), 2)


def dry_val_pairs(root: Path, index: dict, lag: dt.timedelta = dt.timedelta(hours=1), cov20_max: float = 0.005):
    """(frame t, frame t + lag) on val days with both frames dry: persistence 'hits' there are mostly clutter."""
    val, _, _ = day_sets()
    for s, row in sorted(index.items()):
        t = slot_time(s)
        s2 = (t + lag).strftime("%Y%m%d%H%M")
        if t.date() in val and (t + lag).date() in val and s2 in index \
                and float(row["cov20"]) < cov20_max and float(index[s2]["cov20"]) < cov20_max:
            yield decode_png(read_png(Path(root) / row["png"])), decode_png(read_png(Path(root) / index[s2]["png"]))


def diagnose(root: Path, index: dict, clutter: np.ndarray, threshold: float = 1.0) -> dict:
    pairs = list(dry_val_pairs(root, index))
    hits = persistence_dry_hits(pairs, threshold)
    return {
        "pairs": len(pairs),
        "threshold_mm_h": threshold,
        "hits_total": int(hits.sum()),
        "hits_outside_clutter": int(hits[~clutter].sum()),
        "pixels_hit_ge_5pct_outside": int(((hits >= 0.05 * len(pairs)) & ~clutter).sum()),
        "pixels_hit_ge_5pct_inside": int(((hits >= 0.05 * len(pairs)) & clutter).sum()),
    }, hits


def figure(path: Path, st: EchoStats, mask: np.ndarray, cfg: ClutterConfig, hits: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import median_filter

    freq, std = st.freq, st.dbz_std
    local = median_filter(freq, size=cfg.window_km, mode="nearest")
    cand = (freq >= cfg.ratio * local) & (freq >= cfg.min_freq) & (st.n >= cfg.min_frames)
    fig, ax = plt.subplots(2, 3, figsize=(15, 9.5))
    im = ax[0, 0].imshow(freq, vmin=0, vmax=0.3, cmap="viridis")
    ax[0, 0].set_title(f"echo >= {cfg.echo_dbz:g} dBZ frequency (train frames)")
    fig.colorbar(im, ax=ax[0, 0])
    im = ax[0, 1].imshow(np.where(st.hits > 0, std, np.nan), vmin=0, vmax=10, cmap="magma")
    ax[0, 1].set_title("dBZ std when echo")
    fig.colorbar(im, ax=ax[0, 1])
    ax[0, 2].imshow(freq, vmin=0, vmax=0.3, cmap="gray")
    ys, xs = np.nonzero(mask)
    ax[0, 2].scatter(xs, ys, s=2, c="red")
    ax[0, 2].set_title(f"clutter mask: {int(mask.sum())} px")
    bins = np.linspace(0, 15, 61)
    ax[1, 0].hist(std[(st.hits > 100) & ~cand], bins, density=True, alpha=0.6, label="other pixels (>100 echoes)")
    ax[1, 0].hist(std[cand], bins, density=True, alpha=0.6, label=f"anomaly candidates ({int(cand.sum())})")
    if cfg.max_dbz_std is not None:
        ax[1, 0].axvline(cfg.max_dbz_std, c="k", ls="--", label=f"max_dbz_std = {cfg.max_dbz_std:g}")
    ax[1, 0].set_xlabel("dBZ std")
    ax[1, 0].legend()
    ratio = freq / np.maximum(local, 1e-6)
    ax[1, 1].hist(np.log10(np.clip(ratio[freq >= cfg.min_freq], 1e-2, 1e3)), 60)
    ax[1, 1].axvline(np.log10(cfg.ratio), c="k", ls="--")
    ax[1, 1].set_xlabel("log10(freq / local median), pixels with freq >= min_freq")
    im = ax[1, 2].imshow(np.where(mask, np.nan, hits), cmap="inferno")
    ax[1, 2].set_title("persistence hits >= 1 mm/h on dry val pairs, outside mask")
    fig.colorbar(im, ax=ax[1, 2])
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)


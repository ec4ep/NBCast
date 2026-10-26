"""Life-cycle stage of each case, for splitting the direction-C results (SPEC §7.6, TASKS M4-03).

Area = share of the covered pixels of the central 240 × 240 km with echo ≥ 35 dBZ (Marshall–Palmer, ≈ 5.6 mm/h),
clutter excluded. With A_in the mean area over the last 3 input frames and A_out the mean over the first 12
target frames (+10 … +120 min):
- initiation   A_in < 0.05 %  and  A_out ≥ 0.2 %
- growth       (A_out + ε) / (A_in + ε) ≥ 1.5
- decay        (A_out + ε) / (A_in + ε) ≤ 2/3
- steady       otherwise
ε = 0.05 % keeps near-dry cases (a few pixels flickering) out of growth/decay; initiation is checked first.
The stage uses the observed future, so it only stratifies scores; no model ever sees it.

    python -m nhabe.eval.lifecycle <data_root> [--split val]   # counts per stage -> runs/lifecycle/<split>.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from nhabe.data.catalog import N_IN, STREAM, EventWindow, read_index
from nhabe.data.codec import decode_png
from nhabe.data.masks import dbz_to_rain, region

STAGES = ("initiation", "growth", "decay", "steady")
ECHO_DBZ = 35.0
REGION_KM = 240
N_LAST_IN, N_FIRST_OUT = 3, 12
INIT_IN_MAX, INIT_OUT_MIN = 5e-4, 2e-3
GROW, DECAY = 1.5, 2 / 3
EPS = 5e-4


def echo_area(rain: np.ndarray, clutter: np.ndarray | None = None, side: int = REGION_KM) -> float:
    """Share of covered, non-clutter pixels in the central side² km with rain ≥ 35 dBZ (NaN = no coverage)."""
    ok = ~np.isnan(rain) & region(rain.shape[-1], side)
    if clutter is not None:
        ok &= ~clutter
    n = ok.sum()
    if n == 0:
        return float("nan")
    return float((np.nan_to_num(rain)[ok] >= dbz_to_rain(ECHO_DBZ) - 1e-6).sum() / n)


def stage(a_in: float, a_out: float) -> str:
    if a_in < INIT_IN_MAX and a_out >= INIT_OUT_MIN:
        return "initiation"
    ratio = (a_out + EPS) / (a_in + EPS)
    if ratio >= GROW:
        return "growth"
    if ratio <= DECAY:
        return "decay"
    return "steady"


def case_areas(areas: Sequence[float]) -> tuple[float, float]:
    """29 per-frame areas of a case -> (A_in, A_out) as nan-means over the frames that define them."""
    a = np.asarray(areas, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return float(np.nanmean(a[N_IN - N_LAST_IN:N_IN])), float(np.nanmean(a[N_IN:N_IN + N_FIRST_OUT]))


def stages_for(root: Path, case_ids: Sequence[str], clutter: np.ndarray | None = None) -> dict[str, str]:
    """Stage of every case; each frame is read once even when cases overlap."""
    from nhabe.data.reader import read_png

    index = read_index(root, STREAM)
    cache: dict[str, float] = {}

    def area(slot: str) -> float:
        if slot not in cache:
            cache[slot] = echo_area(decode_png(read_png(Path(root) / index[slot]["png"])), clutter)
        return cache[slot]

    out = {}
    for e in case_ids:
        slots = EventWindow.from_id(e).slots
        a = [area(s) if N_IN - N_LAST_IN <= i < N_IN + N_FIRST_OUT else np.nan for i, s in enumerate(slots)]
        out[e] = stage(*case_areas(a))
    return out


def main() -> None:
    from nhabe.data.masks import load_clutter
    from nhabe.data.splits import load_split
    from nhabe.paths import REPO

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("--split", default="val")
    args = p.parse_args()
    if args.split.startswith("test"):
        raise SystemExit("counting stages on test is part of the frozen test scoring (D-31), not done here")
    ids = load_split(REPO / "meta/splits/NHB_CD1_hyb.json", args.split, root=args.root)
    st = stages_for(args.root, ids, load_clutter(REPO / "meta/clutter"))
    counts = Counter(st.values())
    out = REPO / "runs" / "lifecycle" / f"{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"split": args.split, "counts": {s: counts.get(s, 0) for s in STAGES},
                               "stages": st}, indent=1) + "\n")
    print(f"{args.split}: {dict(counts)} -> {out}")


if __name__ == "__main__":
    main()

"""Monthly calibration check (SPEC §3.4, M0-04): report only, nothing is corrected.

Per month, over rainy frames (index cov20 >= 1 %): frame count, max-dBZ quantiles, median cov35/cov20 and mean
rain. Months whose numbers sit far from the rest (11/2021, 05/2022, 01/2023 were flagged earlier) point at
calibration drift or residual clutter. 04–06/2023 (test) is included as statistics of the input data only.
"""

from __future__ import annotations

from collections import defaultdict
from statistics import median

import numpy as np

RAINY_COV20 = 0.01


def monthly_stats(index: dict[str, dict[str, str]], rainy_cov20: float = RAINY_COV20) -> dict[str, dict]:
    frames: dict[str, int] = defaultdict(int)
    rainy: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for slot, row in index.items():
        month = f"{slot[:4]}-{slot[4:6]}"
        frames[month] += 1
        cov20 = float(row["cov20"])
        if cov20 >= rainy_cov20:
            rainy[month].append((float(row["max_dbz"]), float(row["cov35"]) / cov20, float(row["mean_rain"])))
    out = {}
    for month in sorted(frames):
        r = rainy.get(month, [])
        entry: dict = {"frames": frames[month], "rainy_frames": len(r), "rainy_frac": round(len(r) / frames[month], 4)}
        if r:
            mx = np.array([x[0] for x in r])
            entry |= {
                "max_dbz_p50": round(float(np.quantile(mx, 0.5)), 1),
                "max_dbz_p90": round(float(np.quantile(mx, 0.9)), 1),
                "max_dbz_p99": round(float(np.quantile(mx, 0.99)), 1),
                "cov35_over_cov20_median": round(median(x[1] for x in r), 4),
                "mean_rain_median": round(median(x[2] for x in r), 4),
            }
        out[month] = entry
    return out


def same_month_ratio(stats: dict[str, dict], key: str = "cov35_over_cov20_median",
                     min_rainy: int = 50) -> dict[str, float]:
    """value / median of the same calendar month in the other years (months with >= `min_rainy` rainy frames).

    Compares like with like (season), which the 55 dBZ cap and the wet/dry cycle make necessary: max-dBZ quantiles
    saturate at 55 in most wet months, and cov35/cov20 is naturally lower in the dry season."""
    ok = {m: v[key] for m, v in stats.items() if v["rainy_frames"] >= min_rainy and key in v}
    out = {}
    for m, x in ok.items():
        others = [y for n, y in ok.items() if n[5:] == m[5:] and n != m]
        if others:
            out[m] = round(x / float(np.median(others)), 3)
    return out


def flag_outliers(stats: dict[str, dict], key: str = "cov35_over_cov20_median", low: float = 0.5,
                  min_rainy: int = 50) -> dict[str, float]:
    """Months whose `key` is below `low` × the same calendar month in other years (report only, nothing corrected)."""
    return {m: r for m, r in same_month_ratio(stats, key, min_rainy).items() if r < low}

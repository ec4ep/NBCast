from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np
import pytest

from nhabe.data.catalog import PPI_STREAM, STREAM, EventWindow

REAL_ROOT = Path(os.environ.get("NHABE_DATA", Path.home() / "nowcastnet-rewritten/data/nhabe"))
SIZE = 64


def _write_png(path: Path, a: np.ndarray) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), a)


def make_root(tmp: Path, event_ids: tuple[str, ...] = ("202108011200",), size: int = SIZE,
              cov20: dict[str, float] | None = None, gain: dict[str, float] | None = None) -> Path:
    """Tiny radar_prep-like root: hyb = 1 mm/h + frame number, no coverage in the top 4 rows, ppi blanked in the
    left 8 columns. `cov20` sets the index cov20 of every frame of the given events (default 0.1 = rainy);
    `gain` multiplies the rain of the given events (default 1), so that cases can differ."""
    rows: dict[str, dict[str, dict]] = {STREAM: {}, PPI_STREAM: {}}
    for event_id in event_ids:
        for k, s in enumerate(EventWindow.from_id(event_id).slots):
            hyb = np.full((size, size), int((1.0 + k + 3) * (gain or {}).get(event_id, 1.0) * 10), np.uint16)
            hyb[:4] = 0  # no coverage in the top 4 rows
            ppi = hyb.copy()
            ppi[:, :8] = 0  # blocked sector, filled from cmax in the hybrid frame
            for stream, a in ((STREAM, hyb), (PPI_STREAM, ppi)):
                rel = f"frames/{stream}/{s[:8]}/{s}.png"
                _write_png(tmp / rel, a)
                rows[stream][s] = {"slot": s, "png": rel, "kind": "HYB", "valid_frac": "0.9",
                                   "cov20": str((cov20 or {}).get(event_id, 0.1)), "cov35": "0.01",
                                   "max_dbz": "40.0", "mean_rain": "0.5"}
    (tmp / "index").mkdir(exist_ok=True)
    for stream, rr in rows.items():
        with open(tmp / "index" / f"{stream}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(next(iter(rr.values()))))
            w.writeheader()
            w.writerows(rr[s] for s in sorted(rr))
    (tmp / "events" / STREAM).mkdir(parents=True)
    (tmp / "events" / STREAM / "events.csv").write_text("event,start_utc,mean_cov20,max_cov20\n" + "".join(
        f"{e},{EventWindow.from_id(e).start.isoformat()},0.1,0.1\n" for e in event_ids))
    return tmp


@pytest.fixture(scope="session")  # a plain function: usable from module-scoped fixtures
def root_factory():
    """`make_root` for tests that need more events, another grid size or dry frames."""
    return make_root


@pytest.fixture
def synthetic_root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


@pytest.fixture
def real_root() -> Path:
    if not (REAL_ROOT / "index" / f"{STREAM}.csv").exists():
        pytest.skip(f"real data not found at {REAL_ROOT} (set NHABE_DATA); runs on the GPU host")
    return REAL_ROOT

"""Where code may write (CONSTRAINTS C6): only runs/, predictions/ and meta/ of this checkout.

The radar data, the NowcastNet weights, the raw archives and the thesis text live elsewhere and are
never written to; resolving the path first stops `..` tricks.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = Path.home() / "nowcastnet-rewritten" / "data" / "nhabe"  # radar_prep output on the GPU host (read only)
WRITABLE = ("runs", "predictions", "meta")


def assert_writable(path: Path | str, roots: Sequence[Path | str] | None = None) -> Path:
    p = Path(path).resolve()
    allowed = [REPO / r for r in WRITABLE] if roots is None else [Path(r).resolve() for r in roots]
    if not any(p == a or a in p.parents for a in allowed):
        raise PermissionError(f"refusing to write {p}: outside {[str(a) for a in allowed]} (CONSTRAINTS C6)")
    return p

"""Input variants for sensitivity checks: the same forecaster on a changed input; truth and masks unchanged.

M0-13 (SPEC §3.2): how much does the cmax-filled blocked sector of the hybrid frames move a reference that cannot
learn around it? `PpiInput` gives the wrapped forecaster the 0.5° PPI frames instead: no data (NaN) where the beam
is blocked. Outside that sector the two streams are identical (checked 27/10 on 120 val_indep frames: equal on
every pixel where both have data, no pixel with data in PPI only), so this is the hybrid input with `filled`
(nhabe.data.masks) set to NaN.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from nhabe.data.catalog import N_IN, PPI_STREAM, EventWindow, read_index
from nhabe.data.codec import decode_png
from nhabe.data.reader import read_png


class PpiInput:
    def __init__(self, inner, root: Path, ppi_stream: str = PPI_STREAM):
        self.inner, self.root, self.ppi_stream = inner, Path(root), ppi_stream
        self.name, self.n_members = f"{inner.name}_ppinan", inner.n_members
        self.cpu_parallel = getattr(inner, "cpu_parallel", False)
        self._ppi: dict | None = None  # read on first use, so a pickled copy for eval workers stays small

    def ppi_input(self, x: np.ndarray, event_id: str) -> np.ndarray:
        """The PPI frames of the input slots, with the hybrid input's NaN kept (no coverage, clutter)."""
        if self._ppi is None:
            self._ppi = read_index(self.root, self.ppi_stream)
        slots = EventWindow.from_id(event_id).slots[:N_IN]
        missing = [s for s in slots if s not in self._ppi]
        if missing:  # radar_prep builds every hybrid frame from a PPI frame: a broken catalogue
            raise KeyError(f"event {event_id}: input frames without a PPI frame: {missing}")
        ppi = decode_png(np.stack([read_png(self.root / self._ppi[s]["png"]) for s in slots]))
        ppi[np.isnan(x)] = np.nan
        return ppi.astype(np.float32)

    def predict(self, x: np.ndarray, *, event_id: str, seed: int) -> np.ndarray:
        return self.inner.predict(self.ppi_input(x, event_id), event_id=event_id, seed=seed)

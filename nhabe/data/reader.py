"""Load one 29-frame event as mm/h plus the masks of SPEC §3.2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .catalog import N_IN, PPI_STREAM, STREAM, EventWindow, read_index
from .codec import decode_png
from .masks import MaskConfig, eval_mask, filled, loss_mask


def read_png(path: Path) -> np.ndarray:
    import cv2

    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a is None or a.dtype != np.uint16:
        raise OSError(f"cannot read uint16 PNG {path}")
    return a


@dataclass
class EventArrays:
    event_id: str
    x: np.ndarray  # (9, H, W) float32 mm/h, NaN = no coverage or clutter
    y: np.ndarray  # (20, H, W) float32 mm/h, NaN = no coverage or clutter
    loss_mask: np.ndarray  # (20, H, W) bool
    eval_mask: np.ndarray  # (20, H, W) bool


class EventReader:
    """Reads frames from the read-only radar_prep output (`data/nhabe`)."""

    def __init__(self, root: Path, *, clutter: np.ndarray | None = None, mask_cfg: MaskConfig = MaskConfig(),
                 stream: str = STREAM, ppi_stream: str = PPI_STREAM):
        self.root = Path(root)
        self.clutter = clutter
        self.mask_cfg = mask_cfg
        self.hyb = read_index(self.root, stream)
        self.ppi = read_index(self.root, ppi_stream) if mask_cfg.exclude_filled else {}

    def _png(self, index: dict, slot: str) -> np.ndarray:
        return read_png(self.root / index[slot]["png"])

    def load(self, event_id: str) -> EventArrays:
        ev = EventWindow.from_id(event_id)
        missing = [s for s in ev.slots if s not in self.hyb]
        if missing:
            raise KeyError(f"event {event_id}: slots missing from the index: {missing}")
        png = np.stack([self._png(self.hyb, s) for s in ev.slots])
        rain = decode_png(png)
        if self.clutter is not None and self.mask_cfg.use_clutter:
            rain[:, self.clutter] = np.nan
        cov = ~np.isnan(rain[N_IN:])
        if self.mask_cfg.exclude_filled:
            no_ppi = [s for s in ev.slots[N_IN:] if s not in self.ppi]
            if no_ppi:  # radar_prep builds every hybrid frame from a PPI frame, so this means a broken catalogue
                raise KeyError(f"event {event_id}: hybrid frames without a PPI frame: {no_ppi}")
            fill = np.stack([filled(png[N_IN + i], self._png(self.ppi, s)) for i, s in enumerate(ev.slots[N_IN:])])
        else:
            fill = np.zeros_like(cov)
        lm = loss_mask(cov, fill, None, self.mask_cfg)  # clutter is already NaN, hence outside `cov`
        return EventArrays(event_id, rain[:N_IN], rain[N_IN:], lm, eval_mask(cov, fill, None, self.mask_cfg))

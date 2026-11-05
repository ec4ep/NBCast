"""Column-maximum frames for B4-cmax (D-62): vertical structure the low-level hybrid scan does not see.

A developing cell is strong aloft before its rain reaches the 0.5° scan: on val, where the hybrid scan was dry
(< 1 mm/h, no heavy rain within 5 km), heavy rain within 5 km at +60 min was 2.9 times as frequent when the column
maximum was >= 5 mm/h (D-62 pre-check). Channels per case: T(cmax) of the last three input frames (stream
NHB_CD1_cmax, same grid and codec as the rain frames; a missing frame or no coverage is 0) and one channel that is
1 when all three frames exist.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .catalog import N_IN, EventWindow, read_index
from .codec import T, decode_png
from .reader import read_png

CMAX_STREAM = "NHB_CD1_cmax"
N_CMAX = 4
GRID = 512  # radar_prep's grid side, for a case whose three cmax frames are all missing


class CmaxReader:
    def __init__(self, root: Path, stream: str = CMAX_STREAM):
        self.root = Path(root)
        self.index = read_index(self.root, stream)

    def input(self, event_id: str) -> np.ndarray:
        """float32 (N_CMAX, H, W) of one case."""
        frames = []
        for s in EventWindow.from_id(event_id).slots[N_IN - 3:N_IN]:
            row = self.index.get(s)
            frames.append(None if row is None else T(np.nan_to_num(decode_png(read_png(self.root / row["png"])))))
        shape = next((f.shape for f in frames if f is not None), (GRID, GRID))  # none of the three: all zero
        out = [f if f is not None else np.zeros(shape, np.float32) for f in frames]
        out.append(np.full(shape, float(all(f is not None for f in frames)), np.float32))
        return np.stack(out).astype(np.float32)


class CmaxCrops:
    """Crops (WeightedCrops) plus "cmax" (N_CMAX, crop, crop), cut at the same window as the rain crop."""

    def __init__(self, crops, reader: CmaxReader):
        self.crops, self.reader = crops, reader
        self.sample_weights = crops.sample_weights

    def set_epoch(self, epoch: int) -> None:
        self.crops.set_epoch(epoch)

    def __len__(self) -> int:
        return len(self.crops)

    def __getitem__(self, k: int) -> dict:
        item = self.crops[k]
        r0, c0 = (int(v) for v in item["origin"])
        c = item["x"].shape[-1]  # the crop side, also when the crops are already wrapped
        item["cmax"] = self.reader.input(item["event_id"])[:, r0:r0 + c, c0:c0 + c]
        return item

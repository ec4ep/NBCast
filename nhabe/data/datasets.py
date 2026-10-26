"""Training crops and evaluation events (SPEC §3.5). The test split is refused for training and selection (C7)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np

from .reader import EventArrays, EventReader
from .splits import SPLITS, require_not_test

PURPOSES = ("select", "report")


class TrainCrops:
    """Map-style dataset (usable as a torch Dataset): item i = random `crop`² window of event i.

    Returns float32 arrays in mm/h with NaN -> 0 and the loss mask; models normalise inside their adapter.
    The crop position depends on (seed, epoch, i) only, so a run is reproducible.
    """

    def __init__(self, reader: EventReader, event_ids: Sequence[str], split: str, *, crop: int = 256, seed: int = 0):
        require_not_test(split, "training")
        self.reader, self.event_ids, self.crop, self.seed, self.epoch = reader, list(event_ids), crop, seed, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.event_ids)

    def __getitem__(self, i: int) -> dict[str, np.ndarray | str]:
        ev = self.reader.load(self.event_ids[i])
        h, w = ev.x.shape[-2:]
        rng = np.random.default_rng((self.seed, self.epoch, i))
        r0, c0 = (int(rng.integers(0, n - self.crop + 1)) for n in (h, w))
        win = (slice(None), slice(r0, r0 + self.crop), slice(c0, c0 + self.crop))
        return {
            "event_id": ev.event_id,
            "x": np.nan_to_num(ev.x[win]),
            "y": np.nan_to_num(ev.y[win]),
            "mask": ev.loss_mask[win],
        }


def eval_events(reader: EventReader, event_ids: Sequence[str], split: str, purpose: str) -> Iterator[EventArrays]:
    """Full 512² events with NaN kept (the harness and adapters decide how to fill).

    purpose='select' (checkpoint / hyperparameter choice) refuses the test split; 'report' allows it.
    """
    if purpose not in PURPOSES:
        raise ValueError(f"unknown purpose {purpose!r}; expected one of {PURPOSES}")
    if purpose == "select":
        require_not_test(split, "model selection")
    elif split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    for e in event_ids:
        yield reader.load(e)

"""Persistence: the last observed frame repeated for every lead; no data reads as no rain."""

from __future__ import annotations

import numpy as np

from nhabe.data.catalog import N_OUT


class Persistence:
    name = "persistence"
    n_members = 1
    cpu_parallel = True  # stateless and CPU-only: `nhabe eval` may copy it into worker processes

    def predict(self, x: np.ndarray, *, event_id: str, seed: int) -> np.ndarray:
        last = np.nan_to_num(x[-1]).astype(np.float32)
        return np.repeat(last[None, None], N_OUT, axis=1)

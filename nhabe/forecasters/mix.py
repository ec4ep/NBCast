"""Mixture of models scored as one ensemble (D-60: B4 + NowcastNet-FT GAN).

Each model gets the same weight: its members are repeated up to the least common multiple of the member counts
(B4's one forecast eight times next to the GAN's eight members), so the harness's PMM, CRPS and member fractions
see an equal-weight mixture. The exceedance probability is the mean over the models of each model's own
probability: its exceedance head when it has one at the same thresholds, otherwise its member fractions.
"""

from __future__ import annotations

from math import lcm

import numpy as np

from nhabe.eval.ensemble import exceedance_probability

PROB_THRESHOLDS = (5.0, 10.0, 20.0)  # as nhabe.eval.harness.PROB_THRESHOLDS


class ModelMix:
    def __init__(self, models: list, name: str, thresholds: tuple[float, ...] = PROB_THRESHOLDS):
        if len(models) < 2:
            raise ValueError(f"a mixture needs at least 2 models, got {len(models)}")
        self.models, self.name = models, name
        counts = [m.n_members for m in models]
        self.reps = [lcm(*counts) // n for n in counts]
        self.n_members = lcm(*counts) * len(models)
        self.exceedance_thresholds = tuple(thresholds)
        self.exceedance_probs: np.ndarray | None = None
        self.checkpoint = None  # every model's checkpoint(s): `checkpoints`, all hashed into the eval's model_id
        self.checkpoints = [c for m in models
                            for c in (getattr(m, "checkpoints", None) or [getattr(m, "checkpoint", None)])
                            if c is not None]

    def predict(self, x: np.ndarray, *, event_id: str, seed: int) -> np.ndarray:
        ys, probs = [], []
        for m, r in zip(self.models, self.reps, strict=True):
            y = m.predict(x, event_id=event_id, seed=seed)
            ys.append(np.repeat(y, r, axis=0))
            own = getattr(m, "exceedance_probs", None)
            if own is not None and tuple(getattr(m, "exceedance_thresholds", None) or ()) == self.exceedance_thresholds:
                probs.append(own)
            else:  # (leads, K, H, W) -> (K, leads, H, W), the layout of an exceedance head
                probs.append(exceedance_probability(y, self.exceedance_thresholds).transpose(1, 0, 2, 3))
        self.exceedance_probs = np.mean(probs, axis=0).astype(np.float32)
        return np.concatenate(ys)

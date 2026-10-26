"""Contract between the shared training loop and the models it trains (D-20, SPEC §8).

The loop owns: data (importance-sampled 256² crops of train windows, never test — C7), bf16 autocast,
one AdamW per optimizer name with a cosine schedule, the 12-hour cap (D-27), JSONL logs, checkpoints,
monitoring on `val_indep` and the final choice by P on all `val_cases` (D-31).
The model owns: its normalisation, its losses, and the order of backward/step (a GAN updates D then G).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import torch

from nhabe.forecasters.base import Forecaster


@dataclass
class TrainConfig:
    run: str  # names runs/<run>/
    model: str  # key of the model registry
    model_args: dict[str, Any] = field(default_factory=dict)
    lr: float = 1e-3
    weight_decay: float = 0.05
    batch_size: int = 4
    crop: int = 256  # informational only: the crop size is the sampler's (meta/sampler/weights.json, SamplerConfig)
    max_steps: int = 100_000
    max_hours: float = 12.0  # D-27: 12 GPU-hours per main run, 6 per axis-D run
    final_reserve_h: float = 0.75  # kept out of max_hours for the best-vs-last choice on all val cases
    val_every: int = 2_000  # steps between val_indep monitoring passes
    ckpt_every: int = 1_000  # steps between ckpt_last saves (a crash loses at most this many steps)
    log_every: int = 50
    seed: int = 0
    bf16: bool = True
    num_workers: int = 6
    clip_grad: float = 1.0
    days_fraction: float = 1.0  # axis D (D-27): 0.25 = 25 % of train days, nested, seed 0
    init: str | None = None  # checkpoint to start from (pretrain -> fine-tune)
    velocity: bool = False  # direction C: batches carry "vel" (13 CD2 channels); implies velocity_subset
    velocity_subset: bool = False  # train and validate on the cases with velocity only (C-base, SPEC §7.6)


class TrainableModel(Protocol):
    name: str

    def param_groups(self, cfg: TrainConfig) -> dict[str, list[dict[str, Any]]]:
        """Optimizer name -> torch param groups (a group may set its own "lr", e.g. evolution net at 1/10)."""
        ...

    def training_step(self, batch: dict[str, torch.Tensor], opt: dict[str, torch.optim.Optimizer],
                      step: int) -> dict[str, float]:
        """One optimisation step, already inside the loop's autocast.

        batch: "x" (B, 9, h, w) and "y" (B, 20, h, w) float32 mm/h with NaN -> 0, "mask" (B, 20, h, w) bool
        (the loss mask of SPEC §3.2), all on the model's device. Do zero_grad / backward / clip / step for
        every optimizer in `opt`, in the order the model needs. Return plain floats to log ("loss" required).
        """
        ...

    def forecaster(self) -> Forecaster:
        """Eval-mode adapter on the full 512² grid with this model's normalisation (validation and `nhabe eval`)."""
        ...

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state: dict[str, Any]) -> Any: ...

"""Models the shared loop can train: config `model = "<key>"`, `model_args` are passed to the constructor.

One line per model; each owner adds its own entry (TASKS: H = model_b/model_a, D = nowcastnet_ft).
"""

from __future__ import annotations

from collections.abc import Callable

from nhabe.models.earthformer import Earthformer
from nhabe.models.model_a import ModelA
from nhabe.models.model_b import ModelB
from nhabe.models.nowcastnet_ft import NowcastNetFT
from nhabe.models.stldm import STLDM

from .api import TrainableModel, TrainConfig

TRAIN_MODELS: dict[str, Callable[[TrainConfig], TrainableModel]] = {
    "model_a": lambda cfg: ModelA(cfg, **cfg.model_args),
    "model_b": lambda cfg: ModelB(cfg, **cfg.model_args),
    "nowcastnet_ft": lambda cfg: NowcastNetFT(cfg, **cfg.model_args),
    "stldm": lambda cfg: STLDM(cfg, **cfg.model_args),
    "earthformer": lambda cfg: Earthformer(cfg, **cfg.model_args),  # D-71 baseline
}

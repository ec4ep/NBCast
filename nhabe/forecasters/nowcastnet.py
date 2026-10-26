"""NowcastNet zero-shot (US MRMS weights) as a Forecaster, at 1 km or pooled to 2 km (SPEC §7.2, D-32).

Input like the rewrite's RadarDataset: mm/h clipped to [0, 128], no data read as 0. Noise of member i is the
i-th block of one `default_rng(seed)` stream, so member 0 equals tools/nowcast_events.py for the same case.
Members run one at a time by default (`chunk=1`): the evolution step samples with nearest-neighbour
warping, so the tiny float differences between cuDNN algorithms picked for other batch sizes flip source
pixels and grow over 20 steps (up to ~38 mm/h on 2% of pixels for batch 4). Batch 1 reproduces
tools/nowcast_events.py exactly and was not slower (8 members: 1.09 s vs 1.11 s at batch 4, RTX 3060).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from nhabe.data.catalog import N_OUT

WEIGHTS = Path.home() / "nowcastnet-rewritten" / "data" / "weights" / "nowcastnet.pt"
NOISE_CHANNELS = 32

ModelFn = Callable[[np.ndarray, np.ndarray], np.ndarray]  # (B, 9, h, w), (B, 32, h/32, w/32) -> (B, 20, h, w)


def pool_mean(x: np.ndarray, pool: int) -> np.ndarray:
    """Block mean over covered pixels; a block with no coverage stays NaN (as tools/ablation_preproc.py)."""
    n, h, w = x.shape
    blocks = x.reshape(n, h // pool, pool, w // pool, pool)
    with np.errstate(invalid="ignore"):
        cnt = (~np.isnan(blocks)).sum(axis=(2, 4))
        tot = np.nansum(blocks, axis=(2, 4))
        return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def member_noise(seed: int, n_members: int, size: int) -> np.ndarray:
    side = size // 32
    return np.random.default_rng(seed).standard_normal((n_members, NOISE_CHANNELS, side, side)).astype(np.float32)


def load_model(size: int, batch: int, device: str, weights: Path = WEIGHTS) -> ModelFn:
    import torch
    from nowcastnet.model.nowcastnet import NowcastNet
    from nowcastnet.utils.parsing import InferenceConfig

    cfg = InferenceConfig(dataset_path="", weights_path=str(weights), device=device, image_height=size,
                          image_width=size, batch_size=batch)
    cfg.total_length = cfg.input_length + cfg.pred_length
    cfg.generator_decoder_input_channels = cfg.generator_base_channels * 10
    model = NowcastNet(cfg)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.to(device).eval()

    def run(x: np.ndarray, noise: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            y = model(torch.from_numpy(x).to(device), torch.from_numpy(noise).to(device))
        return y.float().cpu().numpy()

    return run


class NowcastNetZS:
    def __init__(self, *, pool: int = 1, n_members: int = 8, chunk: int = 1, device: str = "cuda:0",
                 model_fn: ModelFn | None = None, size: int = 512):
        if n_members % chunk:
            raise ValueError(f"n_members ({n_members}) must be a multiple of chunk ({chunk})")
        self.pool, self.n_members, self.chunk = pool, n_members, chunk
        self.name = "nowcastnet_zs" if pool == 1 else f"nowcastnet_zs_{pool}km"
        self.size = size // pool
        self.model_fn = model_fn or load_model(self.size, chunk, device)

    def predict(self, x: np.ndarray, *, event_id: str, seed: int) -> np.ndarray:
        if self.pool > 1:
            x = pool_mean(x, self.pool)
        x = np.clip(np.nan_to_num(x), 0, 128).astype(np.float32)
        noise = member_noise(seed, self.n_members, self.size)
        out = []
        for i in range(0, self.n_members, self.chunk):
            batch = np.repeat(x[None], self.chunk, axis=0)
            out.append(self.model_fn(batch, noise[i: i + self.chunk]))
        y = np.concatenate(out)[:, :N_OUT]
        if self.pool > 1:
            y = np.repeat(np.repeat(y, self.pool, axis=2), self.pool, axis=3)
        return np.maximum(y, 0).astype(np.float32)

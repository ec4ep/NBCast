"""Earthformer baseline (D-71): the cuboid-attention Transformer of Gao et al. (NeurIPS 2022), vendored at
third_party/earthformer (commit 7732b03), with the architecture of its SEVIR config (cfg_sevir.yaml).

Differences from the paper's SEVIR run, all forced by the Nha Be problem or the shared protocol:
- shape: 9 -> 20 frames on the 512² grid (SEVIR: 13 -> 12 at 384²). The stack-conv downscale is chosen so the
  latent grid stays 32 x 32 as in SEVIR (512: 4-2-2, SEVIR 384: 3-2-2).
- whole frames: Earthformer's positional embeddings and axial cuboids are tied to the input size, so a model
  trained on the loop's 256² crops could not forecast the 512² grid without tiling. It trains on whole 512² frames
  instead (`FullFrames`), batch 1: measured 13/11 on the RTX 3060, 8.6 GB and 0.61 s per fp32 step (the B models:
  256² crops, batch 2). Windows are importance-sampled with the mean of their crop weights.
- loss: MSE in T = log1p space on the loss mask, as for SimVP-MSE (B0); the paper uses MSE on scaled data.
- optimisation: the shared loop (AdamW, 500-step warmup then cosine, 12-hour cap, clip 1.0, bf16 autocast) with
  the paper's lr 1e-3 and weight decay 0 (set in the train TOML).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from nhabe.data.codec import T
from nhabe.paths import REPO
from nhabe.train.api import TrainConfig

from .model_b import TorchForecaster

THIRD_PARTY = Path(__file__).resolve().parents[2] / "third_party" / "earthformer"
N_IN, N_OUT = 9, 20


def _cuboid_transformer():
    if str(THIRD_PARTY) not in sys.path:
        sys.path.insert(0, str(THIRD_PARTY))
    from earthformer.cuboid_transformer.cuboid_transformer import CuboidTransformerModel

    return CuboidTransformerModel


# stack-conv downscale factors that bring the grid side to the 32 x 32 latent grid (384 = the SEVIR config itself;
# 64 only for unit tests)
DOWNSCALE = {512: [4, 2, 2], 384: [3, 2, 2], 256: [2, 2, 2], 64: [2, 1, 1]}


def downscale_list(size: int) -> list[int]:
    if size not in DOWNSCALE:
        raise ValueError(f"no stack-conv downscale for grid side {size} (known: {sorted(DOWNSCALE)})")
    return DOWNSCALE[size]


def sevir_kwargs(size: int, in_len: int = N_IN, out_len: int = N_OUT, *, base_units: int = 128,
                 checkpoint_level: int = 0) -> dict:
    """CuboidTransformerModel arguments of scripts/cuboid_transformer/sevir/cfg_sevir.yaml at this problem size."""
    return dict(
        input_shape=[in_len, size, size, 1], target_shape=[out_len, size, size, 1],
        base_units=base_units, block_units=None, scale_alpha=1.0, enc_depth=[1, 1], dec_depth=[1, 1],
        enc_use_inter_ffn=True, dec_use_inter_ffn=True, dec_hierarchical_pos_embed=False,
        downsample=2, downsample_type="patch_merge",
        enc_attn_patterns=["axial"] * 2, dec_self_attn_patterns=["axial"] * 2,
        dec_cross_attn_patterns=["cross_1x1"] * 2, dec_cross_last_n_frames=None, dec_use_first_self_attn=False,
        num_heads=4, attn_drop=0.1, proj_drop=0.1, ffn_drop=0.1, upsample_type="upsample", ffn_activation="gelu",
        gated_ffn=False, norm_layer="layer_norm",
        num_global_vectors=8, use_dec_self_global=False, dec_self_update_global=True, use_dec_cross_global=False,
        use_global_vector_ffn=False, use_global_self_attn=True, separate_global_qkv=True, global_dim_ratio=1,
        initial_downsample_type="stack_conv", initial_downsample_activation="leaky",
        initial_downsample_stack_conv_num_layers=3, initial_downsample_stack_conv_dim_list=[16, 64, base_units],
        initial_downsample_stack_conv_downscale_list=downscale_list(size),
        initial_downsample_stack_conv_num_conv_list=[2, 2, 2],
        padding_type="zeros", z_init_method="zeros", checkpoint_level=checkpoint_level, pos_embed_type="t+h+w",
        use_relative_pos=True, self_attn_use_final_proj=True,
        attn_linear_init_mode="0", ffn_linear_init_mode="0", conv_init_mode="0", down_up_linear_init_mode="0",
        norm_init_mode="0",
    )


class FullFrames:
    """Whole-frame view of the loop's `WeightedCrops`: one item per training window (same windows, never test),
    sampled with the mean weight of its crops, so rainy windows stay as likely as under the crop sampler."""

    def __init__(self, crops):
        self.reader, self.ids, self.seed, self.epoch = crops.reader, crops.ids, crops.seed, 0
        self.sample_weights = np.asarray(crops.sample_weights, dtype=np.float64).reshape(len(self.ids), -1).mean(1)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, k: int) -> dict[str, np.ndarray | str]:
        ev = self.reader.load(self.ids[int(k)])
        return {"event_id": ev.event_id, "x": np.nan_to_num(ev.x), "y": np.nan_to_num(ev.y), "mask": ev.loss_mask,
                "origin": np.array([0, 0])}


class Earthformer(nn.Module):
    full_frame = True  # the loop then trains on `FullFrames` instead of 256² crops

    def __init__(self, cfg: TrainConfig, *, size: int = 512, base_units: int = 128, checkpoint_level: int = 0):
        super().__init__()
        self.cfg, self.name, self.size = cfg, cfg.run, size
        self.net = _cuboid_transformer()(**sevir_kwargs(size, base_units=base_units,
                                                         checkpoint_level=checkpoint_level))
        self.velocity_reader = None

    def forward_t(self, x_mm: torch.Tensor) -> torch.Tensor:
        """(B, 9, H, W) mm/h -> (B, 20, H, W) forecast in T space."""
        if x_mm.shape[-2:] != (self.size, self.size):
            raise ValueError(f"{self.name}: input {tuple(x_mm.shape[-2:])}, the model is built for {self.size}²")
        return self.net(T(x_mm).unsqueeze(-1)).squeeze(-1)

    def predict_mm(self, x_mm: torch.Tensor) -> torch.Tensor:
        return torch.expm1(self.forward_t(x_mm).float()).clamp(min=0)

    def param_groups(self, cfg: TrainConfig) -> dict[str, list[dict]]:
        return {"main": [{"params": list(self.parameters())}]}

    def losses(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        pred_t = self.forward_t(batch["x"]).float()
        mask = batch["mask"]
        pixel = (((pred_t - T(batch["y"])) ** 2) * mask).sum() / mask.sum().clamp(min=1)
        return {"loss_pixel": pixel, "loss": pixel}

    def training_step(self, batch, opt, step):
        terms = self.losses(batch)
        opt["main"].zero_grad(set_to_none=True)
        terms["loss"].backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), self.cfg.clip_grad)
        opt["main"].step()
        return {k: float(v.detach()) for k, v in terms.items()}

    def forecaster(self) -> TorchForecaster:
        return TorchForecaster(self, self.name)


def load_trained(train_config: Path, ckpt: Path | str = "selected", device: str = "cpu") -> Earthformer:
    """Earthformer of a finished run, weights from `ckpt` ("selected" = runs/<run>/selected.json's choice)."""
    import dataclasses
    import json

    import tomlkit

    raw = tomlkit.parse((REPO / train_config).read_text()).unwrap()
    fields = {f.name for f in dataclasses.fields(TrainConfig)}
    cfg = TrainConfig(**{k: v for k, v in raw.items() if k in fields})
    if ckpt == "selected":
        run_dir = REPO / "runs" / cfg.run
        ckpt = run_dir / f"ckpt_{json.loads((run_dir / 'selected.json').read_text())['chosen']}.pt"
    model = Earthformer(cfg, **cfg.model_args)
    model.load_state_dict(torch.load(REPO / ckpt, map_location="cpu")["model"])
    model.checkpoint = REPO / ckpt  # its sha256 goes into the eval's model_id
    return model.to(device).eval()


def eval_forecaster(cfg: dict) -> TorchForecaster:
    """Forecaster for `nhabe eval` (MODELS["earthformer"]); eval TOML keys as for model_b: train_config, ckpt, name,
    device."""
    model = load_trained(Path(cfg["train_config"]), cfg.get("ckpt", "selected"), cfg.get("device", "cuda:0"))
    f = model.forecaster()
    f.name, f.checkpoint = cfg.get("name", model.name), model.checkpoint
    return f

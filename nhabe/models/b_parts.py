"""Building blocks of B3/B4 (SPEC §7.4, ADR-0004, TASKS M2-04/M2-05); ModelB (model_b.py) wires them in.

B3, physics prior + residual:
    E = NowcastNet EvolutionNetwork (from the MRMS weights, or random for the axis-D "from scratch" row)
    x_evo = 20 evolution steps from the last frame, nearest warp + intensity (the NowcastNet evolved field
            exactly) in train() and eval() alike. While training its gradient is straight-through the bilinear
            advection (value nearest, gradient bilinear), so the motion learns from every loss without the
            residual network ever seeing a different (blurred) prior in training than in scoring.
    R = SimVP-v2 on residual_input(x, x_evo) = [T(x_evo) 20, T(x) 9] -> Δ;  ŷ = compose(x_evo, Δ)
        The observed frames come LAST: SimVP's full-resolution skip is the last input frame, which stays the last
        observation as in B0-B2, so B3 differs from B2 by the prior alone.
    loss += λ_evo · prior_loss(...)  (J_evo of nhabe.models.evolution, on the same loss mask)
B4, exceedance branch:
    ExceedanceHead: a 1×1 conv shared by all leads on SimVP's last decoder features -> P(y ≥ k), k = 5/10/20 mm/h
    loss += λ_cls · exceedance_loss(...) = BCE with logits + soft Dice, float32 even under bf16 autocast.
The rain field ŷ is what is scored; the probabilities are a secondary product (Brier, reliability).

BatchNorm / spectral norm of the pretrained evolution network stay in eval() (`freeze_norm`), as in NowcastNet-FT:
its weights learn, its normalisation statistics do not drift.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812 — the torch convention, as in the nowcastnet library
from torch import nn

from nhabe.data.codec import T, T_inv
from nhabe.forecasters.nowcastnet import WEIGHTS

from .evolution import evolution_loss, evolve

CAP = 128.0
THRESHOLDS = (5.0, 10.0, 20.0)


def evolution_network(weights: Path | None = WEIGHTS) -> nn.Module:
    """NowcastNet's EvolutionNetwork (9 -> 20 intensities + 40 motion channels), loaded from the full checkpoint."""
    from nowcastnet.model.modules.evolution.evolution_network import EvolutionNetwork

    net = EvolutionNetwork(in_channels=9, n_classes=20, base_channels=32, bilinear=True)
    if weights is not None:
        state = torch.load(weights, map_location="cpu")
        net.load_state_dict({k[len("evo_net."):]: v for k, v in state.items() if k.startswith("evo_net.")})
    return net


class EvolutionPrior(nn.Module):
    def __init__(self, *, weights: str | None = str(WEIGHTS), freeze_norm: bool = True, detach: bool = True):
        super().__init__()
        self.net = evolution_network(Path(weights) if weights else None)
        self.freeze_norm, self.detach = freeze_norm, detach
        self.train()  # a freshly built prior must already have frozen norms, before anyone calls .train()

    def train(self, mode: bool = True) -> EvolutionPrior:
        super().train(mode)
        if self.freeze_norm:
            self.net.eval()
        return self

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """x (B, 9, H, W) mm/h (no data = 0) -> x_evo (B, 20, H, W) plus what prior_loss needs."""
        x = x.clamp(0, CAP)
        b, _, h, w = x.shape
        intensity, motion = self.net(x)
        intensity = intensity.reshape(b, 20, 1, h, w).float()
        motion = motion.reshape(b, 20, 2, h, w).float()
        last = x[:, -1:].float()
        evolved = evolve(last, motion, intensity, detach=self.detach)  # for J_evo; "nearest" = NowcastNet's field
        x_evo = evolved["nearest"]
        if self.training:  # straight-through: the value stays nearest, the motion gradient comes from bilinear
            x_evo = x_evo + (evolved["bilinear"] - evolved["bilinear"].detach())
        return {"x_evo": x_evo, "evolved": evolved, "motion": motion}


def prior_loss(y: torch.Tensor, prior_out: dict[str, torch.Tensor], mask: torch.Tensor,
               lam: float = 1e-2) -> torch.Tensor:
    """J_evo on the loss mask (truth capped at 128 like the prior's input)."""
    return evolution_loss(y.clamp(0, CAP).float(), prior_out["evolved"], prior_out["motion"], mask, lam)


def residual_input(x: torch.Tensor, x_evo: torch.Tensor) -> torch.Tensor:
    """-> (B, 29, 1, H, W): [T(x_evo) 20 frames, T(x) 9 frames] as 29 one-channel frames for SimVP(t_in=29); the last
    observation is the last frame, i.e. SimVP's decoder skip, as in B0-B2 (velocity frames go first, ModelB)."""
    return torch.cat((T(x_evo.clamp(min=0)), T(x.clamp(min=0))), 1)[:, :, None]


def compose(x_evo: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """ŷ = max(T⁻¹(T(x_evo) + Δ), 0); Δ = 0 returns the (non-negative) prior."""
    return T_inv(T(x_evo.clamp(min=0)) + delta)


class ExceedanceHead(nn.Module):
    def __init__(self, c_feat: int = 64, thresholds: Sequence[float] = THRESHOLDS):
        super().__init__()
        self.thresholds = tuple(thresholds)
        self.conv = nn.Conv2d(c_feat, len(self.thresholds), 1)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """feat (B, 20, C, H, W) -> logits (B, K, 20, H, W), one 1×1 conv shared by all leads."""
        b, t, c, h, w = feat.shape
        return self.conv(feat.reshape(b * t, c, h, w)).reshape(b, t, -1, h, w).permute(0, 2, 1, 3, 4)


def exceedance_loss(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor,
                    thresholds: Sequence[float] = THRESHOLDS, smooth: float = 1.0) -> torch.Tensor:
    """BCE with logits + soft Dice (mean over thresholds) on the loss mask, in float32.
    logits (B, K, 20, H, W), y (B, 20, H, W) mm/h, mask (B, 20, H, W) bool. Dice is 0 for a perfect forecast and
    finite without events (`smooth`)."""
    if mask.dtype != torch.bool:
        raise TypeError(f"mask must be bool, got {mask.dtype}")
    logits = logits.float()
    thr = torch.tensor(thresholds, dtype=torch.float32, device=y.device)[None, :, None, None, None]
    target = (y.float()[:, None] >= thr - 1e-6).float()  # truth holds multiples of 0.1 mm/h
    m = mask[:, None].expand_as(logits).float()
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * m).sum() / m.sum().clamp_min(1)
    p = torch.sigmoid(logits) * m
    tt = target * m
    inter = (p * tt).sum(dim=(0, 2, 3, 4))
    dice = 1 - (2 * inter + smooth) / (p.sum(dim=(0, 2, 3, 4)) + tt.sum(dim=(0, 2, 3, 4)) + smooth)
    return bce + dice.mean()

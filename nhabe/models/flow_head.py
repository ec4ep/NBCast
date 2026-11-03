"""Residual conditional flow-matching head of model A (D-05, SPEC §7.5, ADR-0005, TASKS M3-01).

The head G is a small pixel-space U-Net. It learns the residual r = T(y) − T(ŷ_B) on top of model B with
straight-path conditional flow matching:

    t ~ U(0, 1) per sample, ε ~ N(0, I),  z_t = (1 − t)·ε + t·r,  target velocity r − ε.

Sampling integrates dz/dt = G(z, t, c) with K Euler steps from t = 0 (z = ε) to t = 1. The noise of member m
depends only on (seed, m), drawn on the CPU, so it is the same for every K, for every ensemble size
(members 0..3 of M = 4 are members 0..3 of M = 8) and on every device.
The conditioning c is assembled by model_a.py: [T(x) 9, T(ŷ_B) 20, T(x_evo) 20] = 49 channels (A-noprior: 29).

The U-Net has convolutions only (no attention), so it runs at 256² for training and 512² for scoring; H and W
must be divisible by 2^(levels − 1).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

import torch
from torch import nn

T_OUT = 20


def time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of t in [0, 1] (scaled by 1000, as diffusion U-Nets do) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10_000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = 1000.0 * t.float()[:, None] * freqs[None]
    return torch.cat((a.sin(), a.cos()), dim=1)


def _norm(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(8, c), c)


class ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, c_emb: int):
        super().__init__()
        self.n1, self.c1 = _norm(c_in), nn.Conv2d(c_in, c_out, 3, padding=1)
        self.emb = nn.Linear(c_emb, c_out)
        self.n2, self.c2 = _norm(c_out), nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.c1(self.act(self.n1(x))) + self.emb(emb)[:, :, None, None]
        h = self.c2(self.act(self.n2(h)))
        return h + self.skip(x)


class FlowHead(nn.Module):
    def __init__(self, c_cond: int, t_out: int = T_OUT, *, base: int = 48, mults: Sequence[int] = (1, 2, 4, 4),
                 n_res: int = 2):
        super().__init__()
        self.c_cond, self.t_out, self.levels = c_cond, t_out, len(mults)
        c_emb = 4 * base
        self.emb = nn.Sequential(nn.Linear(base, c_emb), nn.SiLU(), nn.Linear(c_emb, c_emb))
        self.base = base
        self.inp = nn.Conv2d(t_out + c_cond, base, 3, padding=1)
        chans = [base * m for m in mults]
        self.down = nn.ModuleList()
        skips, c = [base], base
        for i, co in enumerate(chans):
            for _ in range(n_res):
                self.down.append(ResBlock(c, co, c_emb))
                c = co
                skips.append(c)
            if i < len(chans) - 1:
                self.down.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
                skips.append(c)
        self.mid = nn.ModuleList([ResBlock(c, c, c_emb), ResBlock(c, c, c_emb)])
        self.up = nn.ModuleList()
        for i, co in reversed(list(enumerate(chans))):
            for _ in range(n_res + 1):
                self.up.append(ResBlock(c + skips.pop(), co, c_emb))
                c = co
            if i > 0:
                self.up.append(nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                             nn.Conv2d(c, c, 3, padding=1)))
        self.out = nn.Sequential(_norm(c), nn.SiLU(), nn.Conv2d(c, t_out, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)  # starts at zero velocity (stable start; samples are then the noise)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, z_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """z_t (B, 20, H, W), t (B,) in [0, 1], cond (B, c_cond, H, W) -> velocity (B, 20, H, W)."""
        m = 2 ** (self.levels - 1)
        if z_t.shape[-1] % m or z_t.shape[-2] % m:
            raise ValueError(f"H and W must be divisible by {m}, got {tuple(z_t.shape[-2:])}")
        emb = self.emb(time_embedding(t, self.base).to(z_t.dtype))
        h = self.inp(torch.cat((z_t, cond), 1))
        hs = [h]
        for layer in self.down:
            h = layer(h, emb) if isinstance(layer, ResBlock) else layer(h)
            hs.append(h)
        for layer in self.mid:
            h = layer(h, emb)
        for layer in self.up:
            h = layer(torch.cat((h, hs.pop()), 1), emb) if isinstance(layer, ResBlock) else layer(h)
        return self.out(h)


def cfm_loss(head: nn.Module, r: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor,
             weight: torch.Tensor | None = None) -> torch.Tensor:
    """Masked MSE between G(z_t, t, c) and r − ε, averaged over the pixels in `mask` (bool (B, 20, H, W)).
    Pixels outside the mask contribute nothing, whatever r holds there. Returns float32 (safe under bf16).
    weight (same shape): per-pixel weights, divided by the pixel count as B1's weighted_l1. A weight taken from
    the truth tilts what the head samples toward heavier rain (roughly density ∝ w · p), as B1's weight tilts B's
    median."""
    if mask.dtype != torch.bool:
        raise TypeError(f"mask must be bool, got {mask.dtype}")
    b = r.shape[0]
    t = torch.rand(b, device=r.device)
    eps = torch.randn_like(r, dtype=torch.float32)
    tt = t[:, None, None, None]
    z_t = (1 - tt) * eps + tt * r.float()
    v = head(z_t, t, cond).float()
    m = mask.float()
    w = m if weight is None else m * weight.float()
    return (((v - (r.float() - eps)) ** 2) * w).sum() / m.sum().clamp_min(1)


def member_seed(seed: int, member: int) -> int:
    """Stable across Python processes (no hash randomisation), so ensembles are reproducible."""
    digest = hashlib.sha256(f"{seed}:{member}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & (2**63 - 1)


def member_noise(member: int, seed: int, shape: Sequence[int]) -> torch.Tensor:
    g = torch.Generator().manual_seed(member_seed(seed, member))
    return torch.randn(tuple(shape), generator=g)


@torch.no_grad()
def sample(head: nn.Module, cond: torch.Tensor, *, k: int = 8, members: Sequence[int], seed: int,
           tau: float = 1.0) -> torch.Tensor:
    """K-step Euler from t = 0 to 1 for each member -> residuals (len(members), B, 20, H, W).
    tau: sampling temperature, z = τ·ε at t = 0 (Glow's T); 1 samples the learned flow as trained."""
    if k < 1:
        raise ValueError("k must be >= 1")
    b, _, h, w = cond.shape
    t_out = getattr(head, "t_out", T_OUT)
    out = []
    for m in members:
        z = (tau * member_noise(m, seed, (b, t_out, h, w))).to(cond.device, cond.dtype)
        for i in range(k):
            t = torch.full((b,), i / k, device=cond.device, dtype=cond.dtype)
            z = z + head(z, t, cond).to(z.dtype) / k
        out.append(z)
    return torch.stack(out)

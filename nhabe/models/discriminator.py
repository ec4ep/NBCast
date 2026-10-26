"""Temporal discriminator of NowcastNet (Nature 2023, Extended Data Fig. 1c/e; SPEC §7.2) for fine-tune step 2.

Read from the figure (docs/specs/notes/model-research.md), with T0 = 9 past frames instead of the drawn 4:
- input: the 9 past frames and the 20 real or generated future frames, (B, 29, H, W), as
  log1p(R)/log1p(128) with R in mm/h capped at 128;
- first layer, three parallel branches, all 9×9 spatial with stride 2:
  Conv2D over the 29 frames as channels (64), Conv3D with temporal kernel 4 (4 ch × 26 steps) and Conv3D with
  the full-horizon temporal kernel 20 (8 ch × 10 steps); flattened and concatenated -> 248 channels at H/2;
- four L blocks, (BN → 3×3 conv) + (BN → ReLU → 3×3 conv), the first three downsampling by 2:
  248 → 128 (H/4) → 256 (H/8) → 512 (H/16) → 512 (H/16);
- head: BN → LeakyReLU(0.2) → 3×3 conv → one logit per patch (B, 1, H/16, W/16).
Spectral normalisation on every convolution. The figure labels the third branch (4, 9, 9), but its 5 output
steps from 24 frames imply a temporal kernel of 20, the "full horizon" of the text; we use 20.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm

T_IN, T_OUT = 9, 20
CAP = 128.0


def scale(rain: torch.Tensor) -> torch.Tensor:
    return torch.log1p(rain.clamp(0, CAP)) / math.log1p(CAP)


class LBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, down: bool):
        super().__init__()
        s = 2 if down else 1
        self.a = nn.Sequential(nn.BatchNorm2d(c_in), spectral_norm(nn.Conv2d(c_in, c_out, 3, s, 1)))
        self.b = nn.Sequential(nn.BatchNorm2d(c_in), nn.ReLU(), spectral_norm(nn.Conv2d(c_in, c_out, 3, s, 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.a(x) + self.b(x)


class TemporalDiscriminator(nn.Module):
    def __init__(self, t_in: int = T_IN, t_out: int = T_OUT, short: int = 4):
        super().__init__()
        t = t_in + t_out
        self.c2d = spectral_norm(nn.Conv2d(t, 64, 9, 2, 4))
        self.c3d_short = spectral_norm(nn.Conv3d(1, 4, (short, 9, 9), (1, 2, 2), (0, 4, 4)))
        self.c3d_full = spectral_norm(nn.Conv3d(1, 8, (t_out, 9, 9), (1, 2, 2), (0, 4, 4)))
        c = 64 + 4 * (t - short + 1) + 8 * (t - t_out + 1)
        self.blocks = nn.Sequential(LBlock(c, 128, True), LBlock(128, 256, True), LBlock(256, 512, True),
                                    LBlock(512, 512, False))
        self.head = nn.Sequential(nn.BatchNorm2d(512), nn.LeakyReLU(0.2), spectral_norm(nn.Conv2d(512, 1, 3, 1, 1)))

    def forward(self, past: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
        """past (B, 9, H, W), future (B, 20, H, W), mm/h -> patch logits (B, 1, H/16, W/16)."""
        x = scale(torch.cat((past, future), 1))
        a = self.c2d(x)
        s = self.c3d_short(x[:, None]).flatten(1, 2)  # (B, 4, T', H/2, W/2) -> (B, 4·T', H/2, W/2)
        f = self.c3d_full(x[:, None]).flatten(1, 2)
        return self.head(self.blocks(torch.cat((a, s, f), 1)))

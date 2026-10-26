"""Evolution operator and loss shared by NowcastNet fine-tuning (M1-05) and the prior of B (M2-04) — M1-04.

Follows the Nature paper (Methods, "Evolution network") and the rewrite's EvolutionOperator:
- `warp` is one backward semi-Lagrangian step: out(h, w) = field(h + dy, w + dx), sampled with grid_sample on
  pixel coordinates normalised with align_corners=True, so zero motion is the identity and an integer motion
  is an exact shift (content moves by −motion). motion[:, 0] = dx (columns), motion[:, 1] = dy (rows), in px.
- `evolve` runs the 20 steps from the last observed frame. Each step gives the bilinear advection
  (x'_t)_bili, which carries the motion gradient for the loss, and the nearest advection plus intensity
  x''_t = x'_t + s_t, which is propagated to the next step, detached (the paper detaches between steps).
  With the zero-shot weights, "nearest" equals the evolved fields of nowcastnet.NowcastNet (before /128).
- `evolution_loss` = J_accum + λ J_motion, with w(y) = min(24, 1 + y), Sobel gradients of the motion field.
  Normalisation: each term is a mean over the valid (sample, lead, pixel) cells of the loss mask, so with
  full coverage it is the per-lead mean averaged over the 20 leads. The paper writes sums; means make
  λ = 1e-2 independent of crop size and batch (MindSpore Earth also uses means divided by the number of leads).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812 — the torch convention, as in the nowcastnet library

W_MAX = 24.0
SOBEL_X = ((1.0, 0.0, -1.0), (2.0, 0.0, -2.0), (1.0, 0.0, -1.0))  # ∂1 (columns), paper eq. (7)
SOBEL_Y = ((1.0, 2.0, 1.0), (0.0, 0.0, 0.0), (-1.0, -2.0, -1.0))  # ∂2 (rows)


def _base_grid(h: int, w: int, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    yy, xx = torch.meshgrid(torch.arange(h, dtype=like.dtype, device=like.device),
                            torch.arange(w, dtype=like.dtype, device=like.device), indexing="ij")
    return xx, yy


def warp(field: torch.Tensor, motion: torch.Tensor, mode: str = "bilinear", padding: str = "border") -> torch.Tensor:
    """field (B, C, H, W), motion (B, 2, H, W) px -> (B, C, H, W) sampled at (w + dx, h + dy)."""
    b, _, h, w = field.shape
    xx, yy = _base_grid(h, w, motion)
    gx = 2 * (xx + motion[:, 0]) / max(w - 1, 1) - 1
    gy = 2 * (yy + motion[:, 1]) / max(h - 1, 1) - 1
    grid = torch.stack((gx, gy), dim=-1).to(field.dtype)
    return F.grid_sample(field, grid, mode=mode, padding_mode=padding, align_corners=True)


def evolve(last: torch.Tensor, motion: torch.Tensor, intensity: torch.Tensor,
           detach: bool = True) -> dict[str, torch.Tensor]:
    """last (B, 1, H, W) mm/h, motion (B, T, 2, H, W), intensity (B, T, 1, H, W)
    -> {"bilinear": (B, T, H, W) advected only, "nearest": (B, T, H, W) advected + intensity}."""
    x = last
    bili, near = [], []
    for t in range(motion.shape[1]):
        bili.append(warp(x, motion[:, t], "bilinear", "border"))
        x = warp(x, motion[:, t], "nearest", "border") + intensity[:, t]
        near.append(x)
        if detach:
            x = x.detach()
    return {"bilinear": torch.cat(bili, 1), "nearest": torch.cat(near, 1)}


def rain_weight(y: torch.Tensor) -> torch.Tensor:
    return torch.clamp(1 + y, max=W_MAX)


def sobel(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """v (N, 1, H, W) -> (∂1 v, ∂2 v), replicate padding so the border adds no spurious gradient."""
    k = torch.tensor((SOBEL_X, SOBEL_Y), dtype=v.dtype, device=v.device)[:, None]
    g = F.conv2d(F.pad(v, (1, 1, 1, 1), mode="replicate"), k)
    return g[:, :1], g[:, 1:]


def _masked_mean(a: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(a.dtype)
    return (a * m).sum() / m.sum().clamp_min(1)


def evolution_loss(y: torch.Tensor, evolved: dict[str, torch.Tensor], motion: torch.Tensor, mask: torch.Tensor,
                   lam: float = 1e-2) -> torch.Tensor:
    """y (B, T, H, W) mm/h (NaN already 0), evolved from `evolve`, motion (B, T, 2, H, W), mask (B, T, H, W) bool."""
    if mask.dtype != torch.bool:
        raise TypeError(f"mask must be bool, got {mask.dtype}")
    w = rain_weight(y)
    t = y.shape[1]
    accum = (_masked_mean((y - evolved["bilinear"]).abs() * w, mask)
             + _masked_mean((y - evolved["nearest"]).abs() * w, mask))
    b, _, _, h, wd = motion.shape
    gx, gy = sobel(motion.reshape(b * t * 2, 1, h, wd))
    grad2 = (gx ** 2 + gy ** 2).reshape(b, t, 2, h, wd).sum(2)  # both motion components
    j_motion = _masked_mean(grad2 * w, mask)
    return accum + lam * j_motion

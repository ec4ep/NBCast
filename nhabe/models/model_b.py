"""Model B and its ablation rows (SPEC §7.4, ADR-0004): B0 … B4.

B0: SimVP-v2 on T(R) = log1p(R), MSE in T space (D-22). B1: the same network, L1 in mm/h weighted by
w = min(24, 1 + y) — the weight comes from the truth, never from the forecast. B2: B1 + pcpsd · PCPSD
(nhabe.models.losses). B3 (`prior`): NowcastNet's evolution network gives x_evo; SimVP reads [T(x), T(x_evo)]
(29 frames) and predicts the residual Δ in T space, ŷ = T⁻¹(T(x_evo) + Δ); + λ_evo · J_evo. B4 (`exceedance`):
a 1×1 head on SimVP's last decoder features gives P(y ≥ 5/10/20 mm/h); + λ_cls · (BCE + Dice) (D-34).
Direction C (`velocity`, SPEC §7.6): the 13 CD2 velocity channels join SimVP's input as 13 more one-channel frames,
placed first (the decoder skip is the last input frame's); `load_init` starts C from the trained main model with the
new inputs zero-initialised (nhabe.models.c_init), so C begins exactly where C-base begins.
Building blocks: nhabe.models.b_parts. Losses use the loss mask only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from nhabe.data.codec import T
from nhabe.forecasters.nowcastnet import WEIGHTS
from nhabe.paths import DATA_ROOT, REPO
from nhabe.train.api import TrainConfig

from .b_parts import EvolutionPrior, ExceedanceHead, exceedance_loss, prior_loss, residual_input
from .losses import pcpsd_loss
from .simvp import SimVP

LOSSES = ("mse_T", "wl1")
PRIORS = {"mrms": str(WEIGHTS), "random": None}  # random: the axis-D "from scratch" row
PRIOR_LR_RATIO = 0.1  # the pretrained evolution network learns slower, as in NowcastNet-FT step 2
N_VEL = 13  # nhabe.data.velocity.velocity_channels


def weighted_l1(pred_mm: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    w = torch.clamp(1.0 + y, max=24.0)
    n = mask.sum().clamp(min=1)
    return (w * (pred_mm - y).abs() * mask).sum() / n


class TorchForecaster:
    """Deterministic adapter for a torch model with `predict_mm`: NaN -> 0 in, mm/h >= 0 out, full grid.
    For B4 it also keeps the exceedance probabilities of the last forecast (SPEC §6, `exceedance_probs`); for a
    velocity model it reads the case's velocity channels with `velocity_reader`."""

    n_members = 1

    def __init__(self, model: nn.Module, name: str, velocity_reader=None):
        if getattr(model, "velocity", False) and velocity_reader is None:
            raise ValueError("a velocity model needs a nhabe.data.velocity.VelocityReader")
        self.model, self.name, self.vreader = model, name, velocity_reader
        self.exceedance_thresholds = getattr(model, "exceedance_thresholds", None)
        self.exceedance_probs: np.ndarray | None = None

    def predict(self, x: np.ndarray, *, event_id: str, seed: int) -> np.ndarray:
        device = next(self.model.parameters()).device
        with torch.no_grad():
            xt = torch.from_numpy(np.nan_to_num(x).astype(np.float32))[None].to(device)
            kw = {}
            if self.vreader is not None:
                from nhabe.data.velocity import velocity_input

                kw["vel"] = torch.from_numpy(velocity_input(self.vreader, event_id))[None].to(device)
            if self.exceedance_thresholds:
                y, probs = self.model.predict_mm(xt, with_probs=True, **kw)
                self.exceedance_probs = probs[0].float().cpu().numpy()
            else:
                y = self.model.predict_mm(xt, **kw)
        return y[0].clamp(min=0).float().cpu().numpy()[None]


class ModelB(nn.Module):
    def __init__(self, cfg: TrainConfig, *, loss: str = "mse_T", pcpsd: float = 0.0, prior: str | None = None,
                 lam_evo: float = 0.1, exceedance: bool = False, lam_cls: float = 0.1, velocity: bool = False,
                 **simvp_args):
        super().__init__()
        if loss not in LOSSES:
            raise ValueError(f"loss {loss!r} not in {LOSSES}")
        if pcpsd and loss != "wl1":
            raise ValueError("PCPSD is added to the weighted L1 (B2 = B1 + PCPSD)")
        if prior is not None and prior not in PRIORS:
            raise ValueError(f"prior {prior!r} not in {tuple(PRIORS)}")
        self.name, self.loss_kind, self.pcpsd, self.cfg = cfg.run, loss, pcpsd, cfg
        self.lam_evo, self.lam_cls, self.velocity = lam_evo, lam_cls, velocity
        self.velocity_reader = None  # set by `nhabe train` for validation forecasts of a velocity run
        self.prior = EvolutionPrior(weights=PRIORS[prior]) if prior else None
        self.net = SimVP(t_in=(29 if prior else 9) + (N_VEL if velocity else 0), t_out=20, c_in=1, t_mid=9,
                         **simvp_args)
        self.head = ExceedanceHead(c_feat=self.net.dec.readout.in_channels) if exceedance else None
        self.exceedance_thresholds = self.head.thresholds if exceedance else None
        self.train()  # applies the prior's frozen normalisation now, not only after the loop calls train()

    def forward_parts(self, x_mm: torch.Tensor, vel: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """(B, 9, H, W) mm/h [+ vel (B, 13, H, W)] -> pred_t (B, 20, H, W) in T space, plus the prior's output and
        the head's logits."""
        if self.velocity and vel is None:
            raise ValueError("velocity model needs the 13 velocity channels (batch['vel'], VelocityCrops)")
        parts: dict = {}
        if self.prior is not None:
            parts["prior"] = self.prior(x_mm)
            x_evo = parts["prior"]["x_evo"]
            inp = residual_input(x_mm, x_evo)
        else:
            inp = T(x_mm)[:, :, None]
        if self.velocity:  # first: the decoder skip is the LAST input frame's, which must stay T(x) / T(x_evo)
            inp = torch.cat((vel[:, :, None].to(inp.dtype), inp), 1)
        out, feat = self.net(inp, return_features=True)
        out = out.squeeze(2)
        parts["pred_t"] = (T(x_evo.clamp(min=0)) + out.float()) if self.prior is not None else out
        if self.head is not None:
            parts["logits"] = self.head(feat)
        return parts

    def forward_t(self, x_mm: torch.Tensor, vel: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_parts(x_mm, vel)["pred_t"]

    def predict_mm(self, x_mm: torch.Tensor, with_probs: bool = False, vel: torch.Tensor | None = None):
        parts = self.forward_parts(x_mm, vel)
        y = torch.expm1(parts["pred_t"].float()).clamp(min=0)
        return (y, torch.sigmoid(parts["logits"].float())) if with_probs else y

    def param_groups(self, cfg: TrainConfig) -> dict[str, list[dict]]:
        prior = set(map(id, self.prior.parameters())) if self.prior is not None else set()
        groups = [{"params": [p for p in self.parameters() if id(p) not in prior]}]
        if self.prior is not None:
            groups.append({"params": list(self.prior.parameters()), "lr": cfg.lr * PRIOR_LR_RATIO,
                           "weight_decay": 0.0})
        return {"main": groups}

    def losses(self, batch: dict[str, torch.Tensor], return_parts: bool = False):
        """Loss terms ("loss" = the total); with return_parts also forward_parts' dict of the same forward pass
        (model A's joint stage adds its flow-matching loss on top without a second pass through B)."""
        x, y, mask = batch["x"], batch["y"], batch["mask"]
        parts = self.forward_parts(x, batch.get("vel"))
        pred_t = parts["pred_t"].float()
        if self.loss_kind == "mse_T":
            n = mask.sum().clamp(min=1)
            pixel = (((pred_t - T(y)) ** 2) * mask).sum() / n
        else:
            pred_mm = torch.expm1(pred_t)  # not clamped: negative forecasts still get a gradient
            pixel = weighted_l1(pred_mm, y, mask)
            if self.pcpsd:
                pixel = pixel + self.pcpsd * pcpsd_loss(pred_mm.clamp(min=0), y, mask)
        out = {"loss_pixel": pixel, "loss": pixel}
        if self.prior is not None:
            out["loss_evo"] = prior_loss(y, parts["prior"], mask)
            out["loss"] = out["loss"] + self.lam_evo * out["loss_evo"]
        if self.head is not None:
            out["loss_cls"] = exceedance_loss(parts["logits"], y, mask, self.head.thresholds)
            out["loss"] = out["loss"] + self.lam_cls * out["loss_cls"]
        return (out, parts) if return_parts else out

    def loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.losses(batch)["loss"]

    def training_step(self, batch, opt, step):
        terms = self.losses(batch)
        opt["main"].zero_grad(set_to_none=True)
        terms["loss"].backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), self.cfg.clip_grad)
        opt["main"].step()
        return {k: float(v.detach()) for k, v in terms.items()}

    def load_init(self, state: dict[str, torch.Tensor]) -> None:
        """Start from another run's weights (TrainConfig.init); a velocity model from a model without velocity
        gets its 13 new SimVP inputs zero-initialised, so it starts with the source model's output."""
        if all(state[k].shape == v.shape for k, v in self.state_dict().items() if k in state):
            self.load_state_dict(state)
            return
        from .c_init import load_velocity_init

        load_velocity_init(self, state, simvp_prefixes=("net.",), hid_s=self.net.dec.readout.in_channels)

    def forecaster(self, velocity_reader=None) -> TorchForecaster:
        return TorchForecaster(self, self.name, velocity_reader or self.velocity_reader)


def load_trained(train_config: Path, ckpt: Path | str = "selected", device: str = "cpu") -> ModelB:
    """ModelB of a finished run: built from its train TOML, weights from `ckpt` ("selected" = the checkpoint chosen
    on all val cases, runs/<run>/selected.json). Relative paths are taken from the repo."""
    import dataclasses

    import tomlkit

    raw = tomlkit.parse((REPO / train_config).read_text()).unwrap()
    fields = {f.name for f in dataclasses.fields(TrainConfig)}
    cfg = TrainConfig(**{k: v for k, v in raw.items() if k in fields})
    if ckpt == "selected":
        import json

        run_dir = REPO / "runs" / cfg.run
        ckpt = run_dir / f"ckpt_{json.loads((run_dir / 'selected.json').read_text())['chosen']}.pt"
    model = ModelB(cfg, **cfg.model_args)
    model.load_state_dict(torch.load(REPO / ckpt, map_location="cpu")["model"])
    model.checkpoint = REPO / ckpt  # its sha256 goes into the eval's model_id
    return model.to(device).eval()


def eval_forecaster(cfg: dict) -> TorchForecaster:
    """Forecaster for `nhabe eval` (MODELS["model_b"]). Eval TOML keys: train_config (the run's TOML), ckpt
    ("selected" by default), name (default: the run), device; velocity runs read the CD2 frames under root."""
    from nhabe.data.velocity import VelocityReader

    model = load_trained(Path(cfg["train_config"]), cfg.get("ckpt", "selected"), cfg.get("device", "cuda:0"))
    vreader = None
    if model.velocity:
        vreader = VelocityReader(Path(cfg.get("root", DATA_ROOT)).expanduser())
    f = model.forecaster(velocity_reader=vreader)
    f.name, f.checkpoint = cfg.get("name", model.name), model.checkpoint
    return f

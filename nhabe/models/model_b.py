"""Model B and its ablation rows (SPEC §7.4, ADR-0004): B0 … B4.

B0: SimVP-v2 on T(R) = log1p(R), MSE in T space (D-22). B1: the same network, L1 in mm/h weighted by
w = min(24, 1 + y) — the weight comes from the truth, never from the forecast. B2: B1 + pcpsd · PCPSD
(nhabe.models.losses); B2-FACL: B1 + facl · FACL (D-45).
B3 (`prior`): NowcastNet's evolution network gives x_evo; SimVP reads [T(x), T(x_evo)]
(29 frames) and predicts the residual Δ in T space, ŷ = T⁻¹(T(x_evo) + Δ); + λ_evo · J_evo. B4 (`exceedance`):
a 1×1 head on SimVP's last decoder features gives P(y ≥ 5/10/20 mm/h); + λ_cls · (BCE + Dice) (D-34).
Direction C (`velocity`, SPEC §7.6): the 13 CD2 velocity channels join SimVP's input as 13 more one-channel frames,
placed first (the decoder skip is the last input frame's); `load_init` starts C from the trained main model with the
new inputs zero-initialised (nhabe.models.c_init), so C begins exactly where C-base begins.
Time context (`time_ctx`, D-46): the hour and season of t0 (nhabe.models.context) as 4 constant one-channel frames,
placed first like the velocity frames; batches carry "tctx" (TimeContextCrops), forecasts take it from the case id.
B4-ctx (D-50): `film_ctx` puts the same 4 features through an MLP into a channel-wise FiLM of SimVP's translator
output (last layer zero-initialised: it starts as B4), `clim_ctx` adds the 3 hourly-climatology maps at t0 + 1, 2,
3 h (nhabe.models.context.HourlyClimatology) as 3 more frames; batches carry "clim" (ContextCrops).
C-film (`vel_film`, D-59): the velocity channels skip SimVP's frame encoder (trained on rain) and go through their
own small encoder (AuxFiLM) into a per-pixel FiLM of the translator output, zero-initialised like B4-ctx's.
B4-cmax (`cmax_film`, D-62): the same branch on the column maximum of the last three input frames (nhabe.data.cmax),
the vertical structure the low-level hybrid scan misses; batches carry "cmax" (CmaxCrops).
Satellite row (`sat_film`, D-66): the same branch on Himawari brightness temperature (nhabe.data.himawari, 3 bands at
t0 - 80/50/20 min); batches carry "sat" (SatCrops); `sat_shuffle` = the control reading another day's satellite.
At most one per-pixel branch (velocity, cmax, satellite); it may be combined with B4-ctx's channel-wise time FiLM,
the two (gamma, beta) are added (both start at zero).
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
from .context import CLIM_PATH, N_CLIM, N_TIME, HourlyClimatology, time_features
from .losses import facl_loss, facl_uses_fal, pcpsd_loss
from .simvp import SimVP

LOSSES = ("mse_T", "wl1")
PRIORS = {"mrms": str(WEIGHTS), "random": None}  # random: the axis-D "from scratch" row
PRIOR_LR_RATIO = 0.1  # the pretrained evolution network learns slower, as in NowcastNet-FT step 2
N_VEL = 13  # nhabe.data.velocity.velocity_channels
VEL_FILM_LR_RATIO = 10.0  # C-film's new branch learns faster than the converged B4 it modulates (D-59)
N_CMAX = 4  # nhabe.data.cmax.N_CMAX
N_SAT = 10  # nhabe.data.himawari.N_SAT


def weighted_l1(pred_mm: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    w = torch.clamp(1.0 + y, max=24.0)
    n = mask.sum().clamp(min=1)
    return (w * (pred_mm - y).abs() * mask).sum() / n


class AuxFiLM(nn.Module):
    """C-film (D-59), B4-cmax (D-62): extra input channels (velocity, column maximum) through their own encoder (to
    1/4 resolution) into a per-pixel (gamma, beta) for every lead and channel of SimVP's translator output. The last
    layer is zero-initialised, so the model starts as the B4 it is initialised from."""

    def __init__(self, width: int, n_in: int = N_VEL, hid: int = 64):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(n_in, 32, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(32, hid, 3, stride=2, padding=1), nn.GELU(),
                                  nn.Conv2d(hid, hid, 3, stride=2, padding=1), nn.GELU())
        self.out = nn.Conv2d(hid, 2 * width, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, vel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.out(self.body(vel)).chunk(2, dim=1)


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
            if getattr(self.model, "time_ctx", False) or getattr(self.model, "film_ctx", False):
                kw["tctx"] = torch.from_numpy(time_features(event_id))[None].to(device)
            if getattr(self.model, "clim_ctx", False):
                kw["clim"] = torch.from_numpy(self.model.climatology.at(event_id))[None].to(device)
            if getattr(self.model, "cmax_film", False):
                kw["cmax"] = torch.from_numpy(self.model.cmax_reader.input(event_id))[None].to(device)
            if getattr(self.model, "sat_film", False):
                kw["sat"] = torch.from_numpy(self.model.sat_reader.input(event_id))[None].to(device)
            if self.exceedance_thresholds:
                y, probs = self.model.predict_mm(xt, with_probs=True, **kw)
                self.exceedance_probs = probs[0].float().cpu().numpy()
            else:
                y = self.model.predict_mm(xt, **kw)
        return y[0].clamp(min=0).float().cpu().numpy()[None]


class ModelB(nn.Module):
    def __init__(self, cfg: TrainConfig, *, loss: str = "mse_T", pcpsd: float = 0.0, prior: str | None = None,
                 lam_evo: float = 0.1, exceedance: bool = False, lam_cls: float = 0.1, velocity: bool = False,
                 ckpt_prior: bool = False, facl: float = 0.0, facl_alpha: float = 0.1, time_ctx: bool = False,
                 select_split: str = "val", film_ctx: bool = False, clim_ctx: bool = False,
                 climatology: HourlyClimatology | None = None, vel_film: bool = False, cmax_film: bool = False,
                 film_lr_ratio: float = VEL_FILM_LR_RATIO, sat_film: bool = False, sat_shuffle: int | None = None,
                 sat_root: str = "data/himawari", **simvp_args):
        """ckpt_prior: recompute the evolution prior in the backward pass instead of storing its activations (exact:
        its normalisation is frozen, so the recomputation sees the same weights and statistics; 29/10, for the 6 GB
        GPU of the personal laptop). facl / facl_alpha: weight and α of the FACL term (B2-FACL, D-45); its FAL/FCL
        schedule runs over cfg.max_steps. time_ctx: SimVP also reads the 4 time features of t0 (D-46). select_split:
        where the loop makes its final best-vs-last choice ("val_indep" for the laptop runs without in-loop
        validation, D-49: nothing to choose, the official evals score the checkpoint on val and val_indep).
        film_ctx / clim_ctx: B4-ctx's time FiLM and climatology frames (D-50); `climatology` (tests) replaces the
        repo's meta/context/hourly_climatology.npz. vel_film: C-film (D-59), the velocity (velocity = true) goes
        through AuxFiLM instead of SimVP's input frames. cmax_film: B4-cmax (D-62), the column maximum through an
        AuxFiLM; batches carry "cmax", forecasts read it with `cmax_reader`. film_lr_ratio: the AuxFiLM branch's lr
        over cfg.lr (10 for C-film, which starts from a converged B4; 1 for B4-cmax, trained from scratch).
        sat_film: the satellite row (D-66), Himawari through an AuxFiLM; batches carry "sat", forecasts read it with
        `sat_reader` (files under sat_root, relative to the repo); sat_shuffle: seed of the day permutation of the
        shuffled-satellite control (None = the real satellite)."""
        super().__init__()
        if loss not in LOSSES:
            raise ValueError(f"loss {loss!r} not in {LOSSES}")
        if pcpsd and loss != "wl1":
            raise ValueError("PCPSD is added to the weighted L1 (B2 = B1 + PCPSD)")
        if facl and loss != "wl1":
            raise ValueError("FACL is added to the weighted L1 (B2-FACL = B1 + FACL)")
        if vel_film and not velocity:
            raise ValueError("vel_film reads the velocity channels: set velocity = true too")
        if vel_film + cmax_film + sat_film > 1:
            raise ValueError("one per-pixel FiLM branch at a time: vel_film, cmax_film and sat_film each modulate the "
                             "translator (film_ctx may be added to one of them)")
        if sat_shuffle is not None and not sat_film:
            raise ValueError("sat_shuffle is the control of the satellite row: set sat_film = true too")
        if select_split not in ("val", "val_indep"):
            raise ValueError(f"select_split must be 'val' or 'val_indep', got {select_split!r}")
        self.select_split = select_split
        if prior is not None and prior not in PRIORS:
            raise ValueError(f"prior {prior!r} not in {tuple(PRIORS)}")
        self.name, self.loss_kind, self.pcpsd, self.cfg = cfg.run, loss, pcpsd, cfg
        self.lam_evo, self.lam_cls, self.velocity, self.ckpt_prior = lam_evo, lam_cls, velocity, ckpt_prior
        self.facl, self.facl_alpha, self.step = facl, facl_alpha, 0  # step: set by training_step (FACL schedule)
        self.time_ctx = time_ctx  # the training loop wraps its crops in TimeContextCrops when this is set
        self.film_ctx, self.clim_ctx = film_ctx, clim_ctx
        self.climatology = None
        if clim_ctx:
            self.climatology = climatology if climatology is not None else HourlyClimatology.load(REPO / CLIM_PATH)
        self.velocity_reader = None  # set by `nhabe train` for validation forecasts of a velocity run
        self.prior = EvolutionPrior(weights=PRIORS[prior]) if prior else None
        self.vel_film, self.cmax_film, self.film_lr_ratio = vel_film, cmax_film, film_lr_ratio
        self.cmax_reader = None  # nhabe.data.cmax.CmaxReader, set by `nhabe train` / eval_forecaster for B4-cmax
        self.sat_film, self.sat_shuffle, self.sat_root = sat_film, sat_shuffle, sat_root
        self.sat_reader = None  # nhabe.data.himawari.SatReader, set by `nhabe train` / eval_forecaster (D-66)
        self.net = SimVP(t_in=(29 if prior else 9) + (N_VEL if velocity and not vel_film else 0)
                         + (N_TIME if time_ctx else 0)
                         + (N_CLIM if clim_ctx else 0), t_out=20, c_in=1, t_mid=9, **simvp_args)
        self.film = None
        if film_ctx:
            width = 2 * self.net.t_out * self.net.dec.readout.in_channels  # (gamma, beta) per lead and channel
            self.film = nn.Sequential(nn.Linear(N_TIME, 64), nn.SiLU(), nn.Linear(64, width))
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)
        width = self.net.t_out * self.net.dec.readout.in_channels
        self.vfilm = AuxFiLM(width) if vel_film else None
        self.cfilm = AuxFiLM(width, n_in=N_CMAX) if cmax_film else None
        self.sfilm = AuxFiLM(width, n_in=N_SAT) if sat_film else None
        self.head = ExceedanceHead(c_feat=self.net.dec.readout.in_channels) if exceedance else None
        self.exceedance_thresholds = self.head.thresholds if exceedance else None
        self.train()  # applies the prior's frozen normalisation now, not only after the loop calls train()

    def forward_parts(self, x_mm: torch.Tensor, vel: torch.Tensor | None = None, tctx: torch.Tensor | None = None,
                      clim: torch.Tensor | None = None, cmax: torch.Tensor | None = None,
                      sat: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """(B, 9, H, W) mm/h [+ vel (B, 13, H, W)] [+ tctx (B, 4)] [+ clim (B, 3, H, W)] [+ cmax (B, 4, H, W)]
        [+ sat (B, 10, H, W)] -> pred_t (B, 20, H, W) in T space, plus the prior's output and the head's logits."""
        if self.sat_film and sat is None:
            raise ValueError("satellite model needs batch['sat'] (nhabe.data.himawari.SatCrops)")
        if self.velocity and vel is None:
            raise ValueError("velocity model needs the 13 velocity channels (batch['vel'], VelocityCrops)")
        if (self.time_ctx or self.film_ctx) and tctx is None:
            raise ValueError("time-context model needs batch['tctx'] (nhabe.models.context.ContextCrops)")
        if self.clim_ctx and clim is None:
            raise ValueError("climatology model needs batch['clim'] (nhabe.models.context.ContextCrops)")
        if self.cmax_film and cmax is None:
            raise ValueError("B4-cmax needs batch['cmax'] (nhabe.data.cmax.CmaxCrops)")
        parts: dict = {}
        if self.prior is not None:
            if self.ckpt_prior and self.training and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint

                parts["prior"] = checkpoint(self.prior, x_mm, use_reentrant=False)
            else:
                parts["prior"] = self.prior(x_mm)
            x_evo = parts["prior"]["x_evo"]
            inp = residual_input(x_mm, x_evo)
        else:
            inp = T(x_mm)[:, :, None]
        # extra frames go first: the decoder skip is the LAST input frame's, which must stay T(x) / T(x_evo)
        if self.clim_ctx:  # spatial frames
            inp = torch.cat((clim[:, :, None].to(inp.dtype), inp), 1)
        if self.time_ctx:  # constant frames
            frames = tctx[:, :, None, None, None].expand(-1, -1, 1, *x_mm.shape[-2:])
            inp = torch.cat((frames.to(inp.dtype), inp), 1)
        if self.velocity and not self.vel_film:  # outermost: C's init (c_init) puts the base model's frames,
            inp = torch.cat((vel[:, :, None].to(inp.dtype), inp), 1)  # context frames included, right after (D-57)
        film = self.film(tctx.float()).chunk(2, dim=1) if self.film is not None else None
        aux = None
        if self.vfilm is not None:
            aux = self.vfilm(vel.to(inp.dtype))
        if self.cfilm is not None:
            aux = self.cfilm(cmax.to(inp.dtype))
        if self.sfilm is not None:
            aux = self.sfilm(sat.to(inp.dtype))
        if aux is not None:  # per-pixel branch, plus the channel-wise time FiLM when both exist (sum of the terms)
            film = aux if film is None else tuple(a + c[:, :, None, None].to(a.dtype) for a, c in zip(aux, film,
                                                                                                      strict=True))
        out, feat = self.net(inp, return_features=True, film=film)
        out = out.squeeze(2)
        parts["pred_t"] = (T(x_evo.clamp(min=0)) + out.float()) if self.prior is not None else out
        if self.head is not None:
            parts["logits"] = self.head(feat)
        return parts

    def forward_t(self, x_mm: torch.Tensor, vel: torch.Tensor | None = None, tctx: torch.Tensor | None = None,
                  clim: torch.Tensor | None = None, cmax: torch.Tensor | None = None,
                  sat: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_parts(x_mm, vel, tctx, clim, cmax, sat)["pred_t"]

    def predict_mm(self, x_mm: torch.Tensor, with_probs: bool = False, vel: torch.Tensor | None = None,
                   tctx: torch.Tensor | None = None, clim: torch.Tensor | None = None,
                   cmax: torch.Tensor | None = None, sat: torch.Tensor | None = None):
        parts = self.forward_parts(x_mm, vel, tctx, clim, cmax, sat)
        y = torch.expm1(parts["pred_t"].float()).clamp(min=0)
        return (y, torch.sigmoid(parts["logits"].float())) if with_probs else y

    def param_groups(self, cfg: TrainConfig) -> dict[str, list[dict]]:
        prior = set(map(id, self.prior.parameters())) if self.prior is not None else set()
        branch = self.vfilm or self.cfilm or self.sfilm
        aux = set(map(id, branch.parameters())) if branch is not None else set()
        groups = [{"params": [p for p in self.parameters() if id(p) not in prior | aux]}]
        if self.prior is not None:
            groups.append({"params": list(self.prior.parameters()), "lr": cfg.lr * PRIOR_LR_RATIO,
                           "weight_decay": 0.0})
        if branch is not None:
            groups.append({"params": list(branch.parameters()), "lr": cfg.lr * self.film_lr_ratio,
                           "weight_decay": 0.0})
        return {"main": groups}

    def losses(self, batch: dict[str, torch.Tensor], return_parts: bool = False):
        """Loss terms ("loss" = the total); with return_parts also forward_parts' dict of the same forward pass
        (model A's joint stage adds its flow-matching loss on top without a second pass through B)."""
        x, y, mask = batch["x"], batch["y"], batch["mask"]
        parts = self.forward_parts(x, batch.get("vel"), batch.get("tctx"), batch.get("clim"), batch.get("cmax"),
                                   batch.get("sat"))
        pred_t = parts["pred_t"].float()
        if self.loss_kind == "mse_T":
            n = mask.sum().clamp(min=1)
            pixel = (((pred_t - T(y)) ** 2) * mask).sum() / n
        else:
            pred_mm = torch.expm1(pred_t)  # not clamped: negative forecasts still get a gradient
            pixel = weighted_l1(pred_mm, y, mask)
            if self.pcpsd:
                pixel = pixel + self.pcpsd * pcpsd_loss(pred_mm.clamp(min=0), y, mask)
            if self.facl:
                use_fal = facl_uses_fal(self.step, self.cfg.max_steps, self.facl_alpha, self.cfg.seed)
                pixel = pixel + self.facl * facl_loss(pred_t, T(y), mask, use_fal)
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
        self.step = step
        terms = self.losses(batch)
        opt["main"].zero_grad(set_to_none=True)
        terms["loss"].backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), self.cfg.clip_grad)
        opt["main"].step()
        return {k: float(v.detach()) for k, v in terms.items()}

    def load_init(self, state: dict[str, torch.Tensor]) -> None:
        """Start from another run's weights (TrainConfig.init); a velocity model from a model without velocity
        gets its 13 new SimVP inputs zero-initialised, so it starts with the source model's output."""
        own = self.state_dict()
        if all(state[k].shape == v.shape for k, v in own.items() if k in state):
            new = [k for k in own if k not in state]
            if new and all(k.startswith(("vfilm.", "cfilm.", "sfilm.")) for k in new) and set(state) <= set(own):
                self.load_state_dict(state, strict=False)  # C-film, B4-cmax, satellite: only the zero-init branch
            else:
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
    if model.cmax_film:
        from nhabe.data.cmax import CmaxReader

        model.cmax_reader = CmaxReader(Path(cfg.get("root", DATA_ROOT)).expanduser())
    if model.sat_film:
        from nhabe.data.himawari import SatReader

        # eval key `sat_shuffle`: score a satellite model with another day's satellite (D-69 inference ablation)
        model.sat_reader = SatReader(REPO / model.sat_root, shuffle=cfg.get("sat_shuffle", model.sat_shuffle))
    f = model.forecaster(velocity_reader=vreader)
    f.name, f.checkpoint = cfg.get("name", model.name), model.checkpoint
    return f


class SeedEnsemble:
    """B4-ens (D-58): the same row trained with different seeds, one member each; the harness scores it as an
    ensemble (PMM, CRPS, rank histogram; D-32). Its exceedance probability is the mean of the members' heads."""

    def __init__(self, members: list[TorchForecaster], name: str):
        if len(members) < 2:
            raise ValueError(f"a seed ensemble needs at least 2 members, got {len(members)}")
        thresholds = {tuple(m.exceedance_thresholds or ()) for m in members}
        if len(thresholds) != 1:
            raise ValueError(f"members disagree on the exceedance thresholds: {thresholds}")
        self.members, self.name, self.n_members = members, name, len(members)
        self.exceedance_thresholds = members[0].exceedance_thresholds
        self.exceedance_probs: np.ndarray | None = None
        self.checkpoint = None  # one per member: `checkpoints`, all hashed into the eval's model_id
        self.checkpoints = [m.checkpoint for m in members]

    def predict(self, x: np.ndarray, *, event_id: str, seed: int) -> np.ndarray:
        y = np.concatenate([m.predict(x, event_id=event_id, seed=seed) for m in self.members])
        if self.exceedance_thresholds:
            self.exceedance_probs = np.mean([m.exceedance_probs for m in self.members], axis=0)
        return y


def ensemble_forecaster(cfg: dict) -> SeedEnsemble:
    """Forecaster for `nhabe eval` (MODELS["model_b_ens"]). Eval TOML keys: train_configs (one run TOML per member),
    ckpts (same length; default "selected" for each), name (default "<first run>_ens"), device."""
    tomls = cfg["train_configs"]
    ckpts = cfg.get("ckpts", ["selected"] * len(tomls))
    members = [eval_forecaster({k: v for k, v in cfg.items() if k not in ("train_configs", "ckpts", "name")}
                               | {"train_config": t, "ckpt": c}) for t, c in zip(tomls, ckpts, strict=True)]
    return SeedEnsemble(members, cfg.get("name", f"{members[0].name}_ens") if members else "ens")

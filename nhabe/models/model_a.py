"""Model A = B + residual flow-matching head (D-05, SPEC §7.5, ADR-0005, TASKS M3-01..M3-05); also direction C.

    cond = [T(x) 9, T(ŷ_B) 20, T(x_evo) 20]   (A-noprior: without T(x_evo); C: + 13 CD2 velocity channels)
    r    = T(y) − T(ŷ_B)                        learned by FlowHead with conditional flow matching
    ŷ_m  = max(T⁻¹(T(ŷ_B) + r_m), 0)            member m, r_m from K Euler steps (nhabe.models.flow_head.sample)

T(ŷ_B) is B's prediction in T space clipped at 0 (= log1p of the non-negative rain B outputs).
Stages (D-05, DiffCast ablation):
- "head":  B frozen (eval mode, no gradient), only the head learns L_FM;
- "joint": L_B + λ_fm·L_FM from one forward of B, gradients reach B through cond and r.
The forecaster returns the M members; the harness forms their probability-matched mean for CSI and the ensemble
scores (D-32). Members share noise across K and M (flow_head.sample), so the M3-05 grid compares like with like.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn

from nhabe.data.codec import T, T_inv
from nhabe.train.api import TrainConfig

from .flow_head import FlowHead, cfm_loss, sample
from .model_b import ModelB

STAGES = ("head", "joint")
DEFAULT_ROOT = Path.home() / "nowcastnet-rewritten" / "data" / "nhabe"
N_VEL = 13  # nhabe.data.velocity.velocity_channels


def load_b(cfg: TrainConfig, b_args: dict, ckpt: str | None) -> ModelB:
    b = ModelB(cfg, **b_args)
    if ckpt:
        b.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
    return b


def b_run_args(run_dir: Path) -> tuple[dict, str]:
    """model_args and the selected checkpoint of a finished B run (runs/<run>/meta.json, selected.json), so A always
    rebuilds exactly the B that was trained and chosen on val (D-31)."""
    meta = json.loads((run_dir / "meta.json").read_text())
    chosen = json.loads((run_dir / "selected.json").read_text())["chosen"]
    return dict(meta["config"]["model_args"]), str(run_dir / f"ckpt_{chosen}.pt")


class ModelA(nn.Module):
    def __init__(self, cfg: TrainConfig, *, b_run: str | None = None, b_args: dict | None = None,
                 b_ckpt: str | None = None, init: str | None = None, stage: str = "head", lam_fm: float = 1.0,
                 k: int = 8, n_members: int = 8, prior_cond: bool = True, velocity: bool = False,
                 head_args: dict | None = None, b_overrides: dict | None = None):
        """b_run: a finished B run under runs/ (its model_args and chosen checkpoint); b_args / b_ckpt: explicit
        (tests). init: a ModelA checkpoint to continue from (the "joint" stage starts from the "head" run).
        b_overrides: B arguments changed from the B run, e.g. {"velocity": True} for C; B's weights then come from
        the training loop's `init` (load_init), not from the B run's checkpoint."""
        super().__init__()
        if stage not in STAGES:
            raise ValueError(f"stage {stage!r} not in {STAGES}")
        if b_run:
            from nhabe.paths import REPO

            b_args, b_ckpt = b_run_args(REPO / "runs" / b_run)
        if b_overrides:
            b_args, b_ckpt = dict(b_args or {}) | b_overrides, None
        self.name, self.cfg, self.stage, self.lam_fm = cfg.run, cfg, stage, lam_fm
        self.k, self.n_members, self.velocity = k, n_members, velocity
        self.b = load_b(cfg, b_args or {}, b_ckpt)
        self.prior_cond = prior_cond and self.b.prior is not None
        c_cond = 9 + 20 + (20 if self.prior_cond else 0) + (N_VEL if velocity else 0)
        self.head = FlowHead(c_cond=c_cond, **(head_args or {}))
        if init:
            self.load_state_dict(torch.load(init, map_location="cpu")["model"])
        self.train()  # B frozen in eval mode from construction on (stage "head")

    def load_init(self, state: dict) -> None:
        """Hook of the training loop's `init`: same architecture -> plain load; a velocity model (direction C) from
        a model without velocity -> zero-initialised expansion (nhabe.models.c_init), so C starts as that model."""
        own = self.state_dict()
        if own.keys() == state.keys() and all(own[k].shape == v.shape for k, v in state.items()):
            self.load_state_dict(state)
            return
        from .c_init import load_velocity_init

        prefixes = ("b.net.",) if getattr(self.b, "velocity", False) else ()
        load_velocity_init(self, state, simvp_prefixes=prefixes, hid_s=self.b.net.dec.readout.in_channels,
                           head_in="head.inp.weight" if self.velocity else None)

    def train(self, mode: bool = True) -> ModelA:
        super().train(mode)
        if self.stage == "head":
            self.b.eval()  # frozen: no dropout / drop-path, no normalisation updates
        return self

    def param_groups(self, cfg: TrainConfig) -> dict[str, list[dict]]:
        groups = [{"params": list(self.head.parameters())}]
        if self.stage == "joint":
            groups += self.b.param_groups(cfg)["main"]
        return {"main": groups}

    def b_parts(self, x: torch.Tensor, vel: torch.Tensor | None = None) -> dict:
        """B's forward; a velocity B (direction C, SPEC §7.6 option iii) also reads the 13 velocity channels."""
        if getattr(self.b, "velocity", False):
            return self.b.forward_parts(x, vel=vel)
        return self.b.forward_parts(x)

    def cond(self, x: torch.Tensor, parts: dict, vel: torch.Tensor | None = None) -> torch.Tensor:
        c = [T(x.clamp(min=0)), parts["pred_t"].float().clamp(min=0)]
        if self.prior_cond:
            c.append(T(parts["prior"]["x_evo"].float().clamp(min=0)))
        if self.velocity:
            if vel is None:
                raise ValueError("velocity model needs batch['vel'] (nhabe.data.velocity.VelocityCrops)")
            c.append(vel.float())
        return torch.cat(c, 1)

    def losses(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        x, y, mask = batch["x"], batch["y"], batch["mask"]
        if self.stage == "head":
            with torch.no_grad():
                parts = self.b_parts(x, batch.get("vel"))
            out: dict[str, torch.Tensor] = {}
        else:
            out, parts = self.b.losses(batch, return_parts=True)
        r = T(y.clamp(min=0)) - parts["pred_t"].float().clamp(min=0)
        out["loss_fm"] = cfm_loss(self.head, r, self.cond(x, parts, batch.get("vel")), mask)
        out["loss"] = out["loss_fm"] if self.stage == "head" else out["loss"] + self.lam_fm * out["loss_fm"]
        return out

    def training_step(self, batch, opt, step):
        terms = self.losses(batch)
        opt["main"].zero_grad(set_to_none=True)
        terms["loss"].backward()
        params = [p for g in opt["main"].param_groups for p in g["params"]]
        torch.nn.utils.clip_grad_norm_(params, self.cfg.clip_grad)
        opt["main"].step()
        return {k_: float(v.detach()) for k_, v in terms.items()}

    @torch.no_grad()
    def predict_members(self, x: torch.Tensor, *, members: Sequence[int], seed: int, k: int | None = None,
                        vel: torch.Tensor | None = None) -> torch.Tensor:
        """x (B, 9, H, W) mm/h -> (len(members), B, 20, H, W) mm/h, >= 0."""
        parts = self.b_parts(x, vel)
        base = parts["pred_t"].float().clamp(min=0)
        r = sample(self.head, self.cond(x, parts, vel), k=k or self.k, members=members, seed=seed)
        return T_inv(base[None] + r.float())

    def forecaster(self, *, k: int | None = None, n_members: int | None = None, velocity_reader=None) -> AForecaster:
        return AForecaster(self, self.name, k or self.k, n_members or self.n_members, velocity_reader)


class AForecaster:
    """Batch-1 adapter on the full grid: (M, 20, H, W) members; the harness takes their PMM (D-32)."""

    def __init__(self, model: ModelA, name: str, k: int, n_members: int, velocity_reader=None):
        if model.velocity and velocity_reader is None:
            raise ValueError("a velocity model needs a nhabe.data.velocity.VelocityReader")
        self.model, self.k, self.n_members, self.vreader = model, k, n_members, velocity_reader
        self.name = name

    def predict(self, x: np.ndarray, *, event_id: str, seed: int) -> np.ndarray:
        from nhabe.data.velocity import velocity_input

        dev = next(self.model.parameters()).device
        xt = torch.from_numpy(np.nan_to_num(x).astype(np.float32))[None].to(dev)
        vel = None
        if self.vreader is not None:
            vel = torch.from_numpy(velocity_input(self.vreader, event_id))[None].to(dev)
        y = self.model.predict_members(xt, members=range(self.n_members), seed=seed, k=self.k, vel=vel)
        return y[:, 0].float().cpu().numpy().astype(np.float32)


def eval_forecaster(cfg: dict) -> AForecaster:
    """Forecaster for `nhabe eval` (MODELS["model_a"]). Eval TOML keys: train_config (the TOML of the A or C run),
    ckpt ("selected" by default: the checkpoint chosen on all val cases, runs/<run>/selected.json), k, n_members,
    name, device; velocity runs also read the CD2 frames under root. Relative paths are taken from the repo. The
    forecaster carries `checkpoint`, whose sha256 goes into the eval's model_id (provenance, C13)."""
    import dataclasses

    import tomlkit

    from nhabe.data.velocity import VelocityReader
    from nhabe.paths import REPO

    raw = tomlkit.parse((REPO / cfg["train_config"]).read_text()).unwrap()
    fields = {f.name for f in dataclasses.fields(TrainConfig)}
    tcfg = TrainConfig(**{k_: v for k_, v in raw.items() if k_ in fields})
    ckpt = cfg.get("ckpt", "selected")
    if ckpt == "selected":
        run_dir = REPO / "runs" / tcfg.run
        ckpt = run_dir / f"ckpt_{json.loads((run_dir / 'selected.json').read_text())['chosen']}.pt"
    ckpt = REPO / ckpt
    model = ModelA(tcfg, **(dict(tcfg.model_args) | {"init": None}))
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
    model.to(cfg.get("device", "cuda:0")).eval()
    vreader = None
    if model.velocity:
        vreader = VelocityReader(Path(cfg.get("root", DEFAULT_ROOT)).expanduser())
    f = model.forecaster(k=int(cfg.get("k", model.k)), n_members=int(cfg.get("n_members", model.n_members)),
                         velocity_reader=vreader)
    f.name, f.checkpoint = cfg.get("name", f.name), ckpt
    return f

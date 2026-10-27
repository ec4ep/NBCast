"""STLDM (Foo et al., TMLR 2025; vendored at third_party/stldm, commit 49b2348) as a trainable model and a
Forecaster (D-35, SPEC §7.7, TASKS M1-07).

The upstream model is used unchanged: VAE + SimVP-v2 translator + latent denoiser trained end to end with the
upstream losses (VAE reconstruction + KL, translator MSE, v-prediction diffusion loss, prior KL), 50 diffusion
steps, DDIM sampling (20 steps by default), no classifier-free guidance (CFG 1.0). Hyperparameters follow the
upstream HKO-7 configuration with 9 input and 20 output frames.

Differences from the upstream trainer, all on the data side or the shared loop (D-20):
- data: Nha Be crops from the shared importance-sampled loader (no data -> 0), scaled to [0, 1] as
  log1p(R)/log1p(128) with R in mm/h capped at 128 (HKO-7 uses pixel values; our unit is mm/h, D-10);
- the upstream losses cover every pixel; our loss mask is not applied (no-data pixels hold 0 in both input and
  target, as in the upstream setting);
- schedule: the shared loop's 500-step warmup + cosine instead of 2,000-step warmup + cosine to 1e-6;
- training crop chosen by measured VRAM (128²: a 256² step does not fit, probe 27/10), cut at random from the
  loader's 256² crop inside `training_step`; scoring on the full 512² grid.

Ensembles: member m samples with torch seeded by `member_seed(seed, m)` inside a forked RNG, so members are
reproducible and independent of the ensemble size, and the global RNG is left untouched.
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from nhabe.train.api import TrainConfig

from .flow_head import member_seed

THIRD_PARTY = Path(__file__).resolve().parents[2] / "third_party" / "stldm"
CAP = 128.0
T_IN, T_OUT = 9, 20

# upstream STLDM_HKO with 9 -> 20 frames; shape_in / shape_out are filled with the crop size
UPSTREAM = {
    "model": "stldm", "pre": None, "post": None,
    "vp_param": {"hid_S": 32, "hid_T": 512, "N_S": 4, "N_T": 8, "groups": 8, "last_activation": "sigmoid"},
    "stldm_param": {"in_ch": 32, "chs_mult": [1, 2, 4, 8], "num_groups": 8, "heads": 4, "dim_head": 32,
                    "base_ch": 64, "patch_size": 16},
    "param": {"timesteps": 50, "sampling_timesteps": 20, "objective": "pred_v"},
}


def to_unit(rain: torch.Tensor) -> torch.Tensor:
    return torch.log1p(rain.clamp(0, CAP)) / math.log1p(CAP)


def from_unit(u: torch.Tensor) -> torch.Tensor:
    return torch.expm1(u.clamp(0, 1) * math.log1p(CAP))


def model_config(size: int, overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(UPSTREAM)
    cfg["vp_param"] |= {"shape_in": (T_IN, 1, size, size), "shape_out": (T_OUT, 1, size, size)}
    for part, values in (overrides or {}).items():
        cfg[part] |= values
    return cfg


def build(size: int, overrides: dict | None = None) -> nn.Module:
    if str(THIRD_PARTY) not in sys.path:
        sys.path.insert(0, str(THIRD_PARTY))
    from stldm.stldm import model_setup

    net = model_setup(model_config(size, overrides))
    net.setup_guidance(None)
    return net


class STLDMForecaster:
    def __init__(self, net: nn.Module, name: str, n_members: int = 8, sampling_steps: int = 20):
        self.net, self.name, self.n_members, self.sampling_steps = net, name, n_members, sampling_steps

    def predict(self, x: np.ndarray, *, event_id: str, seed: int) -> np.ndarray:
        dev = self.net.device
        net = self.net
        net.sampling_timesteps = self.sampling_steps
        net.is_ddim_sampling = self.sampling_steps < net.num_timesteps
        xu = to_unit(torch.from_numpy(np.nan_to_num(x).astype(np.float32)))[None, :, None].to(dev)
        out = []
        for m in range(self.n_members):
            with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []), torch.no_grad():
                torch.manual_seed(member_seed(seed, m))
                pred, _ = net.sample(xu)
            out.append(from_unit(pred[0, :, 0].float()))
        return torch.stack(out).cpu().numpy().astype(np.float32)


class STLDM(nn.Module):
    # the loop's final best-vs-last choice runs on val_indep, not all val (D-41): ~6 s per member and case
    select_split = "val_indep"

    def __init__(self, cfg: TrainConfig, *, accum: int = 1, n_members: int = 8, sampling_steps: int = 20,
                 overrides: dict | None = None):
        super().__init__()
        self.name, self.cfg, self.accum = cfg.run, cfg, accum
        self.n_members, self.sampling_steps = n_members, sampling_steps
        self.net = build(cfg.crop, overrides)

    def param_groups(self, cfg: TrainConfig) -> dict[str, list[dict]]:
        return {"main": [{"params": list(self.net.parameters())}]}

    def sub_crop(self, t: torch.Tensor, step: int) -> torch.Tensor:
        """A `cfg.crop`² window of each sample, same place for every frame, drawn by a generator seeded with
        (seed, step) so a rerun sees the same windows. The shared loader always gives the sampler's 256² crops
        (TrainConfig.crop is informational for the other models); a 256² step does not fit 12 GB (probe 27/10)."""
        size, full = self.cfg.crop, t.shape[-1]
        if size >= full:
            return t
        g = torch.Generator().manual_seed(self.cfg.seed * 1_000_003 + step)
        corners = torch.randint(0, full - size + 1, (t.shape[0], 2), generator=g).tolist()
        return torch.stack([s[..., i:i + size, j:j + size] for s, (i, j) in zip(t, corners, strict=True)])

    def training_step(self, batch: dict[str, torch.Tensor], opt: dict[str, torch.optim.Optimizer],
                      step: int) -> dict[str, float]:
        x = to_unit(self.sub_crop(batch["x"], step))[:, :, None]
        y = to_unit(self.sub_crop(batch["y"], step))[:, :, None]
        recon, mu, diff, prior = self.net.compute_loss(x, y)
        loss = (recon + mu + diff + prior).float()
        (loss / self.accum).backward()
        if (step + 1) % self.accum == 0:
            if self.cfg.clip_grad:
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.clip_grad)
            opt["main"].step()
            opt["main"].zero_grad(set_to_none=True)
        return {"loss": float(loss.detach()), "recon": float(recon.detach()), "mu": float(mu.detach()),
                "diff": float(diff.detach()), "prior": float(prior.detach())}

    def forecaster(self) -> STLDMForecaster:
        return STLDMForecaster(self.net, self.name, self.n_members, self.sampling_steps)


def eval_forecaster(cfg: dict) -> STLDMForecaster:
    """Forecaster for `nhabe eval` (MODELS["stldm"]). Eval TOML keys: train_config (the run's TOML), ckpt
    ("selected" by default: runs/<run>/selected.json), n_members (default 8, D-41), sampling_steps (DDIM steps,
    default the run's), name (default: the run), device. The run's model_args.n_members is the validation
    ensemble of the training loop only. Relative paths are taken from the repo; the forecaster carries
    `checkpoint`, whose sha256 goes into the eval's model_id (C13)."""
    import dataclasses
    import json

    import tomlkit

    from nhabe.paths import REPO

    raw = tomlkit.parse((REPO / cfg["train_config"]).read_text()).unwrap()
    fields = {f.name for f in dataclasses.fields(TrainConfig)}
    tcfg = TrainConfig(**{k: v for k, v in raw.items() if k in fields})
    ckpt = cfg.get("ckpt", "selected")
    if ckpt == "selected":
        run_dir = REPO / "runs" / tcfg.run
        ckpt = run_dir / f"ckpt_{json.loads((run_dir / 'selected.json').read_text())['chosen']}.pt"
    ckpt = REPO / ckpt
    model = STLDM(tcfg, **tcfg.model_args)
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
    model.to(cfg.get("device", "cuda:0")).eval()
    f = STLDMForecaster(model.net, cfg.get("name", model.name), int(cfg.get("n_members", 8)),
                        int(cfg.get("sampling_steps", model.sampling_steps)))
    f.checkpoint = ckpt
    return f

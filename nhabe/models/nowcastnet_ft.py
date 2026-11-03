"""NowcastNet fine-tuned on Nha Be (D-21, SPEC §7.2, TASKS M1-05 / M1-06), trained by the shared loop.

stage = "evolution" (step 1): only the evolution network learns, with J_evo (nhabe.models.evolution):
bilinear advection for the loss, nearest advection + intensity propagated and detached between steps.
Gradient accumulation (`accum`) gives the paper's batch of 16 on a 12 GB GPU.

stage = "gan" (step 2): the generative network (encoder, decoder, noise projector) and a temporal discriminator
trained from scratch, J_gen = β·J_adv + γ·J_pool with k noise samples per input (β = 6, γ = 20, k = 4,
Q = max-pool 5 / stride 2), J_disc = BCE(D(x), 1) + BCE(D(x̂), 0) (logits, safe under bf16 autocast). The
evolution network keeps learning from J_evo at lr × `evo_lr_ratio` (1/10); decoupled backpropagation: the
evolved fields enter the generator detached, as in Extended Data Fig. 1 ("no gradient").
The discriminator steps first, then the generator and the evolution network.

Normalisation layers. The pretrained network has BatchNorm and spectral-norm convolutions; in train() mode
both update buffers (running statistics, power-iteration vectors) even at lr = 0, and the nearest-neighbour
warp turns tiny changes into large ones (~38 mm/h on 2 % of pixels was seen for a batch-size change). The
pretrained NowcastNet therefore always runs in eval() mode: frozen statistics, gradients still flow. Only the
new discriminator trains its normalisation. With lr = 0 the fine-tuned model reproduces zero-shot exactly (C12).

Inputs follow the zero-shot adapter: mm/h with no data as 0, capped at 128 (truth capped too).
Evaluation: `forecaster()` builds the 512² batch-1 model of nhabe.forecasters.nowcastnet with the current
weights, 8 noise members scored by their PMM (D-32), so it is the zero-shot adapter with new weights.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812 — the torch convention, as in the nowcastnet library
from torch import nn

from nhabe.forecasters.nowcastnet import WEIGHTS, NowcastNetZS
from nhabe.train.api import TrainConfig

from .discriminator import TemporalDiscriminator
from .evolution import evolution_loss, evolve, rain_weight

CAP = 128.0
STAGES = ("evolution", "gan")
NOISE_CHANNELS = 32


def build_nowcastnet(size: int, batch: int, device: str | torch.device = "cpu",
                     weights: Path | None = WEIGHTS) -> nn.Module:
    from nowcastnet.model.nowcastnet import NowcastNet
    from nowcastnet.utils.parsing import InferenceConfig

    cfg = InferenceConfig(dataset_path="", weights_path=str(weights), device=str(device), image_height=size,
                          image_width=size, batch_size=batch)
    cfg.total_length = cfg.input_length + cfg.pred_length
    cfg.generator_decoder_input_channels = cfg.generator_base_channels * 10
    net = NowcastNet(cfg)
    if weights is not None:
        net.load_state_dict(torch.load(weights, map_location="cpu"))
    return net


def generate(net: nn.Module, x: torch.Tensor, evolved: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    """The generative half of nowcastnet.NowcastNet.forward, line for line: x (B, 9, h, w) mm/h,
    evolved (B, 20, h, w) mm/h (the evolution operator output), noise (B, 32, h/32, w/32) -> (B, 20, h, w)."""
    b, _, h, w = x.shape
    evolved = evolved / 128
    feat = net.gen_enc(torch.cat((x, evolved), 1))
    nf = net.proj(noise).reshape(b, -1, 4, 4, 8, 8).permute(0, 1, 4, 5, 2, 3).reshape(b, -1, h // 8, w // 8)
    return net.gen_dec(torch.cat((feat, nf), 1), evolved)


def evolution_fields(net: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """-> intensity (B, 20, 1, h, w), motion (B, 20, 2, h, w) from the evolution network."""
    b, _, h, w = x.shape
    intensity, motion = net.evo_net(x)
    return intensity.reshape(b, 20, 1, h, w), motion.reshape(b, 20, 2, h, w)


def pool_loss(y: torch.Tensor, fakes: torch.Tensor, mask: torch.Tensor, k: int) -> torch.Tensor:
    """J_pool = L_wdis(Q(y), mean_i Q(x̂_i)), Q = max-pool 5 / 2; outside the loss mask both sides read 0.
    y (B, 20, h, w), fakes (k·B, 20, h, w) ordered member-major, mask (B, 20, h, w) bool."""
    m = mask.to(y.dtype)
    qy = F.max_pool2d(y * m, 5, 2)
    qf = F.max_pool2d(fakes * m.repeat(k, 1, 1, 1), 5, 2).reshape(k, *qy.shape).mean(0)
    qm = F.max_pool2d(m, 5, 2) > 0
    d = (qy - qf).abs() * rain_weight(qy)
    return (d * qm).sum() / qm.sum().clamp_min(1)


class NowcastNetFT(nn.Module):
    def __init__(self, cfg: TrainConfig, *, stage: str = "evolution", init: str | None = None, accum: int = 4,
                 lam: float = 1e-2, evo_lr_ratio: float = 0.1, k: int = 4, beta: float = 6.0,
                 gamma: float = 20.0, n_members: int = 8, weights: str | None = str(WEIGHTS)):
        super().__init__()
        if stage not in STAGES:
            raise ValueError(f"stage {stage!r} not in {STAGES}")
        if stage == "gan" and accum != 1:
            raise ValueError("the GAN step updates D and G every batch; use accum = 1")
        self.name, self.cfg, self.stage = cfg.run, cfg, stage
        self.accum, self.lam, self.evo_lr_ratio = accum, lam, evo_lr_ratio
        self.k, self.beta, self.gamma, self.n_members = k, beta, gamma, n_members
        self.net = build_nowcastnet(cfg.crop, cfg.batch_size, weights=Path(weights) if weights else None)
        if init:  # fine-tune step 2 starts from the selected step-1 checkpoint
            state = torch.load(init, map_location="cpu")["model"]
            self.net.load_state_dict({k_[4:]: v for k_, v in state.items() if k_.startswith("net.")})
        self.disc = TemporalDiscriminator() if stage == "gan" else None
        self._noise_gen = torch.Generator().manual_seed(cfg.seed)
        self.train()  # pretrained NowcastNet in eval mode from construction on (frozen BN / SN)

    def train(self, mode: bool = True) -> NowcastNetFT:
        super().train(mode)
        self.net.eval()  # frozen BatchNorm statistics and spectral-norm vectors (see module docstring)
        return self

    def param_groups(self, cfg: TrainConfig) -> dict[str, list[dict]]:
        evo = list(self.net.evo_net.parameters())
        if self.stage == "evolution":
            return {"evo": [{"params": evo}]}
        gen = [p for n, p in self.net.named_parameters() if not n.startswith("evo_net.")]
        return {"disc": [{"params": list(self.disc.parameters())}], "gen": [{"params": gen}],
                "evo": [{"params": evo, "lr": cfg.lr * self.evo_lr_ratio}]}

    def _evolution(self, x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor):
        intensity, motion = evolution_fields(self.net, x)
        ev = evolve(x[:, -1:], motion.float(), intensity.float())
        return ev, evolution_loss(y, ev, motion.float(), mask, self.lam)

    def _step(self, opt: torch.optim.Optimizer, params) -> None:
        if self.cfg.clip_grad:
            torch.nn.utils.clip_grad_norm_(params, self.cfg.clip_grad)
        opt.step()
        opt.zero_grad(set_to_none=True)

    def training_step(self, batch: dict[str, torch.Tensor], opt: dict[str, torch.optim.Optimizer],
                      step: int) -> dict[str, float]:
        x, y, mask = batch["x"].clamp(0, CAP), batch["y"].clamp(0, CAP), batch["mask"]
        if self.stage == "evolution":
            _, j_evo = self._evolution(x, y, mask)
            (j_evo / self.accum).backward()
            if (step + 1) % self.accum == 0:
                self._step(opt["evo"], self.net.evo_net.parameters())
            return {"loss": float(j_evo.detach()), "j_evo": float(j_evo.detach())}

        ev, j_evo = self._evolution(x, y, mask)
        b, _, h, w = x.shape
        noise = torch.randn(self.k * b, NOISE_CHANNELS, h // 32, w // 32, generator=self._noise_gen).to(x.device)
        xk = x.repeat(self.k, 1, 1, 1)
        fakes = generate(self.net, xk, ev["nearest"].detach().repeat(self.k, 1, 1, 1), noise).float()

        d_real, d_fake = self.disc(x, y), self.disc(x, fakes[:b].detach())
        j_disc = (F.binary_cross_entropy_with_logits(d_real, torch.ones_like(d_real))
                  + F.binary_cross_entropy_with_logits(d_fake, torch.zeros_like(d_fake)))
        opt["disc"].zero_grad(set_to_none=True)
        j_disc.backward()
        self._step(opt["disc"], self.disc.parameters())

        d_gen = self.disc(xk, fakes)
        j_adv = F.binary_cross_entropy_with_logits(d_gen, torch.ones_like(d_gen))
        j_pool = pool_loss(y, fakes, mask, self.k)
        j_gen = self.beta * j_adv + self.gamma * j_pool
        opt["gen"].zero_grad(set_to_none=True)
        opt["evo"].zero_grad(set_to_none=True)
        self.disc.requires_grad_(False)
        (j_gen + j_evo).backward()  # disjoint graphs: evolved fields entered the generator detached
        self.disc.requires_grad_(True)
        self._step(opt["gen"], [p for n, p in self.net.named_parameters() if not n.startswith("evo_net.")])
        self._step(opt["evo"], self.net.evo_net.parameters())
        return {"loss": float(j_gen.detach()), "j_gen": float(j_gen.detach()), "j_adv": float(j_adv.detach()),
                "j_pool": float(j_pool.detach()), "j_disc": float(j_disc.detach()), "j_evo": float(j_evo.detach()),
                "d_real": float(torch.sigmoid(d_real.detach()).mean()),
                "d_fake": float(torch.sigmoid(d_fake.detach()).mean())}

    def forecaster(self, size: int = 512) -> NowcastNetZS:
        device = next(self.net.parameters()).device
        eval_net = build_nowcastnet(size, 1, device, weights=None)
        eval_net.load_state_dict(self.net.state_dict())
        eval_net.to(device).eval()

        def run(x: np.ndarray, noise: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                yy = eval_net(torch.from_numpy(x).to(device), torch.from_numpy(noise).to(device))
            return yy.float().cpu().numpy()

        f = NowcastNetZS(pool=1, n_members=self.n_members, chunk=1, model_fn=run, size=size)
        f.name = self.name
        return f


def eval_forecaster(cfg: dict, repo: Path | None = None) -> NowcastNetZS:
    """Forecaster for `nhabe eval` (MODELS["nowcastnet_ft"]), step 1 or step 2. Eval TOML keys: train_config (the
    run's TOML), ckpt ("selected" by default: runs/<run>/selected.json), n_members (default the run's, 8), name
    (default: the run), device. Relative paths are taken from the repo; the forecaster carries `checkpoint`, whose
    sha256 goes into the eval's model_id (C13). The step-2 `init` is not loaded: the checkpoint holds every weight."""
    import dataclasses
    import json

    import tomlkit

    from nhabe.paths import REPO

    repo = repo or REPO
    raw = tomlkit.parse((repo / cfg["train_config"]).read_text()).unwrap()
    fields = {f.name for f in dataclasses.fields(TrainConfig)}
    tcfg = TrainConfig(**{k: v for k, v in raw.items() if k in fields})
    ckpt = cfg.get("ckpt", "selected")
    if ckpt == "selected":
        run_dir = repo / "runs" / tcfg.run
        ckpt = run_dir / f"ckpt_{json.loads((run_dir / 'selected.json').read_text())['chosen']}.pt"
    ckpt = repo / ckpt
    args = dict(tcfg.model_args) | {"init": None}
    if "n_members" in cfg:
        args["n_members"] = int(cfg["n_members"])
    model = NowcastNetFT(tcfg, **args)
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
    model.to(cfg.get("device", "cuda:0"))
    f = model.forecaster(int(cfg.get("size", 512)))
    f.name, f.checkpoint = cfg.get("name", model.name), ckpt
    return f

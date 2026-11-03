"""Gradient ratio of the PCPSD term to the weighted L1 on a trained ModelB (B2's λ_spec, ADR-0004, TASKS M2-03).

For N training batches drawn like the loop draws them (importance-sampled 256² crops, the run's batch size), the
gradient norms over all trainable parameters of weighted L1 and of PCPSD (weight 1) are taken separately, under
the run's bf16 autocast; the report gives median and p90 of λ·|∇PCPSD| / |∇L1| for a few λ. Measured on B0 (26/10)
the ratio at λ = 0.01 was 5.3 (median; p90 27), hence B2's λ = 0.001; this re-measures it on a B1 checkpoint,
whose forecasts are sharper than B0's, before B2 starts. Writes runs/pcpsd_probe/<run>_step<k>.json.
`--term facl` measures the two FACL terms (FAL and FCL, each × √(HW), D-45) the same way, for B2-FACL's λ;
the output then goes to runs/pcpsd_probe/<run>_step<k>_facl.json.

    python -m nhabe.train.pcpsd_probe configs/train/b1.toml runs/b1/ckpt_last.pt [--n 32] [--device cuda:0]
        [--term pcpsd|facl]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tomlkit
import torch

from nhabe.data.codec import T
from nhabe.data.masks import MaskConfig, load_clutter
from nhabe.data.reader import EventReader
from nhabe.data.sampler import WeightedCrops, load_weights
from nhabe.models.losses import fal_fcl, pcpsd_loss
from nhabe.models.model_b import ModelB, weighted_l1
from nhabe.paths import DATA_ROOT, REPO, assert_writable
from nhabe.train.api import TrainConfig

LAMBDAS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0)


def grad_norms(model: ModelB, batch: dict[str, torch.Tensor], bf16: bool, term: str = "pcpsd") -> tuple[float, ...]:
    """(|∇ weighted L1|, |∇ PCPSD|) over the trainable parameters, from one forward pass; term "facl":
    (|∇ weighted L1|, |∇ √(HW)·FAL|, |∇ √(HW)·FCL|)."""
    params = [p for p in model.parameters() if p.requires_grad]
    dev = batch["x"].device
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16 and dev.type == "cuda"):
        pred_t = model.forward_parts(batch["x"])["pred_t"].float()
    pred_mm = torch.expm1(pred_t)
    l1 = weighted_l1(pred_mm, batch["y"], batch["mask"])
    if term == "facl":
        h, w = pred_t.shape[-2:]
        others = tuple(t * (h * w) ** 0.5 for t in fal_fcl(pred_t, T(batch["y"]), batch["mask"]))
    else:
        others = (pcpsd_loss(pred_mm.clamp(min=0), batch["y"], batch["mask"]),)
    losses = (l1, *others)
    norms = []
    for i, loss in enumerate(losses):
        grads = torch.autograd.grad(loss, params, retain_graph=i < len(losses) - 1, allow_unused=True)
        norms.append(float(torch.sqrt(sum((g.float() ** 2).sum() for g in grads if g is not None))))
    return tuple(norms)


def ratios(l1: np.ndarray, spec: np.ndarray, lambdas=LAMBDAS) -> dict[str, dict[str, float]]:
    """Median and p90 over batches of λ·|∇PCPSD| / |∇L1| for each λ."""
    r = spec / l1
    return {f"{lam:g}": {"median": float(np.median(lam * r)), "p90": float(np.percentile(lam * r, 90))}
            for lam in lambdas}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("train_config", type=Path)
    p.add_argument("ckpt", type=Path)
    p.add_argument("--n", type=int, default=32, help="training batches")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--term", choices=("pcpsd", "facl"), default="pcpsd")
    args = p.parse_args()

    raw = tomlkit.parse((REPO / args.train_config).read_text()).unwrap()
    cfg = TrainConfig(**{k: v for k, v in raw.items() if k in TrainConfig.__dataclass_fields__})
    dev = torch.device(args.device)
    model = ModelB(cfg, **cfg.model_args)
    state = torch.load(REPO / args.ckpt, map_location="cpu")
    model.load_state_dict(state["model"])
    model.to(dev).train()  # the loss the optimiser sees: train-mode BatchNorm, straight-through prior

    reader = EventReader(Path(raw.get("root", DATA_ROOT)).expanduser(), clutter=load_clutter(REPO / "meta" / "clutter"),
                         mask_cfg=MaskConfig())
    ids, q, sampler_cfg = load_weights(REPO / "meta" / "sampler")
    ds = WeightedCrops(reader, ids, q, "train", cfg=sampler_cfg, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    w = np.asarray(ds.sample_weights, dtype=np.float64)
    norms = []
    for _ in range(args.n):
        items = [ds[int(k)] for k in rng.choice(len(w), size=cfg.batch_size, p=w / w.sum())]
        batch = {k: torch.from_numpy(np.stack([it[k] for it in items])).to(dev) for k in ("x", "y", "mask")}
        norms.append(grad_norms(model, batch, cfg.bf16, args.term))
    norms = np.array(norms)
    l1 = norms[:, 0]
    names = ("fal", "fcl") if args.term == "facl" else ("pcpsd",)
    result = {"train_config": str(args.train_config), "ckpt": str(args.ckpt), "step": int(state.get("step", -1)),
              "n_batches": args.n, "batch_size": cfg.batch_size, "seed": args.seed,
              "grad_l1_median": float(np.median(l1))}
    for i, name in enumerate(names, 1):
        result[f"grad_{name}_median"] = float(np.median(norms[:, i]))
        result[f"ratio_lambda_x_{name}_over_l1"] = ratios(l1, norms[:, i])
    suffix = "_facl" if args.term == "facl" else ""
    out = assert_writable(REPO / "runs" / "pcpsd_probe") / f"{cfg.run}_step{result['step']}{suffix}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k.startswith("ratio")}, indent=1), f"-> {out}", sep="\n")


if __name__ == "__main__":
    main()

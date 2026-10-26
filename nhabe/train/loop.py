"""The shared training loop (D-20, SPEC §8). See nhabe/train/api.py for the model contract.

Per run, under runs/<run>/: meta.json (config, code stamp, provenance), log.jsonl (one record per
`log_every` steps and per validation), ckpt_last.pt / ckpt_best.pt, selected.json (final choice).
Stops at `max_steps` or when `max_hours` (D-27 cap) minus `final_reserve_h` is used up (the
final choice scores up to two checkpoints on all 3,373 val cases: ~20 min each for B, ~1 h for an 8-member
NowcastNet).
"""

from __future__ import annotations

import dataclasses
import json
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from nhabe.data.reader import EventReader
from nhabe.data.sampler import SamplerConfig, WeightedCrops
from nhabe.eval.contingency import calendar_days, primary_endpoint
from nhabe.eval.harness import score_cases
from nhabe.paths import assert_writable

from .api import TrainableModel, TrainConfig

WARMUP_STEPS = 500


def lr_factor(step: int, total: int) -> float:
    if step < WARMUP_STEPS:
        return (step + 1) / WARMUP_STEPS
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - WARMUP_STEPS) / max(1, total - WARMUP_STEPS))))


def _to_device(batch: dict, device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items() if isinstance(v, torch.Tensor)}


def validate(model: TrainableModel, reader: EventReader, case_ids: Sequence[str], split: str) -> float:
    """P on `case_ids` (val only — the data layer refuses test for selection, C7)."""
    if split.startswith("test"):
        raise ValueError("the training loop never scores the test split (C7, D-31)")
    model.eval()
    try:
        daily = score_cases(model.forecaster(), reader, case_ids, calendar_days(split), log_every=0)
    finally:
        model.train()
    return primary_endpoint(daily.total())


class JsonlLog:
    def __init__(self, path: Path):
        self.path = path

    def write(self, record: dict) -> None:
        with open(self.path, "a") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")


def train(cfg: TrainConfig, model: TrainableModel, reader: EventReader, train_ids: Sequence[str],
          weights: np.ndarray, val_indep: Sequence[str], val_all: Sequence[str], out_dir: Path, *,
          meta: dict | None = None, device: str = "cuda:0", writable_roots: Sequence[Path] | None = None,
          sampler_cfg: SamplerConfig | None = None, clock: Callable[[], float] = time.monotonic,
          vel_reader=None) -> dict:
    """`vel_reader` (nhabe.data.velocity.VelocityReader) adds batch["vel"] for direction C (cfg.velocity)."""
    out = assert_writable(out_dir, writable_roots)
    out.mkdir(parents=True, exist_ok=True)
    log = JsonlLog(out / "log.jsonl")
    dev = torch.device(device)
    torch.manual_seed(cfg.seed)
    model.to(dev).train()

    opts = {name: torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
            for name, groups in model.param_groups(cfg).items()}
    base_lrs = {name: [g["lr"] for g in o.param_groups] for name, o in opts.items()}
    step, best = 0, -math.inf
    ckpt_last = out / "ckpt_last.pt"
    if ckpt_last.exists():  # resume
        state = torch.load(ckpt_last, map_location=dev)
        model.load_state_dict(state["model"])
        for name, o in opts.items():
            o.load_state_dict(state["opt"][name])
        step, best = state["step"], state["best"]
    elif cfg.init:  # a new run that starts from another run's weights (axis D: pretrain -> fine-tune)
        state = torch.load(cfg.init, map_location=dev)["model"]
        # a model whose shape differs from the source (C = main model + 13 zero-initialised velocity inputs)
        # maps the weights itself
        model.load_init(state) if hasattr(model, "load_init") else model.load_state_dict(state)
    # crops are drawn with replacement; a resumed run draws a fresh stream (seed + step), not a replay
    ds = WeightedCrops(reader, train_ids, weights, "train", cfg=sampler_cfg or SamplerConfig(), seed=cfg.seed + step)
    if vel_reader is not None:
        from nhabe.data.velocity import VelocityCrops

        ds = VelocityCrops(ds, vel_reader)
    sampler = WeightedRandomSampler(ds.sample_weights, num_samples=max(1, cfg.max_steps - step) * cfg.batch_size,
                                    replacement=True, generator=torch.Generator().manual_seed(cfg.seed + step))
    loader = DataLoader(ds, batch_size=cfg.batch_size, sampler=sampler, num_workers=cfg.num_workers,
                        pin_memory=dev.type == "cuda", drop_last=True, persistent_workers=cfg.num_workers > 0)
    (out / "meta.json").write_text(json.dumps(
        (meta or {}) | {"config": dataclasses.asdict(cfg), "resumed_at_step": step}, indent=1, sort_keys=True) + "\n")

    def save(path: Path) -> None:
        torch.save({"model": model.state_dict(), "opt": {n: o.state_dict() for n, o in opts.items()},
                    "step": step, "best": best}, path)

    budget_s = (cfg.max_hours - cfg.final_reserve_h) * 3600
    t_start, t_log, n_log = clock(), clock(), 0
    autocast = torch.autocast(dev.type, dtype=torch.bfloat16, enabled=cfg.bf16)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    stop = "max_steps"
    for batch in loader:
        if step >= cfg.max_steps:
            break
        if clock() - t_start > budget_s:
            stop = "max_hours"
            break
        for name, o in opts.items():
            for g, lr0 in zip(o.param_groups, base_lrs[name], strict=True):
                g["lr"] = lr0 * lr_factor(step, cfg.max_steps)
        with autocast:
            logs = model.training_step(_to_device(batch, dev), opts, step)
        if not math.isfinite(logs["loss"]):
            save(out / "ckpt_nan.pt")
            log.write({"step": step, "error": "non-finite loss", **logs})
            raise FloatingPointError(f"{cfg.run}: non-finite loss at step {step}")
        step += 1
        n_log += 1
        if step % cfg.log_every == 0:
            now = clock()
            vram = torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else 0.0
            log.write({"step": step, "lr": opts[next(iter(opts))].param_groups[0]["lr"],
                       "s_per_iter": (now - t_log) / n_log, "vram_peak_gb": round(vram, 3),
                       "hours": (now - t_start) / 3600, **logs})
            t_log, n_log = now, 0
        if step % cfg.val_every == 0:
            p = validate(model, reader, val_indep, "val_indep")
            log.write({"step": step, "val_indep_P": p})
            save(ckpt_last)
            if p > best:
                best = p
                save(out / "ckpt_best.pt")
    save(ckpt_last)
    if not (out / "ckpt_best.pt").exists():
        save(out / "ckpt_best.pt")

    # final choice by P on every val case (D-31), between the best monitored and the last checkpoint
    results = {}
    best_step = torch.load(out / "ckpt_best.pt", map_location="cpu")["step"]
    for tag in ("best", "last") if best_step != step else ("last",):  # same checkpoint: score it once
        model.load_state_dict(torch.load(out / f"ckpt_{tag}.pt", map_location=dev)["model"])
        results[tag] = validate(model, reader, val_all, "val")
    chosen = max(results, key=lambda k: results[k])
    selected = {"chosen": chosen, "val_P": results, "steps": step, "stopped_by": stop,
                "hours": (clock() - t_start) / 3600}
    (out / "selected.json").write_text(json.dumps(selected, indent=1, sort_keys=True) + "\n")
    model.load_state_dict(torch.load(out / f"ckpt_{chosen}.pt", map_location=dev)["model"])
    return selected

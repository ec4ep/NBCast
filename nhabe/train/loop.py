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
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from nhabe.data.reader import EventReader
from nhabe.data.sampler import SamplerConfig, WeightedCrops
from nhabe.eval.contingency import calendar_days, primary_endpoint, scores
from nhabe.eval.harness import score_cases
from nhabe.eval.protocol import PRIMARY_LEADS, THRESHOLDS
from nhabe.paths import assert_writable

from .api import TrainableModel, TrainConfig

WARMUP_STEPS = 500


def lr_factor(step: int, total: int, time_frac: float = 0.0) -> float:
    """Linear warmup, then cosine to 0 over whichever runs out first: steps or the time budget (`time_frac` =
    share of it used). A run cut by the time cap is then annealed too, whatever its s/iter (fair between models)."""
    if step < WARMUP_STEPS:
        return (step + 1) / WARMUP_STEPS
    progress = max((step - WARMUP_STEPS) / max(1, total - WARMUP_STEPS), time_frac)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def _to_device(batch: dict, device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items() if isinstance(v, torch.Tensor)}


def validate(model: TrainableModel, reader: EventReader, case_ids: Sequence[str], split: str) -> tuple[float, float]:
    """(P, CSI1) on `case_ids` (val only — the data layer refuses test for selection, C7). CSI1 = mean CSI(>=1 mm/h)
    over the same leads breaks ties on P: a model that never reaches 10 mm/h at long leads (B0, MSE in T space)
    has P = 0 at every checkpoint, and the first one would otherwise be kept."""
    if split.startswith("test"):
        raise ValueError("the training loop never scores the test split (C7, D-31)")
    if torch.cuda.is_available():  # the allocator's cache from training steps (~3 GB for B3) would crowd the 512²
        torch.cuda.empty_cache()   # forecasts (27/10: b3_smoke_v2 ran out of memory in its first validation)
    model.eval()
    try:
        daily = score_cases(model.forecaster(), reader, case_ids, calendar_days(split), log_every=0)
    finally:
        model.train()
        if torch.cuda.is_available():  # and after: the 512² forecasts' cache, kept, pushed the next training steps
            torch.cuda.empty_cache()   # into shared memory on the 6 GB laptop (WDDM): 3.9 -> 12 s/it (02/11)
    total = daily.total()
    with np.errstate(invalid="ignore", divide="ignore"):
        csi1 = float(np.nanmean(scores(total)["csi"][[lead - 1 for lead in PRIMARY_LEADS], THRESHOLDS.index(1.0)]))
    return primary_endpoint(total), csi1


def choose(results: dict[str, tuple[float, float]]) -> str:
    """Final checkpoint from {"best", "last"} -> (P, CSI1) on all val: higher P, then higher CSI1, then the later."""
    return "last" if results["last"] >= results.get("best", results["last"]) else "best"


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
    step, best, elapsed_before = 0, (-math.inf, -math.inf), 0.0
    ckpt_last = out / "ckpt_last.pt"
    if ckpt_last.exists():  # resume
        state = torch.load(ckpt_last, map_location=dev)
        model.load_state_dict(state["model"])
        for name, o in opts.items():
            o.load_state_dict(state["opt"][name])
        step, best, elapsed_before = state["step"], state["best"], state.get("elapsed_s", 0.0)
        if not isinstance(best, (tuple, list)):  # checkpoints before the CSI1 tie-break stored P alone
            best = (best, -math.inf)
        best = tuple(best)
    elif cfg.init:  # a new run that starts from another run's weights (axis D: pretrain -> fine-tune)
        state = torch.load(cfg.init, map_location=dev)["model"]
        # a model whose shape differs from the source (C = main model + 13 zero-initialised velocity inputs)
        # maps the weights itself
        model.load_init(state) if hasattr(model, "load_init") else model.load_state_dict(state)
    # crops are drawn with replacement; a resumed run draws a fresh stream (seed + step), not a replay
    ds = WeightedCrops(reader, train_ids, weights, "train", cfg=sampler_cfg or SamplerConfig(), seed=cfg.seed + step)
    if getattr(model, "full_frame", False):  # Earthformer (D-71): whole 512² frames, one item per window
        from nhabe.models.earthformer import FullFrames

        ds = FullFrames(ds)
    if vel_reader is not None:
        from nhabe.data.velocity import VelocityCrops

        ds = VelocityCrops(ds, vel_reader)
    if any(getattr(model, k, False) for k in ("time_ctx", "film_ctx", "clim_ctx")):  # context rows (D-46, D-50)
        from nhabe.models.context import ContextCrops

        ds = ContextCrops(ds, getattr(model, "climatology", None) if getattr(model, "clim_ctx", False) else None)
    if getattr(model, "cmax_film", False):  # B4-cmax (D-62): reader set by `nhabe train`
        from nhabe.data.cmax import CmaxCrops

        ds = CmaxCrops(ds, model.cmax_reader)
    if getattr(model, "sat_film", False):  # satellite row (D-66): reader set by `nhabe train`
        from nhabe.data.himawari import SatCrops

        ds = SatCrops(ds, model.sat_reader)
    sampler = WeightedRandomSampler(ds.sample_weights, num_samples=max(1, cfg.max_steps - step) * cfg.batch_size,
                                    replacement=True, generator=torch.Generator().manual_seed(cfg.seed + step))
    loader = DataLoader(ds, batch_size=cfg.batch_size, sampler=sampler, num_workers=cfg.num_workers,
                        pin_memory=dev.type == "cuda", drop_last=True, persistent_workers=cfg.num_workers > 0)
    # one entry per (re)start: a resume must not erase the provenance (code stamp, config) of earlier segments
    meta_path = out / "meta.json"
    segments = json.loads(meta_path.read_text()).get("segments", []) if meta_path.exists() else []
    segments.append((meta or {}) | {"config": dataclasses.asdict(cfg), "resumed_at_step": step})
    meta_path.write_text(json.dumps(segments[-1] | {"segments": segments}, indent=1, sort_keys=True) + "\n")

    budget_s = (cfg.max_hours - cfg.final_reserve_h) * 3600
    t_start, t_log, n_log = clock(), clock(), 0

    def elapsed() -> float:  # training time over every segment of the run: the D-27 cap is per run, not per process
        return elapsed_before + clock() - t_start

    def save(path: Path) -> None:  # atomic: a crash mid-write must not leave a truncated checkpoint
        tmp = path.with_name(path.name + ".tmp")
        torch.save({"model": model.state_dict(), "opt": {n: o.state_dict() for n, o in opts.items()},
                    "step": step, "best": best, "elapsed_s": elapsed()}, tmp)
        os.replace(tmp, path)

    autocast = torch.autocast(dev.type, dtype=torch.bfloat16, enabled=cfg.bf16)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    stop = "max_steps"
    for batch in loader:
        if step >= cfg.max_steps:
            break
        spent = elapsed()
        if spent > budget_s:
            stop = "max_hours"
            break
        for name, o in opts.items():
            for g, lr0 in zip(o.param_groups, base_lrs[name], strict=True):
                g["lr"] = lr0 * lr_factor(step, cfg.max_steps, spent / budget_s if budget_s > 0 else 1.0)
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
                       "hours": (elapsed_before + now - t_start) / 3600, **logs})
            t_log, n_log = now, 0
        if step % cfg.ckpt_every == 0 and step % cfg.val_every != 0:
            save(ckpt_last)
        if step % cfg.val_every == 0:
            score = validate(model, reader, val_indep, "val_indep")
            if dev.type == "cuda":  # vram_peak_gb then reports the training steps, not the validation's forecasts
                torch.cuda.reset_peak_memory_stats(dev)
            log.write({"step": step, "val_indep_P": score[0], "val_indep_csi1": score[1]})
            improved = score >= best  # (P, CSI1); a full tie keeps the later checkpoint
            best = max(best, score)  # before saving ckpt_last, so a resume knows the best reached here
            save(ckpt_last)
            if improved:
                save(out / "ckpt_best.pt")
    save(ckpt_last)
    if not (out / "ckpt_best.pt").exists():
        save(out / "ckpt_best.pt")

    # final choice by P on every val case (D-31), between the best monitored and the last checkpoint; a model that
    # is only scored on *_indep chooses there too (`select_split`, STLDM: D-41); the keys stay "val_P"/"val_csi1"
    split = getattr(model, "select_split", "val")
    if split not in ("val", "val_indep"):
        raise ValueError(f"select_split must be 'val' or 'val_indep', got {split!r}")
    results = {}
    best_step = torch.load(out / "ckpt_best.pt", map_location="cpu")["step"]
    for tag in ("best", "last") if best_step != step else ("last",):  # same checkpoint: score it once
        model.load_state_dict(torch.load(out / f"ckpt_{tag}.pt", map_location=dev)["model"])
        results[tag] = validate(model, reader, val_all if split == "val" else val_indep, split)
    chosen = choose(results)
    selected = {"chosen": chosen, "val_P": {k: v[0] for k, v in results.items()},
                "val_csi1": {k: v[1] for k, v in results.items()}, "steps": step, "stopped_by": stop,
                "hours": elapsed() / 3600, "select_split": split}
    (out / "selected.json").write_text(json.dumps(selected, indent=1, sort_keys=True) + "\n")
    model.load_state_dict(torch.load(out / f"ckpt_{chosen}.pt", map_location=dev)["model"])
    return selected

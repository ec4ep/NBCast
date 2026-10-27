"""GPU probe for M1-07 / M3-01: peak VRAM of one training step and the cost of one forecast member.

    python -m nhabe.models.stldm_probe [--out runs/stldm_probe/probe.json]

Measures, with bf16 autocast as in the shared loop:
- STLDM training step at 128² (batch 1, 2, 4) and 256² (batch 1, 2): peak GiB, or "oom";
- STLDM one member at 512², DDIM 20 steps: seconds (median of 3 after one warm-up) and peak GiB;
- FlowHead (49 conditioning channels) training step at 256², batch 2: peak GiB.
Decides nothing; the crop of the STLDM run is chosen from these numbers (≤ 10.5 GB, CONSTRAINTS).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from nhabe.train.api import TrainConfig

from .flow_head import FlowHead, cfm_loss
from .stldm import STLDM


def _peak_gib(dev: torch.device) -> float:
    return round(torch.cuda.max_memory_allocated(dev) / 2**30, 3)


def stldm_step(crop: int, batch: int, dev: torch.device) -> float | str:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    try:
        m = STLDM(TrainConfig(run="probe", model="stldm", crop=crop, batch_size=batch)).to(dev).train()
        opt = {"main": torch.optim.AdamW(m.parameters(), lr=1e-4)}
        b = {"x": torch.rand(batch, 9, crop, crop, device=dev) * 20,
             "y": torch.rand(batch, 20, crop, crop, device=dev) * 20,
             "mask": torch.ones(batch, 20, crop, crop, dtype=torch.bool, device=dev)}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            m.training_step(b, opt, 0)
        return _peak_gib(dev)
    except torch.OutOfMemoryError:
        return "oom"
    finally:
        torch.cuda.empty_cache()


def stldm_member(dev: torch.device, size: int = 512, steps: int = 20) -> dict:
    m = STLDM(TrainConfig(run="probe", model="stldm", crop=256, batch_size=1), n_members=1,
              sampling_steps=steps).to(dev).eval()
    f = m.forecaster()
    x = (np.random.default_rng(0).random((9, size, size)) * 20).astype(np.float32)
    torch.cuda.reset_peak_memory_stats(dev)
    f.predict(x, event_id="probe", seed=0)
    times = []
    for i in range(3):
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        f.predict(x, event_id="probe", seed=i + 1)
        torch.cuda.synchronize(dev)
        times.append(time.perf_counter() - t0)
    return {"s_per_member": round(statistics.median(times), 3), "peak_gib": _peak_gib(dev), "ddim_steps": steps}


def flow_head_step(dev: torch.device, crop: int = 256, batch: int = 2) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    head = FlowHead(c_cond=49).to(dev)
    r = torch.randn(batch, 20, crop, crop, device=dev)
    cond = torch.randn(batch, 49, crop, crop, device=dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = cfm_loss(head, r, cond, torch.ones_like(r, dtype=torch.bool))
    loss.backward()
    return {"crop": crop, "batch": batch, "peak_gib": _peak_gib(dev),
            "n_params_m": round(sum(p.numel() for p in head.parameters()) / 1e6, 2)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("runs/stldm_probe/probe.json"))
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    dev = torch.device(args.device)
    torch.zeros(1, device=dev)  # CUDA context first: reset_peak_memory_stats raises "Invalid device argument" before it
    result = {"stldm_train_step_gib": {f"{c}x{b}": stldm_step(c, b, dev) for c, b in
                                       ((128, 1), (128, 2), (128, 4), (256, 1), (256, 2))},
              "stldm_member_512": stldm_member(dev),
              "flow_head_train_step": flow_head_step(dev),
              "gpu": torch.cuda.get_device_name(dev)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()

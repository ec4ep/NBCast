"""Short Earthformer training probes (D-71 follow-up): does the model still depend on its input?

The first full run (13/11, lr 1e-3, batch 1, bf16) collapsed to one constant forecast for every case. This trains
`steps` steps with the real whole-frame sampler and, every `every` steps, forecasts three fixed val cases and prints
the mean absolute difference between their forecasts (0 = collapsed), the forecast maximum and the masked MSE in T
space on those cases. Read-only for runs/: nothing is saved.

    python tools/earthformer_probe.py LR BF16(0|1) STEPS [ACCUM] [EVERY]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from nhabe.data.codec import T
from nhabe.data.masks import MaskConfig, load_clutter
from nhabe.data.reader import EventReader
from nhabe.data.sampler import WeightedCrops, load_weights
from nhabe.models.earthformer import Earthformer, FullFrames
from nhabe.paths import DATA_ROOT, REPO
from nhabe.train.api import TrainConfig

lr, bf16, steps = float(sys.argv[1]), sys.argv[2] == "1", int(sys.argv[3])
accum = int(sys.argv[4]) if len(sys.argv) > 4 else 1
every = int(sys.argv[5]) if len(sys.argv) > 5 else 250
dev = torch.device("cuda:0")
torch.manual_seed(0)

reader = EventReader(Path(DATA_ROOT).expanduser(), clutter=load_clutter(REPO / "meta" / "clutter"),
                     mask_cfg=MaskConfig())
ids, q, scfg = load_weights(REPO / "meta" / "sampler")
ds = FullFrames(WeightedCrops(reader, ids, q, "train", cfg=scfg, seed=0))
sampler = WeightedRandomSampler(ds.sample_weights, num_samples=steps * accum, replacement=True,
                                generator=torch.Generator().manual_seed(0))
loader = DataLoader(ds, batch_size=1, sampler=sampler, num_workers=6, pin_memory=True, drop_last=True)

cases = json.loads((REPO / "meta" / "showcase" / "val.json").read_text())["cases"][:3]
probe = [reader.load(c) for c in cases]
px = torch.from_numpy(np.stack([np.nan_to_num(e.x) for e in probe])).float().to(dev)
py = torch.from_numpy(np.stack([np.nan_to_num(e.y) for e in probe])).float().to(dev)
pm = torch.from_numpy(np.stack([e.loss_mask for e in probe])).to(dev)

cfg = TrainConfig(run="ef_probe", model="earthformer", lr=lr, weight_decay=0.0, batch_size=1)
model = Earthformer(cfg).to(dev).train()
opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)


def check(step: int, t0: float) -> None:
    model.eval()
    with torch.no_grad():
        pred_t = torch.cat([model.forward_t(px[i:i + 1]).float() for i in range(len(probe))])
    model.train()
    pred = torch.expm1(pred_t).clamp(min=0)
    diff = float((pred[0] - pred[1]).abs().mean() + (pred[0] - pred[2]).abs().mean()) / 2
    mse = float((((pred_t - T(py)) ** 2) * pm).sum() / pm.sum())
    print(json.dumps({"lr": lr, "bf16": bf16, "accum": accum, "step": step, "case_diff_mm": round(diff, 4),
                      "pred_max": round(float(pred.max()), 2), "frac_gt1": round(float((pred > 1).float().mean()), 4),
                      "probe_mse_T": round(mse, 4), "min": round((time.time() - t0) / 60, 1)}), flush=True)


t0, step, micro = time.time(), 0, 0
check(0, t0)
for batch in loader:
    for g in opt.param_groups:
        g["lr"] = lr * min(1.0, (step + 1) / 500)
    b = {k: v.to(dev, non_blocking=True) for k, v in batch.items() if isinstance(v, torch.Tensor)}
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        loss = model.losses(b)["loss"] / accum
    loss.backward()
    micro += 1
    if micro % accum:
        continue
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    step += 1
    if step % every == 0:
        check(step, t0)
    if step >= steps:
        break

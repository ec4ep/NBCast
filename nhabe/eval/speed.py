"""Speed and size of a model (SPEC §5.4, S8): parameters, peak VRAM, seconds per forecast at batch 1 on 512².

    python -m nhabe.eval.speed configs/eval/<model>.toml [--repeats 50] [--warmup 5]

Builds the forecaster exactly as `nhabe eval` does (same eval config), feeds it the first case of the config's split
`--repeats` times after `--warmup` calls, and writes runs/eval/<model>/speed.json: median and IQR of seconds per
forecast, seconds per member, peak VRAM of the timed calls, number of parameters. GPU timings must run alone
(through the GPU queue); pysteps runs on the CPU and records its thread count and the load average.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

CPU_MODELS = ("persistence", "lk", "sprog", "steps")  # pysteps runs on the CPU (SPEC §5.4)


def n_parameters(forecaster) -> int | None:
    """Parameters of the network behind a forecaster, or None for a model without one (persistence, pysteps)."""
    import torch

    for attr in ("model", "net"):
        m = getattr(forecaster, attr, None)
        if isinstance(m, torch.nn.Module):
            return sum(p.numel() for p in m.parameters())
    if type(forecaster).__name__ == "NowcastNetZS":  # the network lives in a closure: count a fresh copy
        from nhabe.models.nowcastnet_ft import build_nowcastnet

        return sum(p.numel() for p in build_nowcastnet(forecaster.size, 1, weights=None).parameters())
    return None


def time_forecaster(predict: Callable[[], object], *, repeats: int, warmup: int,
                    clock: Callable[[], float] = time.perf_counter) -> list[float]:
    for _ in range(warmup):
        predict()
    times = []
    for _ in range(repeats):
        t0 = clock()
        predict()  # numpy output: any GPU work has finished when it returns
        times.append(clock() - t0)
    return times


def summary(times: list[float], n_members: int) -> dict:
    med = float(statistics.median(times))
    q25, q75 = (float(v) for v in np.quantile(times, [0.25, 0.75]))
    return {"s_per_forecast_median": round(med, 4), "s_per_forecast_iqr": [round(q25, 4), round(q75, 4)],
            "n_members": n_members, "s_per_member_median": round(med / n_members, 4) if n_members > 1 else None}


def measure(cfg: dict, *, repeats: int, warmup: int) -> dict:
    """Keys read by the report (Handoff, 26/10): model, device, n_params, vram_peak_gb, grid, batch, n_warmup,
    n_timed, s_per_forecast_median, s_per_forecast_iqr, n_members, s_per_member_median, deployed, measured_utc;
    CPU runs add cpu_threads and loadavg (the GPU host is shared)."""
    import datetime as dt

    import torch

    from nhabe.__main__ import DEFAULT_ROOT, MODELS, cases_for, deployed_stamp
    from nhabe.data.masks import MaskConfig, load_clutter
    from nhabe.data.reader import EventReader
    from nhabe.forecasters.base import case_seed
    from nhabe.paths import REPO

    root = Path(cfg.get("root", DEFAULT_ROOT)).expanduser()
    case_ids, _ = cases_for(cfg["split"], None, root, cfg.get("subset"))
    reader = EventReader(root, clutter=load_clutter(REPO / "meta" / "clutter"), mask_cfg=MaskConfig())
    case = case_ids[0]
    x = reader.load(case).x
    f = MODELS[cfg["model"]](cfg)
    device = str(cfg.get("device", "cuda:0")) if cfg["model"] not in CPU_MODELS else "cpu"
    cuda = device.startswith("cuda") and torch.cuda.is_available()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    load_before = os.getloadavg()
    times = time_forecaster(lambda: f.predict(x, event_id=case, seed=case_seed(case)), repeats=repeats,
                            warmup=warmup)
    out = {"model": f.name, "device": device if cuda else "cpu", "n_params": n_parameters(f),
           "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3) if cuda else None,
           "grid": int(x.shape[-1]), "batch": 1, "n_warmup": warmup, "n_timed": repeats,
           **summary(times, int(getattr(f, "n_members", 1))), "case": case, "deployed": deployed_stamp(),
           "measured_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "gpu_name": torch.cuda.get_device_name() if cuda else None, "torch": torch.__version__}
    if not cuda:
        out["cpu_threads"] = os.environ.get("OMP_NUM_THREADS", str(os.cpu_count()))
        out["loadavg"] = [round(v, 2) for v in load_before] + [round(v, 2) for v in os.getloadavg()]
    return out


def main() -> None:
    import tomlkit

    from nhabe.paths import REPO

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", type=Path)
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--warmup", type=int, default=5)
    args = p.parse_args()
    cfg = tomlkit.parse(args.config.read_text()).unwrap()
    result = measure(cfg, repeats=args.repeats, warmup=args.warmup) | {"config": str(args.config)}
    out = speed_path(cfg, REPO)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(json.dumps(result))


def speed_path(cfg: dict, repo: Path) -> Path:
    """runs/eval/<model dir>/speed.json: the parent of the config's metrics directory (runs/eval/<model>/<split>)."""
    out = Path(cfg.get("out", Path("runs") / "eval" / cfg["model"] / cfg["split"]))
    out = out if out.is_absolute() else repo / out
    return out.parent / "speed.json"


if __name__ == "__main__":
    main()

"""Run NowcastNet on the event directories made by tools/radar_prep.py, keeping forecasts by event name.

Unlike nowcastnet/inference.py (result folders numbered by loader order, centre crop, matplotlib
PNGs), this writes one compact file per event, full frame, for tools/radar_viewer.py:

    OUT/predictions/<stream>/<event>.npz   "rain": uint16 (20, H, W) = round(R[mm/h] * 10)

The noise of each event is seeded from its name, so reruns give the same forecast.
Events already predicted are skipped. Run with the project venv (torch), on the GPU host:

    .venv/bin/python tools/nowcast_events.py data/nhabe --stream NHB_CD1_cmax --top 300
    .venv/bin/python tools/nowcast_events.py data/nhabe --stream NHB_CD1_cmax --start 2021-08-01 --end 2021-08-31
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nowcastnet.datasets.radar_dataset import RadarDataset  # noqa: E402 — imported after the sys.path setup above
from nowcastnet.model.nowcastnet import NowcastNet  # noqa: E402 — imported after the sys.path setup above
from nowcastnet.utils.parsing import InferenceConfig  # noqa: E402 — imported after the sys.path setup above


def select_events(events_dir: Path, args) -> list[str]:
    with open(events_dir / "events.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if args.start:
        rows = [r for r in rows if r["event"][:8] >= args.start.replace("-", "")]
    if args.end:
        rows = [r for r in rows if r["event"][:8] <= args.end.replace("-", "")]
    if args.top:
        rows = sorted(rows, key=lambda r: -float(r["mean_cov20"]))[: args.top]
    return sorted(r["event"] for r in rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", help="radar_prep output root (events/, predictions/)")
    p.add_argument("--stream", default="NHB_CD1_cmax")
    p.add_argument("--weights", default="data/weights/nowcastnet.pt")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--start", help="YYYY-MM-DD, inclusive")
    p.add_argument("--end", help="YYYY-MM-DD, inclusive")
    p.add_argument("--top", type=int, help="only the N rainiest events (by mean area >= 20 dBZ)")
    args = p.parse_args()

    out = Path(args.out).resolve()
    events_dir = out / "events" / args.stream
    dest = out / "predictions" / args.stream
    dest.mkdir(parents=True, exist_ok=True)
    names = [n for n in select_events(events_dir, args) if not (dest / f"{n}.npz").exists()]
    print(f"{len(names)} events to predict -> {dest}", flush=True)
    if not names:
        return

    cfg = InferenceConfig(dataset_path=str(events_dir), weights_path=args.weights, device=args.device)
    cfg.total_length = cfg.input_length + cfg.pred_length
    cfg.generator_decoder_input_channels = cfg.generator_base_channels * 10
    dataset = RadarDataset({
        "image_height": cfg.image_height, "image_width": cfg.image_width, "pred_length": cfg.pred_length,
        "input_length": cfg.input_length, "dataset_path": str(events_dir),
        "input_data_type": "float32", "output_data_type": "float32",
    })
    position = {s[0].parent.name: i for i, s in enumerate(dataset.sample_list)}

    model = NowcastNet(cfg)
    model.load_state_dict(torch.load(args.weights, map_location=args.device))
    model.to(args.device).eval()
    shape = (1, cfg.generator_base_channels, cfg.image_height // 32, cfg.image_width // 32)

    t0 = time.time()
    for k, name in enumerate(names, 1):
        observed, _ = dataset[position[name]]
        noise = np.random.default_rng(zlib.crc32(name.encode())).standard_normal(shape).astype(np.float32)
        with torch.no_grad():
            pred = model(torch.from_numpy(observed[None]).to(args.device), torch.from_numpy(noise).to(args.device))
        rain = np.clip(np.round(np.maximum(pred[0].cpu().numpy(), 0) * 10), 0, 65535).astype(np.uint16)
        tmp = dest / f"{name}.part.npz"
        np.savez_compressed(tmp, rain=rain)
        tmp.replace(dest / f"{name}.npz")
        if k % 25 == 0 or k == len(names):
            print(f"  {k}/{len(names)}  {(time.time() - t0) / k:.2f} s/event", flush=True)


if __name__ == "__main__":
    main()

"""Preprocessing ablation on Nha Be: input product (cmax / ppi / hybrid), grid (1 / 2 km), no-data mask.

Every forecast is scored against the SAME truth: the hybrid field at 1 km (0.5 deg PPI, its blanked sector
filled from the column maximum, see radar_prep.hybrid_png), Marshall-Palmer mm/h, no-data pixels excluded,
central 384 x 384 km. NowcastNet runs zero-shot (US MRMS weights); persistence and pysteps Lucas-Kanade
(with and without the no-data mask) are references. Run with the project venv on the GPU host:

    .venv/bin/python tools/ablation_preproc.py data/nhabe --task CD1 --events 80
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
import warnings
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nowcastnet.model.nowcastnet import NowcastNet  # noqa: E402 — imported after the sys.path setup above
from nowcastnet.utils.parsing import InferenceConfig  # noqa: E402 — imported after the sys.path setup above
from radar_prep import hybrid_png, load_index  # noqa: E402 — imported after the sys.path setup above

warnings.filterwarnings("ignore")
THRESHOLDS = [1.0, 8.0, 16.0]
LEADS = [0, 2, 5, 11]  # 10, 30, 60, 120 min
CROP = slice(256 - 192, 256 + 192)


def pick_events(out: Path, task: str, n: int, gap_h: float = 6.0) -> list[str]:
    index = load_index(out)
    cmax = index[f"NHB_{task}_cmax"]
    with open(out / "events" / f"NHB_{task}_ppi" / "events.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    step = np.timedelta64(10, "m")
    ok = []
    for r in rows:
        t0 = np.datetime64(r["start_utc"])
        slots = [str(t0 + step * i).replace("-", "").replace("T", "").replace(":", "")[:12] for i in range(29)]
        if all(s in cmax for s in slots):
            ok.append(r["event"])
    rng = random.Random(0)
    rng.shuffle(ok)
    chosen = []
    for want, cond in [(n // 3, lambda e: e < "2021"), (n - n // 3, lambda e: e >= "2021")]:
        got = []
        for e in ok:
            t = np.datetime64(f"{e[:4]}-{e[4:6]}-{e[6:8]}T{e[8:10]}:{e[10:12]}")
            if cond(e) and all(abs((t - u) / np.timedelta64(1, "h")) >= gap_h for u in got):
                got.append(t)
                chosen.append(e)
            if len(got) == want:
                break
    return sorted(chosen)


def load_event(out: Path, task: str, event: str, index: dict) -> dict[str, np.ndarray]:
    t0 = np.datetime64(f"{event[:4]}-{event[4:6]}-{event[6:8]}T{event[8:10]}:{event[10:12]}")
    slots = [str(t0 + np.timedelta64(10 * i, "m")).replace("-", "").replace("T", "").replace(":", "")[:12]
             for i in range(29)]
    pngs = {f: np.stack([cv2.imread(str(out / index[f"NHB_{task}_{f}"][s]["png"]), cv2.IMREAD_UNCHANGED)
                         for s in slots]) for f in ("ppi", "cmax")}
    pngs["hyb"] = hybrid_png(pngs["ppi"], pngs["cmax"])
    rain = {}
    for f, p in pngs.items():
        r = np.maximum(p.astype(np.float32) / 10 - 3, 0)
        r[p == 0] = np.nan
        rain[f] = r
    return rain


def model(size: int, weights: str, device: str) -> NowcastNet:
    cfg = InferenceConfig(dataset_path="", weights_path=weights, device=device, image_height=size, image_width=size)
    cfg.total_length = cfg.input_length + cfg.pred_length
    cfg.generator_decoder_input_channels = cfg.generator_base_channels * 10
    m = NowcastNet(cfg)
    m.load_state_dict(torch.load(weights, map_location=device))
    return m.to(device).eval()


def nowcastnet(m: NowcastNet, rain_in: np.ndarray, seed: int, device: str, pool: int = 1) -> np.ndarray:
    x = rain_in
    if pool > 1:  # block mean over covered pixels; no coverage -> NaN
        n, h, w = x.shape
        x = np.nanmean(x.reshape(n, h // pool, pool, w // pool, pool), axis=(2, 4))
    x = np.clip(np.nan_to_num(x), 0, 128).astype(np.float32)
    size = x.shape[-1]
    noise = np.random.default_rng(seed).standard_normal((1, 32, size // 32, size // 32)).astype(np.float32)
    with torch.no_grad():
        y = m(torch.from_numpy(x[None]).to(device), torch.from_numpy(noise).to(device))[0].cpu().numpy()
    if pool > 1:
        y = np.repeat(np.repeat(y, pool, axis=1), pool, axis=2)
    return y


def lucas_kanade(rain_in: np.ndarray, masked: bool) -> np.ndarray:
    from pysteps.extrapolation.semilagrangian import extrapolate
    from pysteps.motion.lucaskanade import dense_lucaskanade
    from pysteps.utils.transformation import dB_transform

    r = rain_in[-3:].copy()
    if not masked:
        r = np.nan_to_num(r)  # no data read as "no rain"
    db, _ = dB_transform(r, threshold=0.1, zerovalue=-15.0)
    if masked:  # pysteps LK_buffer_mask example: masked array + buffer around the no-data mask
        v = dense_lucaskanade(np.ma.masked_invalid(db), fd_kwargs={"buffer_mask": 10})
    else:
        v = dense_lucaskanade(db)
    return np.nan_to_num(extrapolate(np.nan_to_num(rain_in[-1]), v, 20))


class Scores:
    def __init__(self):
        self.c = np.zeros((len(THRESHOLDS), 20, 3))  # hits, misses, false alarms

    def add(self, pred: np.ndarray, truth: np.ndarray, valid: np.ndarray):
        for k, t in enumerate(THRESHOLDS):
            p, o = (pred >= t) & valid, (truth >= t) & valid
            self.c[k] += np.stack([(p & o).sum((1, 2)), (~p & o).sum((1, 2)), (p & ~o).sum((1, 2))], 1)

    def table(self) -> dict:
        h, m, f = self.c[..., 0], self.c[..., 1], self.c[..., 2]
        csi = h / np.maximum(h + m + f, 1)
        bias = (h + f) / np.maximum(h + m, 1)
        return {"csi": csi.round(4).tolist(), "bias": bias.round(3).tolist()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", help="radar_prep output root")
    p.add_argument("--task", default="CD1")
    p.add_argument("--events", type=int, default=80)
    p.add_argument("--weights", default="data/weights/nowcastnet.pt")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    out = Path(args.out).resolve()

    events = pick_events(out, args.task, args.events)
    print(f"{len(events)} events ({sum(e < '2021' for e in events)} from 2020 RAW)", flush=True)
    index = load_index(out)
    m512, m256 = model(512, args.weights, args.device), model(256, args.weights, args.device)
    names = ["NN cmax 1km", "NN ppi 1km", "NN hyb 1km", "NN cmax 2km", "NN hyb 2km",
             "persistence hyb", "LK hyb mask", "LK hyb no-mask", "LK ppi mask", "LK ppi no-mask"]
    scores = {n: Scores() for n in names}
    diag = {"ppi_nodata_in_crop": [], "cmax_over_ppi_mean_rain": [], "area16_cmax": [], "area16_ppi": []}
    t0 = time.time()
    for k, e in enumerate(events, 1):
        rain = load_event(out, args.task, e, index)
        truth = rain["hyb"][9:, CROP, CROP]
        valid = ~np.isnan(truth)
        seed = zlib.crc32(e.encode())
        both = ~np.isnan(rain["ppi"][:9]) & ~np.isnan(rain["cmax"][:9])
        wet = both & (rain["ppi"][:9] >= 1)
        diag["ppi_nodata_in_crop"].append(float(np.isnan(rain["ppi"][9:, CROP, CROP]).mean()))
        if wet.any():
            diag["cmax_over_ppi_mean_rain"].append(float(rain["cmax"][:9][wet].mean() / rain["ppi"][:9][wet].mean()))
        diag["area16_cmax"].append(float((rain["cmax"][:9][both] >= 16).mean()))
        diag["area16_ppi"].append(float((rain["ppi"][:9][both] >= 16).mean()))
        preds = {
            "NN cmax 1km": nowcastnet(m512, rain["cmax"][:9], seed, args.device),
            "NN ppi 1km": nowcastnet(m512, rain["ppi"][:9], seed, args.device),
            "NN hyb 1km": nowcastnet(m512, rain["hyb"][:9], seed, args.device),
            "NN cmax 2km": nowcastnet(m256, rain["cmax"][:9], seed, args.device, pool=2),
            "NN hyb 2km": nowcastnet(m256, rain["hyb"][:9], seed, args.device, pool=2),
            "persistence hyb": np.repeat(np.nan_to_num(rain["hyb"][8:9]), 20, axis=0),
            "LK hyb mask": lucas_kanade(rain["hyb"][:9], masked=True),
            "LK hyb no-mask": lucas_kanade(rain["hyb"][:9], masked=False),
            "LK ppi mask": lucas_kanade(rain["ppi"][:9], masked=True),
            "LK ppi no-mask": lucas_kanade(rain["ppi"][:9], masked=False),
        }
        for n, pr in preds.items():
            scores[n].add(pr[:, CROP, CROP], truth, valid)
        if k % 10 == 0 or k == len(events):
            print(f"  {k}/{len(events)}  {(time.time() - t0) / k:.1f} s/event", flush=True)

    result = {"events": events, "diag": {k: float(np.mean(v)) for k, v in diag.items()},
              "scores": {n: s.table() for n, s in scores.items()}}
    (out / "ablation_preproc.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result["diag"], indent=1))
    for k, t in enumerate(THRESHOLDS):
        print(f"\nCSI >= {t:g} mm/h at 10/30/60/120 min   | bias at 60 min")
        for n in names:
            c, b = result["scores"][n]["csi"][k], result["scores"][n]["bias"][k]
            print(f"  {n:16s} " + "  ".join(f"{c[i]:.3f}" for i in LEADS) + f"   | {b[5]:.2f}")


if __name__ == "__main__":
    main()

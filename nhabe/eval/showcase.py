"""Showcase set and thesis figures (SPEC §4): 30 fixed validation cases, their forecasts, and two figures.

    python -m nhabe.eval.showcase select <data_root>                 # -> meta/showcase/val.json
    python -m nhabe.eval.showcase export configs/eval/<model>.toml   # -> predictions/<model>/<case>.npz
    python -m nhabe.eval.showcase figures <model> [<model> ...]      # -> runs/showcase/*.png

Selection (validation only; the test showcase is made after the freeze, D-31): the 20 cases with the largest mean
echo ≥ 35 dBZ over their 20 target frames (index cov35), then 10 random cases (seed 0), never two cases that share a
frame (starts ≥ 290 min apart), so one storm cannot fill the set.
Stored forecasts keep at most `keep_members` members plus the probability-matched mean on the scoring mask
(nhabe.eval.ensemble.pmm), as uint16 tenths of mm/h, to bound the disk use (~30 cases × models).
Figures: forecast maps of every model next to the observation at +10/+30/+60/+120/+180 min (one sequential blue
ramp on fixed rain classes), and the forecast/observed RAPSD ratio (nhabe.eval.spectral.rapsd_pair, the same
window and taper as metrics.json) averaged over the showcase cases.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from nhabe.data.catalog import N_IN, EventWindow, read_index
from nhabe.data.codec import decode_pred, encode_pred
from nhabe.data.splits import INDEP_GAP, load_split

N_TOP, N_RANDOM = 20, 10
LEADS = (1, 3, 6, 12, 18)  # +10/+30/+60/+120/+180 min (index = lead - 1)
RAIN_LEVELS = (0.1, 1, 2, 5, 10, 20, 30, 50, 200)  # mm/h class edges; the last class is open
BLUES = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#104281", "#0d366b")
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
SURFACE, NO_DATA, INK, MUTED = "#fcfcfb", "#e4e3df", "#1f1f1e", "#6b6a66"


def case_score(index: dict, event_id: str) -> float:
    slots = EventWindow.from_id(event_id).slots[N_IN:]
    return float(np.mean([float(index[s]["cov35"]) for s in slots]))


def _apart(e: str, chosen: Sequence[str]) -> bool:
    t = EventWindow.from_id(e).start
    return all(abs(t - EventWindow.from_id(c).start) >= INDEP_GAP for c in chosen)


def select(case_ids: Sequence[str], scores: dict[str, float], n_top: int = N_TOP, n_random: int = N_RANDOM,
           seed: int = 0) -> dict[str, list[str]]:
    top: list[str] = []
    for e in sorted(case_ids, key=lambda c: (-scores[c], c)):
        if len(top) == n_top:
            break
        if _apart(e, top):
            top.append(e)
    rest = [e for e in sorted(case_ids) if e not in top]
    rng = np.random.default_rng(seed)
    rand: list[str] = []
    for i in rng.permutation(len(rest)):
        if len(rand) == n_random:
            break
        if _apart(rest[i], top + rand):
            rand.append(rest[i])
    return {"top": top, "random": sorted(rand)}


def save_forecast(path: Path, members: np.ndarray, pmm_field: np.ndarray, keep_members: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, members=encode_pred(members[:keep_members]), pmm=encode_pred(pmm_field),
                        scale=np.float32(0.1), offset=np.float32(0.0), n_members=np.int32(members.shape[0]))


def load_forecast(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {"members": decode_pred(z["members"]), "pmm": decode_pred(z["pmm"]), "n_members": int(z["n_members"])}


def export(cfg: dict, cases: Sequence[str], out_root: Path, *, keep_members: int = 2) -> list[Path]:
    from nhabe.__main__ import DEFAULT_ROOT, MODELS
    from nhabe.data.masks import MaskConfig, load_clutter
    from nhabe.data.reader import EventReader
    from nhabe.eval.ensemble import pmm
    from nhabe.forecasters.base import case_seed
    from nhabe.paths import REPO

    root = Path(cfg.get("root", DEFAULT_ROOT)).expanduser()
    reader = EventReader(root, clutter=load_clutter(REPO / "meta" / "clutter"), mask_cfg=MaskConfig())
    f = MODELS[cfg["model"]](cfg)
    name = cfg.get("name", f.name)
    paths = []
    for e in cases:
        ev = reader.load(e)
        members = f.predict(ev.x, event_id=e, seed=case_seed(e))
        p = out_root / name / f"{e}.npz"
        save_forecast(p, members, pmm(members, ev.eval_mask), keep_members)
        paths.append(p)
    return paths


def _rain_style():
    from matplotlib.colors import BoundaryNorm, ListedColormap

    cmap = ListedColormap(list(BLUES))
    cmap.set_under(SURFACE)
    cmap.set_bad(NO_DATA)
    return cmap, BoundaryNorm(RAIN_LEVELS, cmap.N)


def case_figure(obs: np.ndarray, forecasts: dict[str, np.ndarray], out: Path, title: str) -> None:
    """obs (20, H, W) mm/h with NaN = no data; forecasts: model -> (20, H, W) PMM. Rows = observation + models."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cmap, norm = _rain_style()
    rows = [("observed", obs)] + list(forecasts.items())
    fig, axes = plt.subplots(len(rows), len(LEADS), figsize=(2.2 * len(LEADS), 2.2 * len(rows)), squeeze=False,
                             facecolor=SURFACE)
    for r, (name, field) in enumerate(rows):
        for c, lead in enumerate(LEADS):
            ax = axes[r, c]
            ax.imshow(np.where(np.isnan(obs[lead - 1]), np.nan, field[lead - 1]), cmap=cmap, norm=norm,
                      interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(NO_DATA)
            if r == 0:
                ax.set_title(f"+{10 * lead} min", color=INK, fontsize=9)
            if c == 0:
                ax.set_ylabel(name, color=INK, fontsize=9)
    cb = fig.colorbar(axes[0, 0].images[0], ax=axes, shrink=0.6, extend="min", ticks=RAIN_LEVELS[:-1])
    cb.set_label("rain rate (mm/h)", color=MUTED)
    fig.suptitle(title, color=INK, fontsize=10)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, facecolor=SURFACE)
    plt.close(fig)


def rapsd_spectra(obs: np.ndarray, field: np.ndarray, valid: np.ndarray,
                  leads: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """(forecast, observed) power, each (len(leads), side/2), for one case. Sum them over cases and divide the sums:
    a mean of per-case ratios is dominated by cases whose observed rain vanishes (ratios of 1e5)."""
    from nhabe.eval.spectral import rapsd_pair

    pairs = [rapsd_pair(field[lead - 1], obs[lead - 1], valid[lead - 1]) for lead in leads]
    return np.asarray([p for p, _ in pairs]), np.asarray([o for _, o in pairs])


def rapsd_figure(ratios: dict[str, np.ndarray], leads: Sequence[int], out: Path, side: int) -> None:
    """ratios: model -> (len(leads), side/2) ratio of summed spectra; one panel per lead, one line per model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(ratios) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} models per RAPSD figure; facet the rest")
    k = np.arange(1, side // 2)
    wavelength = side / k  # km on the 1 km grid
    fig, axes = plt.subplots(1, len(leads), figsize=(3.2 * len(leads), 3.0), sharey=True, facecolor=SURFACE)
    for ax, (j, lead) in zip(np.atleast_1d(axes), enumerate(leads), strict=True):
        ax.axhline(1.0, color=MUTED, lw=1, ls="--")
        for color, (name, r) in zip(SERIES, ratios.items(), strict=False):
            ax.plot(wavelength, r[j, 1:], color=color, lw=2, label=name)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.invert_xaxis()
        ax.set_title(f"+{10 * lead} min", color=INK, fontsize=9)
        ax.set_xlabel("wavelength (km)", color=MUTED)
        ax.grid(True, which="major", color=NO_DATA, lw=0.5)
        ax.set_facecolor(SURFACE)
    np.atleast_1d(axes)[0].set_ylabel("forecast / observed power", color=MUTED)
    np.atleast_1d(axes)[-1].legend(frameon=False, fontsize=8)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=110, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    import tomlkit

    from nhabe.paths import REPO

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("root", type=Path)
    e = sub.add_parser("export")
    e.add_argument("config", type=Path)
    e.add_argument("--keep-members", type=int, default=2)
    g = sub.add_parser("figures")
    g.add_argument("models", nargs="+")
    g.add_argument("--root", type=Path, default=Path.home() / "nowcastnet-rewritten" / "data" / "nhabe")
    args = p.parse_args()
    manifest = REPO / "meta" / "splits" / "NHB_CD1_hyb.json"
    sel_path = REPO / "meta" / "showcase" / "val.json"
    if args.cmd == "select":
        ids = load_split(manifest, "val", root=args.root)
        index = read_index(args.root, "NHB_CD1_hyb")
        scores = {c: case_score(index, c) for c in ids}
        chosen = select(ids, scores)
        sel_path.parent.mkdir(parents=True, exist_ok=True)
        import hashlib

        sel_path.write_text(json.dumps({
            "split": "val", "rule": "20 largest mean cov35 over the 20 target frames + 10 random (seed 0); "
                                     "no two cases closer than 290 min",
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "cases": sorted(chosen["top"] + chosen["random"]), **chosen,
            "cov35_mean": {c: round(scores[c], 5) for c in chosen["top"] + chosen["random"]}}, indent=1) + "\n")
        print(f"{len(chosen['top'])} top + {len(chosen['random'])} random -> {sel_path}")
    elif args.cmd == "export":
        cfg = tomlkit.parse(args.config.read_text()).unwrap()
        if str(cfg.get("split", "val")).startswith("test"):
            raise SystemExit("the test showcase is made after the freeze (D-31)")
        cases = json.loads(sel_path.read_text())["cases"]
        paths = export(cfg, cases, REPO / "predictions", keep_members=args.keep_members)
        print(f"{len(paths)} cases, {sum(q.stat().st_size for q in paths) / 2**20:.1f} MB -> {paths[0].parent}")
    else:
        from nhabe.data.masks import MaskConfig, load_clutter
        from nhabe.data.reader import EventReader
        from nhabe.eval.spectral import RAPSD_LEADS, RAPSD_SIDE

        cases = json.loads(sel_path.read_text())["cases"]
        reader = EventReader(args.root, clutter=load_clutter(REPO / "meta" / "clutter"), mask_cfg=MaskConfig())
        pred_sum: dict[str, np.ndarray] = {}
        obs_sum: dict[str, np.ndarray] = {}
        for c in cases:
            ev = reader.load(c)
            fc = {m: load_forecast(REPO / "predictions" / m / f"{c}.npz")["pmm"] for m in args.models}
            t0 = EventWindow.from_id(c).issue_time
            case_figure(ev.y, fc, REPO / "runs" / "showcase" / f"{c}.png", f"case {c} (t0 {t0:%Y-%m-%d %H:%M} UTC)")
            for m, field in fc.items():
                p_, o_ = rapsd_spectra(ev.y, field, ev.eval_mask, RAPSD_LEADS)
                pred_sum[m], obs_sum[m] = pred_sum.get(m, 0) + p_, obs_sum.get(m, 0) + o_
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = {m: pred_sum[m] / obs_sum[m] for m in args.models}
        rapsd_figure(ratio, RAPSD_LEADS, REPO / "runs" / "showcase" / "rapsd_ratio.png", RAPSD_SIDE)
        print(f"{len(cases)} case figures + rapsd_ratio.png -> {REPO / 'runs' / 'showcase'}")


if __name__ == "__main__":
    main()

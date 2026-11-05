"""Exceedance probabilities recalibrated with the local climatology (D-61).

For each primary lead and threshold, logit p' = a·logit(p_head) + b·logit(q) + c, where p_head is the model's
exceedance head (B4) and q the climatological frequency of that threshold at the pixel and the local hour of the
valid time (nhabe.models.context.HourlyClimatology, train days only). The coefficients are fitted by logistic
regression on random scored pixels of val; the honest estimate is out-of-fold over 5 contiguous blocks of days, with
a block bootstrap over days for the change in Brier. On test the coefficients fitted on all of val are used.

    python -m nhabe.eval.probblend climatology --threshold 10         # meta/context/hourly_climatology_10.npz
    python -m nhabe.eval.probblend dump configs/eval/b4_val.toml      # runs/probblend/b4_dump.npz (GPU)
    python -m nhabe.eval.probblend fit runs/probblend/b4_dump.npz     # runs/probblend/b4_fit.json
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from nhabe.data.catalog import EventWindow
from nhabe.eval.bootstrap import bootstrap_ci
from nhabe.eval.protocol import PRIMARY_LEADS
from nhabe.models.context import CLIM_PATH, LOCAL, HourlyClimatology

THRESHOLDS = (5.0, 10.0, 20.0)
EPS = 1e-4


def clim_path(threshold: float) -> Path:
    """The 5 mm/h climatology is B4-ctx's file (D-50); other thresholds get their own file next to it."""
    return CLIM_PATH if threshold == 5.0 else CLIM_PATH.with_name(f"hourly_climatology_{threshold:g}.npz")


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_logistic(feats: np.ndarray, o: np.ndarray, iters: int = 30, ridge: float = 1e-6) -> np.ndarray:
    """Newton / IRLS maximum likelihood of P(o) = sigmoid(feats @ w); a tiny ridge keeps separable cases finite."""
    w = np.zeros(feats.shape[1])
    o = o.astype(np.float64)
    for _ in range(iters):
        p = sigmoid(feats @ w)
        grad = feats.T @ (p - o) + ridge * w
        hess = (feats * (p * (1 - p))[:, None]).T @ feats + ridge * np.eye(feats.shape[1])
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def day_folds(days: np.ndarray, k: int = 5) -> list[np.ndarray]:
    """k boolean masks over the samples: contiguous blocks of the sorted distinct days, each day in one block."""
    blocks = np.array_split(np.unique(days), k)
    return [np.isin(days, b) for b in blocks]


def valid_hour(event_id: str, lead: int) -> float:
    """Local hour (fractional) of the valid time of a lead (10-min steps after t0)."""
    t = EventWindow.from_id(event_id).issue_time + LOCAL + dt.timedelta(minutes=10 * lead)
    return t.hour + t.minute / 60


def dump(forecaster, reader, cases: Sequence[str], clims: Sequence[HourlyClimatology], *, n_px: int = 200,
         seed: int = 0, leads: Sequence[int] = PRIMARY_LEADS) -> dict[str, np.ndarray]:
    """Random scored pixels per case and lead: head probability p (n, K), climatology q (n, K), truth y (n),
    lead, and the bootstrap day of t0 (an ordinal)."""
    rng = np.random.default_rng(seed)
    out: dict[str, list] = {k: [] for k in ("p", "q", "y", "lead", "day")}
    for c in cases:
        ev = reader.load(c)
        forecaster.predict(ev.x, event_id=c, seed=0)
        probs = forecaster.exceedance_probs  # (K, 20, H, W)
        day = EventWindow.from_id(c).issue_time.date().toordinal()
        for lead in leads:
            idx = np.flatnonzero(ev.eval_mask[lead - 1])
            if idx.size == 0:
                continue
            pick = rng.choice(idx, size=min(n_px, idx.size), replace=False)
            hour = valid_hour(c, lead)
            out["p"].append(probs[:, lead - 1].reshape(len(probs), -1)[:, pick].T)
            out["q"].append(np.stack([cl.at_hour(hour).ravel()[pick] for cl in clims], axis=1))
            out["y"].append(ev.y[lead - 1].ravel()[pick])
            out["lead"].append(np.full(pick.size, lead))
            out["day"].append(np.full(pick.size, day))
    return {k: np.concatenate(v).astype(np.float32 if k in ("p", "q", "y") else np.int64) for k, v in out.items()}


def _brier_by_day(pred: np.ndarray, o: np.ndarray, day_idx: np.ndarray, lead_idx: np.ndarray, n_days: int,
                  n_leads: int) -> np.ndarray:
    """(n_days, n_leads, 2): sum of squared errors and count, the per-day totals the block bootstrap resamples."""
    a = np.zeros((n_days, n_leads, 2))
    np.add.at(a[..., 0], (day_idx, lead_idx), (pred - o) ** 2)
    np.add.at(a[..., 1], (day_idx, lead_idx), 1.0)
    return a


def _mean_brier(totals: np.ndarray) -> float:
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(np.nanmean(totals[..., 0] / totals[..., 1]))  # mean over leads, as the reports


def evaluate(d: Mapping[str, np.ndarray], thresholds: Sequence[float] = THRESHOLDS, *, k: int = 5,
             reps: int = 10000, block: int = 5, seed: int = 0) -> dict:
    """Out-of-fold Brier of the blend against the head and the climatology, per threshold; coefficients fitted
    on all samples (for test)."""
    leads = np.unique(d["lead"])
    days, day_idx = np.unique(d["day"], return_inverse=True)
    lead_idx = np.searchsorted(leads, d["lead"])
    folds = day_folds(d["day"], k)
    res: dict = {"n_samples": int(len(d["y"])), "n_days": int(len(days)), "leads": leads.tolist(), "folds": k,
                 "thresholds": {}}
    for ki, t in enumerate(thresholds):
        o = d["y"] >= t
        feats = np.column_stack([logit(d["p"][:, ki]), logit(d["q"][:, ki]), np.ones(len(o))])
        oof, coef = np.empty(len(o)), {}
        for lead in leads:
            at = d["lead"] == lead
            for f in folds:
                tr, te = at & ~f, at & f
                if te.any():
                    oof[te] = sigmoid(feats[te] @ fit_logistic(feats[tr], o[tr]))
            a, b, c = fit_logistic(feats[at], o[at])
            coef[str(int(lead))] = {"a_head": float(a), "b_clim": float(b), "c": float(c)}
        tot = {name: _brier_by_day(pred, o, day_idx, lead_idx, len(days), len(leads))
               for name, pred in (("head", d["p"][:, ki]), ("clim", d["q"][:, ki]), ("blend", oof))}
        base = _mean_brier(tot["head"].sum(0, keepdims=True))
        diff = bootstrap_ci(lambda x: np.nanmean(x[..., 0] / x[..., 1]), tot["blend"], tot["head"], block=block,
                            reps=reps, seed=seed)
        brier = {name: _mean_brier(v.sum(0, keepdims=True)) for name, v in tot.items()}
        res["thresholds"][f"{t:g}"] = {
            "brier_head": brier["head"], "brier_clim": brier["clim"], "brier_blend": brier["blend"],
            "bss_blend_vs_clim": 1 - brier["blend"] / brier["clim"],
            "bss_head_vs_clim": 1 - brier["head"] / brier["clim"],
            "rel_change": {key: float(diff[key]) / base for key in ("estimate", "low", "high")},
            "event_rate": float(o.mean()), "coef": coef}
    return res


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("climatology")
    c.add_argument("--threshold", type=float, required=True)
    c.add_argument("--every", type=int, default=2)
    dmp = sub.add_parser("dump")
    dmp.add_argument("config", type=Path)
    dmp.add_argument("--n-px", type=int, default=200)
    f = sub.add_parser("fit")
    f.add_argument("dump", type=Path)
    args = p.parse_args()

    from nhabe.paths import REPO, assert_writable

    if args.cmd == "climatology":
        from nhabe.models.context import build

        build(REPO / clim_path(args.threshold), args.every, threshold=args.threshold)
    elif args.cmd == "dump":
        import tomlkit

        from nhabe.__main__ import DEFAULT_ROOT, MODELS, cases_for
        from nhabe.data.masks import MaskConfig, load_clutter
        from nhabe.data.reader import EventReader

        cfg = tomlkit.parse(args.config.read_text()).unwrap()
        cases, _ = cases_for(cfg["split"], None, Path(cfg.get("root", DEFAULT_ROOT)).expanduser())
        reader = EventReader(Path(cfg.get("root", DEFAULT_ROOT)).expanduser(),
                             clutter=load_clutter(REPO / "meta" / "clutter"), mask_cfg=MaskConfig())
        clims = [HourlyClimatology.load(REPO / clim_path(t)) for t in THRESHOLDS]
        d = dump(MODELS[cfg["model"]](cfg), reader, cases, clims, n_px=args.n_px)
        out = assert_writable(REPO / "runs" / "probblend" / f"{cfg.get('name', Path(cfg['out']).parent.name)}_dump.npz")
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **d)
        print(f"{len(cases)} cases, {len(d['y'])} samples -> {out}")
    else:
        d = dict(np.load(args.dump))
        res = evaluate(d)
        out = assert_writable(args.dump.with_name(args.dump.name.replace("_dump.npz", "_fit.json")))
        out.write_text(json.dumps(res, indent=1) + "\n")
        for t, r in res["thresholds"].items():
            print(f">= {t} mm/h: Brier head {r['brier_head']:.5f}  clim {r['brier_clim']:.5f}  blend (out-of-fold) "
                  f"{r['brier_blend']:.5f}  change {100 * r['rel_change']['estimate']:+.1f} % "
                  f"[{100 * r['rel_change']['low']:+.1f}; {100 * r['rel_change']['high']:+.1f}]")
        print(f"-> {out}")


if __name__ == "__main__":
    main()

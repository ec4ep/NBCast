"""Milestone reports (TASKS M0-10, CONSTRAINTS C4): every number in docs/results comes from run directories.

A report spec (configs/report/<name>.toml) lists run directories written by `nhabe eval` and a reference model.
build_report reads metrics.json, meta.json, daily_counts.npz and (when present) daily_sums.npz, and returns a
JSON-able dict: per split, each run's P with a circular block bootstrap CI (D-40), P_QM, bias/FAR/POD at the primary
threshold, the CSI table, neighbourhood and accumulation scores, and the paired difference to the reference
(blocks 3, 5, 7 days). render_markdown turns that dict into text with fixed formatting, so check_results can
regenerate both files from the runs and diff them: a hand edit, or two swapped cells, shows up as a difference.

P_QM on val is in-sample (map fitted on the same cases, D-30); on test the map comes from the same model's val
run (`<run dir>/../val`). In the bootstrap the map stays fixed and only the days are resampled.
P_opt (D-64, nhabe.eval.popt): P when every lead uses the model's own CSI-optimal decision threshold, out of fold
over 5 contiguous blocks of days on val, fitted on the model's val run for test; reported with its frequency bias.
"""

from __future__ import annotations

import datetime as dt
import difflib
import json
import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .bootstrap import bootstrap_ci, lag1_autocorrelation, top_k_share
from .contingency import FALSE_ALARMS, HITS, MISSES, primary_endpoint, scores
from .popt import frequency_bias, opt_counts
from .protocol import (
    BOOTSTRAP_BLOCK_DAYS,
    BOOTSTRAP_REPS,
    BOOTSTRAP_SEED,
    BOOTSTRAP_SENSITIVITY_BLOCKS,
    PRIMARY_LEADS,
    PRIMARY_THRESHOLD,
    TABLE_LEADS,
    THRESHOLDS,
)
from .provenance import ProvenanceError, assert_pairable, frozen_matches_val
from .qm import PRED, fit_quantile_map, mapped_contingency
from .spatial import ACCUM_THRESHOLDS_MM, FSS_SCALES, POOL_KERNELS, fss_from_sums
from .spectral import RAPSD_LEADS

K10 = THRESHOLDS.index(PRIMARY_THRESHOLD)
LEADS = [lead - 1 for lead in PRIMARY_LEADS]  # 0-based indices of the primary leads
BLOCKS = tuple(sorted({BOOTSTRAP_BLOCK_DAYS, *BOOTSTRAP_SENSITIVITY_BLOCKS}))
WAVELENGTHS_KM = (4, 8, 16, 32, 64)  # RAPSD ratio reported at these scales (1 km pixels)
SPEED_KEYS = ("device", "n_params", "vram_peak_gb", "n_members", "s_per_forecast_median", "s_per_member_median")


class Run:
    """One `nhabe eval` output directory."""

    def __init__(self, path: Path, shown: str | None = None):
        self.path = Path(path)
        self.shown = shown or str(path)  # as written in the spec: the report must not depend on the checkout
        self.metrics = json.loads((self.path / "metrics.json").read_text())
        self.meta = json.loads((self.path / "meta.json").read_text())
        counts = np.load(self.path / "daily_counts.npz")
        self.counts = counts["counts"]
        self.days = [dt.date.fromisoformat(str(d)) for d in counts["days"]]
        sums = self.path / "daily_sums.npz"
        self.sums = dict(np.load(sums)) if sums.exists() else None
        ens = self.path / "daily_ensemble_sums.npz"
        self.ens = dict(np.load(ens)) if ens.exists() else None  # *_indep: CRPS (all), rank/spread (ensembles)
        grouped = self.path / "daily_counts_by_group.npz"  # life-cycle stages (D-39)
        self.groups = ({k: v for k, v in np.load(grouped).items() if k != "days"} if grouped.exists() else None)
        speed = self.path.parent / "speed.json"  # S8, one per model (nhabe.eval.speed)
        self.speed = json.loads(speed.read_text()) if speed.exists() else None
        self.model, self.split = self.meta["model"], self.meta["split"]


def _float(x) -> float | None:
    x = float(x)
    return None if math.isnan(x) else x


def _ci(result: Mapping) -> dict:
    return {k: (_float(v) if k != "n_nan" else int(v)) for k, v in result.items()}


def _mean_primary(a: np.ndarray) -> float | None:
    """Mean over the primary leads of a per-lead array; None when any of them is undefined."""
    return _float(np.mean(a[LEADS]))


def _qm_counts(run: Run, fit: Run | None) -> np.ndarray | None:
    """int64 (days, leads, 4): H, M, F, R at the primary threshold after quantile mapping, per day; None when
    the histograms are missing. The map is fitted once on `fit` and stays fixed in the bootstrap, and the counts
    are linear in the histograms, so mapping day by day and resampling the counts is exact (and ~300x smaller
    than resampling the histograms)."""
    if run.sums is None or fit is None or fit.sums is None:
        return None
    qmap = fit_quantile_map(fit.sums["qm_hist"].sum(axis=0), fit.split)
    hist, events = run.sums["qm_hist"], run.sums["qm_events"]
    return np.stack([mapped_contingency(qmap, hist[d, :, PRED], events[d]) for d in range(hist.shape[0])])


def _p_mapped(total: np.ndarray) -> float:
    """P from (leads, 4) mapped counts."""
    h, m, f = (total[:, i].astype(np.float64) for i in (HITS, MISSES, FALSE_ALARMS))
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(np.mean((h / (h + m + f))[LEADS]))


def _opt(run: Run, fit: Run | None) -> tuple[np.ndarray, np.ndarray] | None:
    """(days, leads, 4) counts under the per-lead CSI-optimal thresholds and the thresholds (rows, leads) in mm/h
    (D-64): out of fold on val, from the model's val run (`fit`, as for P_QM) on test; None without histograms."""
    if run.sums is None:
        return None
    hist, events = run.sums["qm_hist"][:, :, PRED], run.sums["qm_events"]
    if run.split.startswith("val"):
        return opt_counts(hist, events, order=np.argsort(np.array(run.days)))
    if fit is None or fit.sums is None:
        return None
    return opt_counts(hist, events, fit=(fit.sums["qm_hist"].sum(axis=0)[:, PRED], fit.sums["qm_events"].sum(axis=0)))


def _frozen_same_model(run: Run, fit: Run, repo: Path | None = None) -> bool:
    """A frozen test run and its val run differ in model_id only because the frozen config pins the checkpoint(s);
    same model when both ids are reproduced from configs/eval/<name>_val.toml and configs/eval/test/<name>_<split>.toml
    with the pinned sha256s (nhabe.eval.provenance.frozen_matches_val)."""
    import tomlkit

    from nhabe.paths import REPO

    repo = repo or REPO
    name = run.path.parent.name
    test_cfg = repo / "configs" / "eval" / "test" / f"{name}_{run.split}.toml"
    val_cfg = repo / "configs" / "eval" / f"{name}_{fit.split}.toml"
    if not (test_cfg.exists() and val_cfg.exists()):
        return False
    return frozen_matches_val(tomlkit.parse(test_cfg.read_text()).unwrap(), tomlkit.parse(val_cfg.read_text()).unwrap(),
                              run.meta.get("model_id", ""), fit.meta.get("model_id"))


def _qm_fit_run(run: Run) -> Run | None:
    if run.split.startswith("val"):
        return run
    val = run.path.parent / "val"
    if not (val / "metrics.json").exists():
        return None
    fit = Run(val)
    # D-30: the map must come from this model's full val run, scored with the same masks and manifest
    keys = ("model", "model_id", "split_manifest", "clutter", "eval_config")
    wrong = [k for k in keys if fit.meta.get(k) != run.meta.get(k)]
    if wrong == ["model_id"] and _frozen_same_model(run, fit):
        wrong = []
    if fit.meta.get("limit"):
        wrong.append(f"limit={fit.meta['limit']}")
    if wrong:
        raise ProvenanceError(f"{run.model} {run.split}: {val} cannot fit its quantile map ({', '.join(wrong)})")
    return fit


def daily_p(counts: np.ndarray) -> np.ndarray:
    """P of each day alone (NaN on days without an event at the primary threshold)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        csi = scores(counts)["csi"][:, :, K10]
        return np.where(np.isnan(csi[:, LEADS]).any(axis=1), np.nan, csi[:, LEADS].mean(axis=1))


def _crps(total: np.ndarray) -> float:
    """Mean fair CRPS over the primary leads from summed (leads, 2) = [sum, pixels]."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(np.mean((total[:, 0] / total[:, 1])[LEADS]))


def _ensemble_row(run: Run, reps: int, seed: int) -> dict:
    out = {"n_members": run.metrics["ensemble"]["n_members"],
           "crps_fair": _ci(bootstrap_ci(_crps, run.ens["crps_fair"], reps=reps, seed=seed))}
    if "rank_hist" in run.ens:
        ens = run.metrics["ensemble"]
        rank = run.ens["rank_hist"].sum(axis=0)[LEADS].sum(axis=0).astype(np.float64)
        csi = np.array(ens["member_mean_csi"], dtype=float)[:, THRESHOLDS.index(PRIMARY_THRESHOLD)]
        out |= {"spread_skill": _mean_primary(np.array(ens["spread_skill"], dtype=float)),
                "rank_hist": [float(v) for v in rank / rank.sum()],
                "member_mean_P": _mean_primary(csi)}
    return out


def _spectra(psd: np.ndarray) -> dict:
    """{lead: {wavelength km: forecast/observed power}} from summed (RAPSD leads, 2, k) spectra."""
    side = 2 * psd.shape[-1]
    out = {}
    for j, lead in enumerate(RAPSD_LEADS):
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = psd[j, 0] / psd[j, 1]
        out[str(lead)] = {str(w): _float(ratio[side // w]) for w in WAVELENGTHS_KM if 1 <= side // w < psd.shape[-1]}
    return out


def _group_counts(run: Run, combine: Mapping[str, list[str]]) -> dict[str, np.ndarray]:
    """Daily counts per group, plus the combined groups of the spec (e.g. initiation+growth, D-39). A part with no
    case in this split is absent from run.groups and skipped; a combination with no part present is left out."""
    out = dict(run.groups)
    for name, parts in combine.items():
        present = [run.groups[g] for g in parts if g in run.groups]
        if present:
            out[name] = sum(present)
    return out


def _group_rows(run: Run, spec: Mapping, reps: int, seed: int) -> dict | None:
    if run.groups is None:
        return None
    combine, exploratory = spec.get("combine", {}), set(spec.get("exploratory", []))
    n = {g: v["n_cases"] for g, v in run.metrics["by_group"].items()}
    for name, parts in combine.items():
        n[name] = sum(n.get(g, 0) for g in parts)
    return {g: {"n_cases": n[g], "exploratory": g in exploratory,
                "P": _ci(bootstrap_ci(primary_endpoint, daily, reps=reps, seed=seed))}
            for g, daily in _group_counts(run, combine).items()}


def summarize(run: Run, reps: int, seed: int) -> dict:
    total = run.counts.sum(axis=0)
    sc = scores(total)
    row: dict = {
        "model": run.model, "split": run.split, "n_cases": run.metrics["n_cases"], "path": run.shown,
        "deployed": run.meta.get("deployed"),
        "P": _ci(bootstrap_ci(primary_endpoint, run.counts, reps=reps, seed=seed)),
        "bias10": _mean_primary(sc["bias"][:, K10]), "far10": _mean_primary(sc["far"][:, K10]),
        "pod10": _mean_primary(sc["pod"][:, K10]),
        "csi_table": [[_float(sc["csi"][lead - 1, k]) for lead in TABLE_LEADS] for k in range(len(THRESHOLDS))],
        "csi_leads": [[_float(v) for v in sc["csi"][:, k]] for k in range(len(THRESHOLDS))],  # every lead (figures)
        "top5_share": _float(top_k_share(run.counts)),
        "lag1_daily_P": _float(lag1_autocorrelation(daily_p(run.counts), run.days)),
        "P_QM": None,
        "P_opt": None,
    }
    fit = _qm_fit_run(run)
    qm = _qm_counts(run, fit)
    if qm is not None:
        row["P_QM"] = _ci(bootstrap_ci(_p_mapped, qm, reps=reps, seed=seed))
        row["P_QM"]["in_sample"] = run.split.startswith("val")
    opt = _opt(run, fit)
    if opt is not None:
        counts, taus = opt
        row["P_opt"] = _ci(bootstrap_ci(_p_mapped, counts, reps=reps, seed=seed))
        row["P_opt"]["out_of_fold"] = run.split.startswith("val")
        row["bias_opt"] = _mean_primary(frequency_bias(counts.sum(axis=0)))
        row["tau_opt_mm_h"] = [_float(np.median(taus[:, lead - 1])) for lead in TABLE_LEADS]
    if run.sums is not None:
        s = run.sums
        with np.errstate(invalid="ignore", divide="ignore"):
            row["pooled10"] = {str(k): _mean_primary(scores(s[f"pooled{k}"].sum(axis=0))["csi"][:, K10])
                               for k in POOL_KERNELS}
            fss = fss_from_sums(s["fss"].sum(axis=0))[:, K10]  # (leads, scales)
            row["fss10"] = {str(sc_): _mean_primary(fss[:, j]) for j, sc_ in enumerate(FSS_SCALES)}
            accum = scores(s["accum"].sum(axis=0))["csi"]  # (hours, thresholds)
            row["accum_csi"] = [[_float(v) for v in hour] for hour in accum]
            mae = s["accum_abs"].sum(axis=0)
            row["accum_mae_mm"] = [_float(v) for v in mae[:, 0] / mae[:, 1]]
        if "exc_brier" in s:
            brier = s["exc_brier"].sum(axis=0)  # (leads, K, 2)
            thr = run.metrics["full"]["exceedance"]["thresholds_mm_h"]
            row["brier"] = {f"{t:g}": _mean_primary(brier[:, k, 0] / brier[:, k, 1]) for k, t in enumerate(thr)}
            rel = s["exc_reliability"].sum(axis=0)[LEADS].sum(axis=0)  # (K, bins, 3) = n, sum p, events
            row["reliability"] = {f"{t:g}": [[_float(b[1] / b[0]), _float(b[2] / b[0]), int(b[0])] if b[0] else
                                              [None, None, 0] for b in rel[k]] for k, t in enumerate(thr)}
        if "rapsd" in s:
            row["rapsd_ratio"] = _spectra(s["rapsd"].sum(axis=0))
        if "rapsd_member1" in s:
            row["rapsd_member1_ratio"] = _spectra(s["rapsd_member1"].sum(axis=0))
    if run.ens is not None:
        row["ensemble"] = _ensemble_row(run, reps, seed)
    row["speed"] = {k: run.speed.get(k) for k in SPEED_KEYS} if run.speed else None
    row["degenerate_cases"] = len(run.meta.get("degenerate_cases", []))
    return row


def _compare_groups(run: Run, ref: Run, spec: Mapping, reps: int, seed: int) -> dict | None:
    if run.groups is None or ref.groups is None:
        return None
    if run.meta.get("groups") != ref.meta.get("groups"):
        raise ProvenanceError(f"groups: {run.model} and {ref.model} use different case -> group assignments")
    a, b = _group_counts(run, spec.get("combine", {})), _group_counts(ref, spec.get("combine", {}))
    return {g: _ci(bootstrap_ci(primary_endpoint, a[g], b[g], reps=reps, seed=seed)) for g in a}


def compare(run: Run, ref: Run, reps: int, seed: int) -> dict:
    """Paired run - reference on P (blocks 3, 5, 7) and P_QM (block 5), refused unless pairable (C13)."""
    assert_pairable(run.meta, ref.meta)
    out: dict = {"P": {str(b): _ci(bootstrap_ci(primary_endpoint, run.counts, ref.counts, block=b, reps=reps,
                                                seed=seed)) for b in BLOCKS}}
    out["lag1_daily_diff"] = _float(lag1_autocorrelation(daily_p(run.counts) - daily_p(ref.counts), run.days))
    fa, fb = _qm_fit_run(run), _qm_fit_run(ref)
    qa, qb = _qm_counts(run, fa), _qm_counts(ref, fb)
    if qa is not None and qb is not None:
        out["P_QM"] = _ci(bootstrap_ci(_p_mapped, qa, qb, reps=reps, seed=seed))
    oa, ob = _opt(run, fa), _opt(ref, fb)
    if oa is not None and ob is not None:  # D-64: each model at its own CSI-optimal thresholds
        out["P_opt"] = _ci(bootstrap_ci(_p_mapped, oa[0], ob[0], reps=reps, seed=seed))
    if run.ens is not None and ref.ens is not None:  # D-32: an ensemble pairs with a deterministic model on CRPS
        out["crps_fair"] = _ci(bootstrap_ci(_crps, run.ens["crps_fair"], ref.ens["crps_fair"], reps=reps, seed=seed))
    return out


def build_report(spec: Mapping, root: Path | None = None) -> dict:
    """Relative run paths in the spec are taken from `root` (default: the current directory)."""
    reps, seed = int(spec.get("reps", BOOTSTRAP_REPS)), int(spec.get("seed", BOOTSTRAP_SEED))
    runs = [Run((root or Path.cwd()) / p, shown=str(p)) for p in spec["runs"]]
    for a, b in spec.get("pairs", []):  # a pair is compared in every split that has both runs, and must have one
        if not any(r.model == a for r in runs if any(o.model == b and o.split == r.split for o in runs)):
            raise KeyError(f"pair {a} - {b}: no split of the report has both runs")
    report: dict = {"name": spec["name"], "title": spec.get("title", spec["name"]), "reference": spec["reference"],
                    "bootstrap": {"reps": reps, "seed": seed, "block_days": BOOTSTRAP_BLOCK_DAYS},
                    "thresholds_mm_h": list(THRESHOLDS), "table_leads": list(TABLE_LEADS), "splits": {}}
    for split in sorted({r.split for r in runs}):
        group = [r for r in runs if r.split == split]
        names = [r.model for r in group]
        if len(set(names)) != len(names):
            raise ValueError(f"split {split}: a model appears twice: {names}")
        part = {"runs": {r.model: summarize(r, reps, seed) | {"by_group": _group_rows(r, spec, reps, seed)}
                         for r in group}, "vs_reference": {}}
        ref = next((r for r in group if r.model == spec["reference"]), None)
        if ref is not None:
            part["vs_reference"] = {r.model: compare(r, ref, reps, seed)
                                    | {"by_group": _compare_groups(r, ref, spec, reps, seed)}
                                    for r in group if r is not ref}
        by_name = {r.model: r for r in group}
        part["pairs"] = {}
        for a, b in spec.get("pairs", []):  # ablation steps: each row against the row it adds to
            if a not in by_name or b not in by_name:
                continue  # e.g. a sensitivity run scored on val_indep only (M0-13)
            part["pairs"][f"{a} - {b}"] = compare(by_name[a], by_name[b], reps, seed) \
                | {"by_group": _compare_groups(by_name[a], by_name[b], spec, reps, seed)}
        report["splits"][split] = part
    if spec.get("data"):  # M0: the data artefacts the baselines were scored with (clutter map, monthly report)
        report["data"] = {k: json.loads(((root or Path.cwd()) / v).read_text()) for k, v in spec["data"].items()}
    return report


def _f(x: float | None, nd: int = 3) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


def _ci_text(c: Mapping | None) -> str:
    if c is None:
        return "—"
    return f"{_f(c['estimate'])} [{_f(c['low'])}, {_f(c['high'])}]"


def _extra_sections(rows: Mapping[str, Mapping]) -> list[str]:
    """Ensemble, exceedance, spectra, speed and degenerate-case tables, each only when some run has the numbers."""
    out: list[str] = []
    ens = {n: r["ensemble"] for n, r in rows.items() if r.get("ensemble")}
    if ens:
        out += [f"Ensemble (D-32), leads {PRIMARY_LEADS[0]}–{PRIMARY_LEADS[-1]}; a one-member model's CRPS is its MAE:",
                "", "| model | members | CRPS (mm/h) [95% CI] | spread/skill | rank histogram, outer bins | "
                "member-mean P |", "|---|---|---|---|---|---|"]
        for name, e in ens.items():
            rank = e.get("rank_hist")
            outer = f"{rank[0]:.3f} / {rank[-1]:.3f} (uniform {1 / len(rank):.3f})" if rank else "—"
            out.append(f"| {name} | {e['n_members']} | {_ci_text(e['crps_fair'])} | {_f(e.get('spread_skill'))} | "
                       f"{outer} | {_f(e.get('member_mean_P'))} |")
        out.append("")
    exc = {n: r["brier"] for n, r in rows.items() if r.get("brier")}
    if exc:
        thr = list(next(iter(exc.values())))
        out += [f"Exceedance probabilities (D-34): Brier score, leads {PRIMARY_LEADS[0]}–{PRIMARY_LEADS[-1]}:", "",
                "| model | " + " | ".join(f"P(≥{t})" for t in thr) + " |", "|---|" + "---|" * len(thr)]
        out += [f"| {n} | " + " | ".join(_f(b.get(t)) for t in thr) + " |" for n, b in exc.items()]
        out.append("")
    spec = {n: r["rapsd_ratio"] for n, r in rows.items() if r.get("rapsd_ratio")}
    spec |= {f"{n} (member 1)": r["rapsd_member1_ratio"] for n, r in rows.items() if r.get("rapsd_member1_ratio")}
    if spec:
        out += ["Spectra: forecast / observed power (RAPSD, central 256 km) by wavelength; < 1 = too smooth:", "",
                "| model | lead | " + " | ".join(f"{w} km" for w in WAVELENGTHS_KM) + " |",
                "|---|---|" + "---|" * len(WAVELENGTHS_KM)]
        for n, by_lead in spec.items():
            for lead, ratios in by_lead.items():
                out.append(f"| {n} | +{int(lead) * 10} min | "
                           + " | ".join(_f(ratios.get(str(w)), 2) for w in WAVELENGTHS_KM) + " |")
        out.append("")
    speed = {n: r["speed"] for n, r in rows.items() if r.get("speed")}
    if speed:
        out += ["Speed (S8, batch 1, 512², median of 50 after 5 warm-ups):", "",
                "| model | device | parameters (M) | peak VRAM (GB) | s / forecast | s / member |",
                "|---|---|---|---|---|---|"]
        for n, sp in speed.items():
            params = None if sp.get("n_params") is None else sp["n_params"] / 1e6
            out.append(f"| {n} | {sp.get('device') or '—'} | {_f(params, 2)} | {_f(sp.get('vram_peak_gb'), 2)} | "
                       f"{_f(sp.get('s_per_forecast_median'))} | {_f(sp.get('s_per_member_median'))} |")
        out.append("")
    degenerate = {n: r["degenerate_cases"] for n, r in rows.items() if r.get("degenerate_cases")}
    if degenerate:
        out += ["Cases where the adapter fell back to a zero forecast: "
                + ", ".join(f"{n} {k}" for n, k in degenerate.items()) + ".", ""]
    return out


def _group_section(rows: Mapping, diffs: Mapping, reference: str) -> list[str]:
    grouped = {n: r["by_group"] for n, r in rows.items() if r.get("by_group")}
    if not grouped:
        return []
    names = list(next(iter(grouped.values())))
    first = next(iter(grouped.values()))
    heads = [f"{g} (exploratory)" if first[g]["exploratory"] else g for g in names]
    out = ["By group (life-cycle stage, D-39): P [95% CI] (cases); an exploratory group is reported, not concluded on:",
           "", "| model | " + " | ".join(heads) + " |", "|---|" + "---|" * len(names)]
    out += [f"| {n} | " + " | ".join(f"{_ci_text(by[g]['P'])} ({by[g]['n_cases']})" for g in names) + " |"
            for n, by in grouped.items()]
    paired = {n: d["by_group"] for n, d in diffs.items() if d.get("by_group")}
    if paired:
        out += ["", f"ΔP by group, run − `{reference}`:", "", "| model | " + " | ".join(names) + " |",
                "|---|" + "---|" * len(names)]
        out += [f"| {n} | " + " | ".join(_ci_text(d[g]) for g in names) + " |" for n, d in paired.items()]
    return out + [""]


def _data_section(data: Mapping) -> list[str]:
    """Clutter map (meta/clutter/clutter.json) and monthly reflectivity report (meta/monthly/<stream>.json)."""
    out = ["## Data", ""]
    c = data.get("clutter")
    if c:
        d = c["diagnostic_dry_val"]
        out += [f"Clutter map (D-33): {c['n_pixels']} pixels masked in every frame, from the {c['frames']}. Rule: echo "
                f"≥ {c['echo_dbz']:g} dBZ in ≥ {c['min_freq']:g} of the frames and ≥ {c['ratio']:g}× the median "
                f"frequency within {c['window_km']} km, dBZ std ≤ {c['max_dbz_std']} ({c['max_dbz_std_rule']}); "
                f"{c['n_candidates']} candidates before the std rule. Check on dry val frame pairs ({d['pairs']}): "
                f"{d['hits_total']} pixel hits ≥ {d['threshold_mm_h']:g} mm/h, {d['hits_outside_clutter']} outside "
                f"the map; pixels hit in ≥ 5 % of the pairs: {d['pixels_hit_ge_5pct_inside']} inside, "
                f"{d['pixels_hit_ge_5pct_outside']} outside. Map sha256 `{c['clutter_png_sha256'][:12]}`.", ""]
    m = data.get("monthly")
    if m:
        flags = m["flags"]["months"]
        out += [f"Monthly reflectivity ({m['stream']}; rainy frame = cov20 ≥ {m['rainy_cov20']:g}; {m['note']}). "
                f"Flag rule: {m['flags']['rule']}; flagged: "
                + (", ".join(f"{k} ({v:.2f})" for k, v in flags.items()) or "none") + ".", "",
                "| month | frames | rainy share | max dBZ p50 / p99 | cov35/cov20 median | vs same month | flag |",
                "|---|---|---|---|---|---|---|"]
        for month, r in m["months"].items():
            out.append(f"| {month} | {r['frames']} | {_f(r['rainy_frac'], 2)} | "
                       f"{_f(r.get('max_dbz_p50'), 1)} / {_f(r.get('max_dbz_p99'), 1)} | "
                       f"{_f(r.get('cov35_over_cov20_median'))} | {_f(r.get('cov35_ratio_vs_same_month'), 2)} | "
                       f"{'⚑' if month in flags else ''} |")
        out.append("")
    return out


def render_markdown(report: Mapping) -> str:
    """Fixed-format text; the only source is the report dict (so it can be regenerated and diffed)."""
    b = report["bootstrap"]
    out = [f"# {report['title']}", "",
           f"Generated by `python -m nhabe report` from the run directories; do not edit by hand "
           f"(`python -m nhabe check-results` regenerates and diffs). CIs: 95 % circular block bootstrap over "
           f"calendar days, block {b['block_days']} days, {b['reps']} replicates, seed {b['seed']}. "
           f"P = mean CSI(≥{PRIMARY_THRESHOLD:g} mm/h) over leads {PRIMARY_LEADS[0]}–{PRIMARY_LEADS[-1]} "
           f"(+{PRIMARY_LEADS[0] * 10}…+{PRIMARY_LEADS[-1] * 10} min). P_QM on val is in-sample (D-30). "
           f"P_opt = P at each model's own per-lead CSI-optimal threshold, out of fold over 5 blocks of days on val, "
           f"from the model's val run on test; bias@opt is its frequency bias (D-64).", ""]
    for split, part in report["splits"].items():
        rows = part["runs"]
        out += [f"## {split}", "", "| model | cases | P [95% CI] | P_QM [95% CI] | P_opt [95% CI] | bias@opt | "
                "bias≥10 | FAR≥10 | POD≥10 | pooled16 | FSS9 | top-5 days | lag-1 |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, r in rows.items():
            out.append(f"| {name} | {r['n_cases']} | {_ci_text(r['P'])} | {_ci_text(r['P_QM'])} | "
                       f"{_ci_text(r.get('P_opt'))} | {_f(r.get('bias_opt'))} | {_f(r['bias10'])} | "
                       f"{_f(r['far10'])} | {_f(r['pod10'])} | {_f((r.get('pooled10') or {}).get('16'))} | "
                       f"{_f((r.get('fss10') or {}).get('9'))} | {_f(r['top5_share'])} | {_f(r['lag1_daily_P'])} |")
        out += ["", "CSI by threshold (rows, mm/h) and lead (columns, ×10 min):", ""]
        for name, r in rows.items():
            out += [f"**{name}**", "", "| ≥ | " + " | ".join(f"+{lead * 10}" for lead in report["table_leads"]) + " |",
                    "|---|" + "---|" * len(report["table_leads"])]
            out += [f"| {thr:g} | " + " | ".join(_f(v) for v in vals) + " |"
                    for thr, vals in zip(report["thresholds_mm_h"], r["csi_table"], strict=True)]
            out.append("")
        if any("accum_csi" in r for r in rows.values()):
            out += [f"1-hour totals: CSI at ≥{ACCUM_THRESHOLDS_MM[0]:g} / ≥{ACCUM_THRESHOLDS_MM[1]:g} mm and MAE "
                    "(mm) for hours 1, 2, 3:", "", "| model | hour 1 | hour 2 | hour 3 |", "|---|---|---|---|"]
            for name, r in rows.items():
                if "accum_csi" in r:
                    cells = [f"{_f(c[0])} / {_f(c[1])} · {_f(m, 2)}" for c, m in zip(r["accum_csi"], r["accum_mae_mm"],
                                                                                  strict=True)]
                    out.append(f"| {name} | " + " | ".join(cells) + " |")
            out.append("")
        if part["vs_reference"]:
            out += [f"Paired difference to `{report['reference']}` (run − reference):", "",
                    "| model | ΔP block 3 | ΔP block 5 | ΔP block 7 | ΔP_QM | ΔP_opt | ΔCRPS | lag-1 of daily ΔP |",
                    "|---|---|---|---|---|---|---|---|"]
            for name, c in part["vs_reference"].items():
                out.append(f"| {name} | {_ci_text(c['P']['3'])} | {_ci_text(c['P']['5'])} | {_ci_text(c['P']['7'])} | "
                           f"{_ci_text(c.get('P_QM'))} | {_ci_text(c.get('P_opt'))} | {_ci_text(c.get('crps_fair'))} | "
                           f"{_f(c['lag1_daily_diff'])} |")
            out.append("")
        if part.get("pairs"):
            out += ["Ablation steps (paired, run − the row it adds to):", "",
                    "| pair | ΔP block 5 | ΔP_QM | ΔP_opt | ΔCRPS |", "|---|---|---|---|---|"]
            out += [f"| {name} | {_ci_text(c['P']['5'])} | {_ci_text(c.get('P_QM'))} | {_ci_text(c.get('P_opt'))} | "
                    f"{_ci_text(c.get('crps_fair'))} |" for name, c in part["pairs"].items()]
            out.append("")
        out += _extra_sections(rows)
        out += _group_section(rows, part["vs_reference"], report["reference"])
        out += ["Provenance:", ""] + [f"- {name}: `{r['path']}`, code `{r['deployed']}`" for name, r in rows.items()]
        out.append("")
    if report.get("data"):
        out += _data_section(report["data"])
    return "\n".join(out)


def _dump(report: Mapping) -> str:
    return json.dumps(report, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def write_report(spec: Mapping, out_dir: Path, root: Path | None = None) -> tuple[Path, Path]:
    report = build_report(spec, root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md, js = out_dir / f"{spec['name']}.md", out_dir / f"{spec['name']}.json"
    md.write_text(render_markdown(report))
    js.write_text(_dump(report))
    return md, js


def check_results(spec: Mapping, md: Path, js: Path, root: Path | None = None) -> list[str]:
    """Differences between the files and a fresh regeneration from the runs (empty list = consistent)."""
    report = build_report(spec, root)
    problems = []
    for path, fresh in ((Path(md), render_markdown(report)), (Path(js), _dump(report))):
        old = path.read_text() if path.exists() else ""
        if old != fresh:
            diff = difflib.unified_diff(old.splitlines(), fresh.splitlines(), str(path), "regenerated",
                                        lineterm="", n=0)
            problems.append("\n".join(list(diff)[:40]))
    return problems

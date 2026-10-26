"""Milestone reports (TASKS M0-10, CONSTRAINTS C4): every number in docs/results comes from run directories.

A report spec (configs/report/<name>.toml) lists run directories written by `nhabe eval` and a reference model.
build_report reads metrics.json, meta.json, daily_counts.npz and (when present) daily_sums.npz, and returns a
JSON-able dict: per split, each run's P with a moving-block bootstrap CI, P_QM, bias/FAR/POD at the primary
threshold, the CSI table, neighbourhood and accumulation scores, and the paired difference to the reference
(blocks 3, 5, 7 days). render_markdown turns that dict into text with fixed formatting, so check_results can
regenerate both files from the runs and diff them: a hand edit, or two swapped cells, shows up as a difference.

P_QM on val is in-sample (map fitted on the same cases, D-30); on test the map comes from the same model's val
run (`<run dir>/../val`). In the bootstrap the map stays fixed and only the days are resampled.
"""

from __future__ import annotations

import difflib
import json
import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .bootstrap import bootstrap_ci, lag1_autocorrelation, top_k_share
from .contingency import FALSE_ALARMS, HITS, MISSES, primary_endpoint, scores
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
from .provenance import assert_pairable
from .qm import PRED, fit_quantile_map, mapped_contingency
from .spatial import ACCUM_THRESHOLDS_MM, FSS_SCALES, POOL_KERNELS, fss_from_sums

K10 = THRESHOLDS.index(PRIMARY_THRESHOLD)
LEADS = [lead - 1 for lead in PRIMARY_LEADS]  # 0-based indices of the primary leads
BLOCKS = tuple(sorted({BOOTSTRAP_BLOCK_DAYS, *BOOTSTRAP_SENSITIVITY_BLOCKS}))


class Run:
    """One `nhabe eval` output directory."""

    def __init__(self, path: Path, shown: str | None = None):
        self.path = Path(path)
        self.shown = shown or str(path)  # as written in the spec: the report must not depend on the checkout
        self.metrics = json.loads((self.path / "metrics.json").read_text())
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.counts = np.load(self.path / "daily_counts.npz")["counts"]
        sums = self.path / "daily_sums.npz"
        self.sums = dict(np.load(sums)) if sums.exists() else None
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


def _qm_fit_run(run: Run) -> Run | None:
    if run.split.startswith("val"):
        return run
    val = run.path.parent / "val"
    return Run(val) if (val / "metrics.json").exists() else None


def daily_p(counts: np.ndarray) -> np.ndarray:
    """P of each day alone (NaN on days without an event at the primary threshold)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        csi = scores(counts)["csi"][:, :, K10]
        return np.where(np.isnan(csi[:, LEADS]).any(axis=1), np.nan, csi[:, LEADS].mean(axis=1))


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
        "top5_share": _float(top_k_share(run.counts)),
        "lag1_daily_P": _float(lag1_autocorrelation(daily_p(run.counts))),
        "P_QM": None,
    }
    qm = _qm_counts(run, _qm_fit_run(run))
    if qm is not None:
        row["P_QM"] = _ci(bootstrap_ci(_p_mapped, qm, reps=reps, seed=seed))
        row["P_QM"]["in_sample"] = run.split.startswith("val")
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
    if "ensemble" in run.metrics:
        crps = np.array(run.metrics["ensemble"]["crps_fair"], dtype=float)
        row["crps_fair"] = _mean_primary(crps)
    return row


def compare(run: Run, ref: Run, reps: int, seed: int) -> dict:
    """Paired run - reference on P (blocks 3, 5, 7) and P_QM (block 5), refused unless pairable (C13)."""
    assert_pairable(run.meta, ref.meta)
    out: dict = {"P": {str(b): _ci(bootstrap_ci(primary_endpoint, run.counts, ref.counts, block=b, reps=reps,
                                                seed=seed)) for b in BLOCKS}}
    out["lag1_daily_diff"] = _float(lag1_autocorrelation(daily_p(run.counts) - daily_p(ref.counts)))
    qa, qb = _qm_counts(run, _qm_fit_run(run)), _qm_counts(ref, _qm_fit_run(ref))
    if qa is not None and qb is not None:
        out["P_QM"] = _ci(bootstrap_ci(_p_mapped, qa, qb, reps=reps, seed=seed))
    return out


def build_report(spec: Mapping, root: Path | None = None) -> dict:
    """Relative run paths in the spec are taken from `root` (default: the current directory)."""
    reps, seed = int(spec.get("reps", BOOTSTRAP_REPS)), int(spec.get("seed", BOOTSTRAP_SEED))
    runs = [Run((root or Path.cwd()) / p, shown=str(p)) for p in spec["runs"]]
    report: dict = {"name": spec["name"], "title": spec.get("title", spec["name"]), "reference": spec["reference"],
                    "bootstrap": {"reps": reps, "seed": seed, "block_days": BOOTSTRAP_BLOCK_DAYS},
                    "thresholds_mm_h": list(THRESHOLDS), "table_leads": list(TABLE_LEADS), "splits": {}}
    for split in sorted({r.split for r in runs}):
        group = [r for r in runs if r.split == split]
        names = [r.model for r in group]
        if len(set(names)) != len(names):
            raise ValueError(f"split {split}: a model appears twice: {names}")
        part = {"runs": {r.model: summarize(r, reps, seed) for r in group}, "vs_reference": {}}
        ref = next((r for r in group if r.model == spec["reference"]), None)
        if ref is not None:
            part["vs_reference"] = {r.model: compare(r, ref, reps, seed) for r in group if r is not ref}
        report["splits"][split] = part
    return report


def _f(x: float | None, nd: int = 3) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


def _ci_text(c: Mapping | None) -> str:
    if c is None:
        return "—"
    return f"{_f(c['estimate'])} [{_f(c['low'])}, {_f(c['high'])}]"


def render_markdown(report: Mapping) -> str:
    """Fixed-format text; the only source is the report dict (so it can be regenerated and diffed)."""
    b = report["bootstrap"]
    out = [f"# {report['title']}", "",
           f"Generated by `python -m nhabe report` from the run directories; do not edit by hand "
           f"(`python -m nhabe check-results` regenerates and diffs). CIs: 95 % moving-block bootstrap over "
           f"calendar days, block {b['block_days']} days, {b['reps']} replicates, seed {b['seed']}. "
           f"P = mean CSI(≥{PRIMARY_THRESHOLD:g} mm/h) over leads {PRIMARY_LEADS[0]}–{PRIMARY_LEADS[-1]} "
           f"(+{PRIMARY_LEADS[0] * 10}…+{PRIMARY_LEADS[-1] * 10} min). P_QM on val is in-sample (D-30).", ""]
    for split, part in report["splits"].items():
        rows = part["runs"]
        out += [f"## {split}", "", "| model | cases | P [95% CI] | P_QM [95% CI] | bias≥10 | FAR≥10 | POD≥10 | "
                "pooled16 | FSS9 | top-5 days | lag-1 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, r in rows.items():
            out.append(f"| {name} | {r['n_cases']} | {_ci_text(r['P'])} | {_ci_text(r['P_QM'])} | {_f(r['bias10'])} | "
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
                    "| model | ΔP block 3 | ΔP block 5 | ΔP block 7 | ΔP_QM | lag-1 of daily ΔP |",
                    "|---|---|---|---|---|---|"]
            for name, c in part["vs_reference"].items():
                out.append(f"| {name} | {_ci_text(c['P']['3'])} | {_ci_text(c['P']['5'])} | {_ci_text(c['P']['7'])} | "
                           f"{_ci_text(c.get('P_QM'))} | {_f(c['lag1_daily_diff'])} |")
            out.append("")
        out += ["Provenance:", ""] + [f"- {name}: `{r['path']}`, code `{r['deployed']}`" for name, r in rows.items()]
        out.append("")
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

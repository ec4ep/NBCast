"""Thesis tables (CSV) and figures (PNG) from a report JSON only (TASKS F-02, CONSTRAINTS C4).

Every number goes through the report, which check-results regenerates from the run directories; this module only
reformats it: main_<split>.csv (P, P_QM, bias/FAR/POD, CRPS, speed), csi_<split>.csv (every model, threshold and
lead), diff_<split>.csv (paired differences to the reference with their CIs), and two figures per split: CSI(≥10)
by lead and the paired ΔP with 95% CIs.

    python -m nhabe export-thesis runs/reports/<name>/<name>.json    -> runs/reports/<name>/thesis/
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from pathlib import Path

PRIMARY_K = 10.0
MAIN_COLUMNS = ("model", "n_cases", "P", "P_low", "P_high", "P_QM", "P_QM_low", "P_QM_high", "P_QM_in_sample",
                "bias10", "far10", "pod10", "pooled16", "fss9", "crps", "crps_low", "crps_high", "n_params",
                "s_per_forecast")


def _num(x) -> str:
    return "" if x is None else (f"{x:.6f}" if isinstance(x, float) else str(x))


def _write(path: Path, header: tuple | list, rows: list[list]) -> Path:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows([[_num(v) for v in r] for r in rows])
    return path


def _main_rows(runs: Mapping) -> list[list]:
    out = []
    for name, r in runs.items():
        qm, ens, sp = r.get("P_QM") or {}, (r.get("ensemble") or {}).get("crps_fair") or {}, r.get("speed") or {}
        out.append([name, r["n_cases"], r["P"]["estimate"], r["P"]["low"], r["P"]["high"], qm.get("estimate"),
                    qm.get("low"), qm.get("high"), qm.get("in_sample"), r["bias10"], r["far10"], r["pod10"],
                    (r.get("pooled10") or {}).get("16"), (r.get("fss10") or {}).get("9"), ens.get("estimate"),
                    ens.get("low"), ens.get("high"), sp.get("n_params"), sp.get("s_per_forecast_median")])
    return out


def _diff_rows(diffs: Mapping) -> list[list]:
    out = []
    for name, d in diffs.items():
        metrics = {f"P_block{b}": d["P"][b] for b in sorted(d["P"], key=int)}
        metrics |= {k: d[k] for k in ("P_QM", "crps_fair") if d.get(k)}
        metrics |= {f"P_{g}": v for g, v in (d.get("by_group") or {}).items()}
        out += [[name, m, c["estimate"], c["low"], c["high"]] for m, c in metrics.items()]
    return out


def _figures(split: str, part: Mapping, thresholds: list, reference: str, out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = thresholds.index(PRIMARY_K)
    files = []
    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    for name, r in part["runs"].items():
        csi = [float("nan") if v is None else v for v in r["csi_leads"][k]]
        ax.plot([10 * (i + 1) for i in range(len(csi))], csi, marker="o", ms=3, label=name)
    ax.axvspan(70, 180, color="0.92", zorder=0)  # the primary-endpoint leads
    ax.set(xlabel="lead (min)", ylabel=f"CSI (≥{PRIMARY_K:g} mm/h)", title=f"{split}: CSI by lead")
    ax.legend(fontsize=7)
    fig.tight_layout()
    files.append(out / f"csi10_{split}.png")
    fig.savefig(files[-1])
    plt.close(fig)
    if part["vs_reference"]:
        names = list(part["vs_reference"])
        est = [part["vs_reference"][n]["P"]["5"] for n in names]
        fig, ax = plt.subplots(figsize=(6, 0.5 + 0.4 * len(names)), dpi=150)
        for i, c in enumerate(est):
            if c["low"] is not None and c["high"] is not None:
                ax.plot([c["low"], c["high"]], [i, i], color="0.3")
            ax.plot([c["estimate"]], [i], "o", color="C0")
        ax.axvline(0, color="0.5", lw=0.8)
        ax.set_yticks(range(len(names)), names)
        ax.set(xlabel=f"ΔP vs {reference} (95% CI, block 5 days)", title=f"{split}: paired difference")
        fig.tight_layout()
        files.append(out / f"diff_{split}.png")
        fig.savefig(files[-1])
        plt.close(fig)
    return files


def export(report_json: Path, out_dir: Path) -> list[Path]:
    report = json.loads(Path(report_json).read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    thresholds = report["thresholds_mm_h"]
    files = []
    for split, part in report["splits"].items():
        files.append(_write(out / f"main_{split}.csv", MAIN_COLUMNS, _main_rows(part["runs"])))
        csi = [[name, thr, lead + 1, v] for name, r in part["runs"].items()
               for thr, vals in zip(thresholds, r["csi_leads"], strict=True) for lead, v in enumerate(vals)]
        files.append(_write(out / f"csi_{split}.csv", ("model", "threshold_mm_h", "lead", "csi"), csi))
        files.append(_write(out / f"diff_{split}.csv", ("model", "metric", "estimate", "low", "high"),
                            _diff_rows(part["vs_reference"])))
        files += _figures(split, part, thresholds, report["reference"], out)
    return files

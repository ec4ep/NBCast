"""Chapter-6 multi-criteria figures (val) with the final model SimVP-FACL-Ctx-Ens.

Inputs are produced read-only on the GPU host by ~/report_figs/multi_data_final.py (per-lead scores, pooled CSI with
the harness day-block bootstrap, FSS, exceedance reliability) and psd_data_final.py (absolute RAPSD summed over the 30
val showcase cases; psd_indep_final.py gives the val_indep RAPSD actually plotted), plus the report JSON for P / P_QM / P_opt.

    python tools/thesis_multi_figs.py MULTI.json PSD.json docs/results/thesis_final.json OUT_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from thesis_figs import NAMES  # noqa: E402

FINAL = "b1_ctx_facl_ens"
BG = "#fbfbf9"
LINES = [  # (run, colour, width, style)
    (FINAL, "#2a6fdb", 3.0, "-"),
    ("b4", "#e8643c", 1.6, "-"),
    ("nowcastnet_ft_gan", "#1ea67b", 1.6, "-"),
    ("nowcastnet_zs_2km", "#f0a202", 1.6, "-"),
    ("lk_b0", "#e87aa4", 1.6, "-"),
    ("persistence", "#8a8a8a", 1.8, "--"),
]
PRIMARY = slice(6, 18)  # leads 7..18 = +70..+180 min
T10 = 2  # index of 10 mm/h in thresholds (1, 5, 10, 20, 30, 50)
SCORECARD = [
    ["persistence", "lk_b0", "sprog_c6_ar2", "nowcastnet_zs", "nowcastnet_zs_2km", "nowcastnet_ft_evo",
     "nowcastnet_ft_gan"],
    ["b0", "b1", "b2", "b2_facl", "b3"],
    ["b4", "b4_time", "b4_ctx", "b4_ens", "b4_ctx_facl", "d_random_100"],
    ["b1_ctx_facl", FINAL],
]


def comma(x, _pos=None) -> str:
    s = f"{x:g}"
    return s.replace(".", ",").replace("-", "\u2212")


def style(ax) -> None:
    ax.set_facecolor(BG)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color="0.9", lw=0.6)
    ax.set_axisbelow(True)


def fig_legend(fig, handles_from, ncol=4) -> None:
    h, lab = handles_from.get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=ncol, frameon=False, fontsize=9)


def lead_axis(ax) -> None:
    ax.axvspan(7, 18, color="#efeeea", zorder=0)
    ax.set_xticks([1, 6, 12, 18])
    ax.set_xlabel("lead (× 10 phút)")


def csi_pooled(models: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.9), facecolor=BG)
    x = np.arange(1, 21)
    for ax, (k, t) in zip(axes, ((2, 10), (3, 20), (4, 30)), strict=True):
        style(ax)
        lead_axis(ax)
        for m, c, lw, ls in LINES:
            ci = models[m]["pooled4_ci"]
            est, lo, hi = (np.array(ci[q], float)[:, k] for q in ("estimate", "low", "high"))
            ax.fill_between(x, lo, hi, color=c, alpha=0.15, lw=0)
            ax.plot(x, est, color=c, lw=lw, ls=ls, label=NAMES[m])
        ax.set_title(f"CSI pooled 4 km, ≥ {t} mm/h", fontsize=10)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(FuncFormatter(comma))
    axes[0].set_ylabel("CSI")
    fig_legend(fig, axes[0], ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(out, dpi=150, facecolor=BG)
    plt.close(fig)


def psd(data: dict, out: Path) -> None:
    """data: run -> {"sum": (4 leads, pred/obs, side/2) summed over val_indep cases, "member1", "n_cases"}."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.9), facecolor=BG, sharey=True)
    side = 2 * len(data[FINAL]["sum"][0][0])
    k = np.arange(1, side // 2)
    wl = side / k  # km on the 1 km grid (nhabe.eval.showcase.rapsd_figure)

    def db(m: str, j: int, which: int = 0, key: str = "sum"):
        return 10 * np.log10(np.asarray(data[m][key], float)[j, which, 1:] / data[m]["n_cases"])

    for ax, (j, h) in zip(axes, ((1, 1), (2, 2), (3, 3)), strict=True):  # RAPSD_LEADS = (3, 6, 12, 18)
        style(ax)
        for m, c, lw, ls in LINES:
            ax.plot(wl, db(m, j), color=c, lw=lw if m == FINAL else 1.4,
                    ls=":" if m == "persistence" else ls, label=NAMES[m])
        ax.plot(wl, db(FINAL, j, which=1), color="k", lw=1.8, ls=(0, (5, 2)), label="Quan sát")
        ax.set_xscale("log", base=2)
        ax.invert_xaxis()
        ax.set_xticks([256, 64, 16, 4], ["256", "64", "16", "4"])
        ax.set_title(f"T + {h} h", fontsize=10)
        ax.set_xlabel("bước sóng (km)")
        ax.yaxis.set_major_formatter(FuncFormatter(comma))
    axes[0].set_ylabel("PSD (dB)")
    fig_legend(fig, axes[0], ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(out, dpi=150, facecolor=BG)
    plt.close(fig)


def perf_background(ax, lim: float) -> None:
    sr = np.linspace(0.001, 1, 400)
    for c in (0.05, 0.1, 0.2, 0.3, 0.4):
        pod = 1 / (1 / c + 1 - 1 / sr)
        pod = np.where((pod > 0) & (pod <= 1) & (1 / c + 1 - 1 / sr > 0), pod, np.nan)
        ax.plot(sr, pod, color="0.88", lw=1, zorder=0)
        j = np.nanargmin(np.abs(sr - lim * 0.92))
        if np.isfinite(pod[j]) and pod[j] < lim:
            ax.text(lim * 0.97, pod[j], f"CSI {comma(c)}", fontsize=7, color="0.45", ha="right", va="bottom")
    for b in (0.5, 1, 2):
        ax.plot([0, lim], [0, b * lim], color="0.4", lw=0.8, ls="--", zorder=0)
        xs = min(lim * 0.85, lim / b * 0.82)
        ax.text(xs, b * xs, f"bias {comma(b)}", fontsize=7, color="0.45", ha="right", va="bottom")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)


def perf(models: dict, out: Path) -> None:
    leads = (3, 6, 12, 18)
    sizes = (70, 50, 32, 20)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.0), facecolor=BG)
    for ax, kind, lim in ((axes[0], "pixel", 0.6), (axes[1], "pooled 4 km", 0.8)):
        style(ax)
        perf_background(ax, lim)
        for m, c, lw, ls in LINES:
            if kind == "pixel":
                pod = np.array(models[m]["scores"]["pod"], float)[:, T10]
                sr = 1 - np.array(models[m]["scores"]["far"], float)[:, T10]
            else:  # from CSI and bias: POD = (B + 1) / (1/CSI + 1), SR = POD / B
                c4 = np.array(models[m]["pooled"]["4"]["csi"], float)[:, T10]
                b4 = np.array(models[m]["pooled"]["4"]["bias"], float)[:, T10]
                pod = (b4 + 1) / (1 / c4 + 1)
                sr = pod / b4
            i = [lead - 1 for lead in leads]
            ax.plot(sr[i], pod[i], color=c, lw=lw if m == FINAL else 1.6, ls=ls, zorder=2)
            ax.scatter(sr[i], pod[i], s=sizes, color=c, zorder=3, edgecolor="white", lw=0.6, label=NAMES[m])
            if m == FINAL:
                for j, lead in zip(i, leads, strict=True):
                    ax.annotate(f"+{10 * lead}", (sr[j], pod[j]), xytext=(6, -2), textcoords="offset points",
                                fontsize=8)
        ax.set_title(f"≥ 10 mm/h, {kind}", fontsize=10)
        ax.set_xlabel("success ratio (1 − FAR)")
        ax.set_ylabel("POD")
        ax.xaxis.set_major_formatter(FuncFormatter(comma))
        ax.yaxis.set_major_formatter(FuncFormatter(comma))
    fig_legend(fig, axes[0], ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out, dpi=150, facecolor=BG)
    plt.close(fig)


def fss_bias(models: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.9), facecolor=BG)
    scales = models[FINAL]["fss_scales"]
    for ax, lead in zip(axes[:2], (6, 18), strict=True):
        style(ax)
        for m, c, lw, ls in LINES:
            f = np.array(models[m]["fss"], float)[lead - 1, T10]
            ax.plot(scales, f, color=c, lw=lw if m == FINAL else 1.6, ls=ls, marker="o", ms=4, label=NAMES[m])
        ax.set_xticks(scales)
        ax.set_xlabel("cửa sổ (km)")
        ax.set_title(f"FSS ≥ 10 mm/h, +{10 * lead} phút", fontsize=10)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(FuncFormatter(comma))
    axes[0].set_ylabel("FSS")
    ax = axes[2]
    style(ax)
    for m, c, lw, ls in LINES:
        b = np.array(models[m]["scores"]["bias"], float)[:, T10]
        ax.plot(np.arange(1, 21), b, color=c, lw=lw if m == FINAL else 1.6, ls=ls)
    ax.axhline(1, color="0.3", lw=1)
    ax.set_yscale("log")
    ticks = [0.1, 0.25, 0.5, 1, 2, 4]
    ax.set_yticks(ticks, [comma(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xticks([1, 6, 12, 18])
    ax.set_xlabel("lead (× 10 phút)")
    ax.set_title("Bias ≥ 10 mm/h theo lead", fontsize=10)
    fig_legend(fig, axes[0], ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(out, dpi=150, facecolor=BG)
    plt.close(fig)


def reliability(models: dict, out: Path) -> None:
    show = [(FINAL, "#2a6fdb"), ("b1_ctx_facl", "#7aa7ee"), ("b4", "#e8643c")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.9), facecolor=BG, sharey=True)
    for k, ax in enumerate(axes):
        style(ax)
        ax.plot([0, 1], [0, 1], color="0.4", lw=1, ls="--")
        for m, c in show:
            r = np.array(models[m]["reliability"], float)[k]  # (bins, 3) = n, sum p, events
            ok = r[:, 0] > 0
            ax.plot(r[ok, 1] / r[ok, 0], r[ok, 2] / r[ok, 0], color=c, lw=2.2 if m == FINAL else 1.6, marker="o",
                    ms=4, label=NAMES[m])
        t = models[FINAL]["exc_thresholds"][k]
        ax.set_title(f"xác suất vượt {comma(t)} mm/h", fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("xác suất dự báo")
        ax.xaxis.set_major_formatter(FuncFormatter(comma))
        ax.yaxis.set_major_formatter(FuncFormatter(comma))
    axes[0].set_ylabel("tần suất quan sát")
    fig_legend(fig, axes[0], ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out, dpi=150, facecolor=BG)
    plt.close(fig)


def scorecard(models: dict, runs: dict, out: Path) -> list[dict]:
    cols = ["$P$", "$P_{QM}$", "$P_{opt}$", "POD", "FAR\n(thấp tốt)", "Bias\n(gần 1 tốt)", "CSI pooled\n16 km",
            "FSS\n9 km"]
    rows, names, gaps = [], [], []
    for g in SCORECARD:
        for m in g:
            s = {k: np.array(v, float)[PRIMARY, T10] for k, v in models[m]["scores"].items()}
            p16 = np.array(models[m]["pooled"]["16"]["csi"], float)[PRIMARY, T10]
            fss9 = np.array(models[m]["fss"], float)[PRIMARY, T10, models[m]["fss_scales"].index(9)]
            r = runs[m]
            rows.append([r["P"]["estimate"], r["P_QM"]["estimate"], r["P_opt"]["estimate"], s["pod"].mean(),
                         s["far"].mean(), s["bias"].mean(), np.nanmean(p16), fss9.mean()])
            names.append(("► " if m == FINAL else "") + NAMES[m])
        gaps.append(len(rows))
    v = np.array(rows)
    good = v.copy()
    good[:, 4] = -v[:, 4]
    good[:, 5] = -np.abs(np.log(np.clip(v[:, 5], 1e-3, None)))
    lo, hi = good.min(0), good.max(0)
    norm = (good - lo) / np.where(hi > lo, hi - lo, 1)
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(rows) + 1.0), facecolor=BG)
    ax.imshow(0.08 + 0.85 * norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            val = v[i, j]
            txt = f"{val:.2f}" if j == 5 else f"{val:.3f}"
            ax.text(j, i, txt.replace(".", ","), ha="center", va="center", fontsize=8.5,
                    color="white" if norm[i, j] > 0.6 else "black",
                    fontweight="bold" if names[i].startswith("►") else None)
    for g in gaps[:-1]:
        ax.axhline(g - 0.5, color=BG, lw=4)
    ax.set_xticks(range(len(cols)), cols, fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), names, fontsize=9)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=BG)
    plt.close(fig)
    return [dict(zip(["model", "P", "P_QM", "P_opt", "POD", "FAR", "bias", "pooled16", "fss9"], [n, *map(float, r)],
                     strict=True)) for n, r in zip(names, rows, strict=True)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("multi", type=Path)
    p.add_argument("psd", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    models = json.loads(a.multi.read_text())["models"]
    runs = json.loads(a.report.read_text())["splits"]["val"]["runs"]
    a.out.mkdir(parents=True, exist_ok=True)
    csi_pooled(models, a.out / "multi_csi_pooled.png")
    psd(json.loads(a.psd.read_text()), a.out / "multi_psd.png")
    perf(models, a.out / "multi_performance.png")
    fss_bias(models, a.out / "multi_fss_bias.png")
    reliability(models, a.out / "multi_reliability.png")
    table = scorecard(models, runs, a.out / "multi_scorecard.png")
    (a.out / "multi_scorecard.json").write_text(json.dumps(table, ensure_ascii=False, indent=1))
    print("wrote", sorted(x.name for x in a.out.glob("multi_*")))


if __name__ == "__main__":
    main()

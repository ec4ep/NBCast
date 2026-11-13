"""Chapter-6 figures of the thesis from a report JSON (nhabe report): P / P_QM / P_opt per model, paired differences to
the reference, and CSI per lead. Display names follow the report draft (D-70 naming).

    python tools/thesis_figs.py runs/reports/thesis_final/thesis_final.json OUT_DIR [--split val]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NAMES = {
    "persistence": "Persistence", "lk_b0": "pysteps LK", "sprog_c6_ar2": "pysteps S-PROG",
    "steps_c6_ar1_m8": "pysteps STEPS", "nowcastnet_zs": "NowcastNet ZS 1 km",
    "nowcastnet_zs_2km": "NowcastNet ZS 2 km",
    "nowcastnet_ft_evo": "NowcastNet-FT-Evo", "nowcastnet_ft_gan": "NowcastNet-FT-GAN", "stldm_s017": "STLDM",
    "b0": "SimVP-MSE", "earthformer_v2": "Earthformer",
    "b1": "SimVP+WL1", "b2": "SimVP+WL1+PCPSD", "b2_facl": "SimVP+WL1+FACL",
    "b3": "SimVP+Evo-noHead",
    "b4": "SimVP+Evo", "b4_time": "SimVP+Evo+Time", "b4_ctx": "SimVP+Evo+Ctx", "b4_ens": "SimVP+Evo×3",
    "d_random_100": "SimVP+Evo-scratch", "b4_cmax": "SimVP+Evo+CMAX", "b4_gan": "SimVP+Evo+GAN",
    "b4_ctx_facl": "NBCast+Evo", "b1_ctx_facl": "NBCast (seed 0)", "b1_ctx_facl_ens": "NBCast",
    "b1_ctx_facl_sat": "NBCast+Sat", "b1_ctx_facl_satshuf": "NBCast+Sat-ctrl",
}
MAIN = ["persistence", "lk_b0", "sprog_c6_ar2", "nowcastnet_zs_2km", "nowcastnet_ft_evo", "nowcastnet_ft_gan", "b0",
        "earthformer_v2", "b1", "b2_facl", "b4", "b4_ens", "b4_ctx", "b4_ctx_facl", "b1_ctx_facl", "b1_ctx_facl_sat",
        "b1_ctx_facl_ens"]
FINAL = "b1_ctx_facl_ens"


def est(x):
    return None if not x else x["estimate"]


def fig_tiers(runs: dict, out: Path) -> None:
    models = [m for m in MAIN if m in runs and runs[m].get("P_opt")]
    fig, (ax, axb) = plt.subplots(1, 2, figsize=(9, 0.38 * len(models) + 1.2), sharey=True,
                                  gridspec_kw={"width_ratios": [4, 1]})
    y = range(len(models))
    for key, mk, lab in (("P", "o", "$P$ (thô)"), ("P_QM", "D", "$P_{QM}$ (bias ≈ 1)"),
                         ("P_opt", "s", "$P_{opt}$ (ngưỡng tối ưu)")):
        ax.scatter([est(runs[m][key]) for m in models], y, marker=mk, label=lab, s=28, zorder=3)
    for i, m in enumerate(models):
        vals = [est(runs[m][k]) for k in ("P", "P_QM", "P_opt")]
        ax.plot([min(vals), max(vals)], [i, i], color="0.75", lw=1, zorder=1)
    axb.barh(list(y), [runs[m]["bias10"] for m in models], color="0.6")
    axb.axvline(1, color="k", lw=0.8)
    axb.set_xlabel("bias ≥ 10 mm/h")
    ax.set_yticks(list(y), [("► " if m == FINAL else "") + NAMES.get(m, m) for m in models])
    ax.set_xlabel("CSI ≥ 10 mm/h, trung bình +70…+180 phút")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_delta(part: dict, out: Path) -> None:
    vs = part["vs_reference"]
    models = [m for m in MAIN if m in vs and vs[m].get("P_opt")]
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(models) + 1.2))
    for off, key, lab in ((-0.25, ("P", "5"), "$\\Delta P$"), (0.0, ("P_QM",), "$\\Delta P_{QM}$"),
                          (0.25, ("P_opt",), "$\\Delta P_{opt}$")):
        for i, m in enumerate(models):
            c = vs[m]
            for k in key:
                c = c[k]
            ax.errorbar(c["estimate"], i + off, xerr=[[c["estimate"] - c["low"]], [c["high"] - c["estimate"]]],
                        fmt="o", ms=4, capsize=2, color={"$\\Delta P$": "C0", "$\\Delta P_{QM}$": "C1",
                                                         "$\\Delta P_{opt}$": "C2"}[lab],
                        label=lab if i == 0 else None)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(models)), [NAMES.get(m, m) for m in models])
    ax.set_xlabel(f"hiệu so với {NAMES[FINAL]} (mô hình − {NAMES[FINAL]}), CI 95 %")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_leads(runs: dict, thresholds: list, out: Path) -> None:
    show = [m for m in ("persistence", "lk_b0", "nowcastnet_zs_2km", "nowcastnet_ft_gan", "b4", FINAL) if m in runs]
    ks = [thresholds.index(t) for t in (1.0, 10.0, 20.0)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, k, t in zip(axes, ks, (1, 10, 20), strict=True):
        for m in show:
            vals = runs[m]["csi_leads"][k]
            ax.plot([10 * (i + 1) for i in range(len(vals))], vals, label=NAMES.get(m, m),
                    lw=2.2 if m == FINAL else 1.2)
        ax.axvspan(70, 180, color="0.92", zorder=0)
        ax.set_title(f"CSI ≥ {t} mm/h")
        ax.set_xlabel("thời hạn dự báo (phút)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--split", default="val")
    a = p.parse_args()
    rep = json.loads(a.report.read_text())
    part = rep["splits"][a.split]
    a.out.mkdir(parents=True, exist_ok=True)
    fig_tiers(part["runs"], a.out / f"p_tiers_{a.split}.png")
    fig_delta(part, a.out / f"delta_vs_final_{a.split}.png")
    fig_leads(part["runs"], rep["thresholds_mm_h"], a.out / f"csi_lead_final_{a.split}.png")
    print("wrote", sorted(x.name for x in a.out.glob(f"*_{a.split}.png")))


if __name__ == "__main__":
    main()

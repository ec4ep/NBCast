"""Chapter-6 figure p_vs_pqm_indep: raw P and P_QM (quantile mapping fit on val) on val_indep for the baselines, the
early prior-based design and the generative heads, with the raw bias >= 10 mm/h at the right. Re-creates the figure of
12/11/2026 (its original script was lost) from the report JSON; display names come from thesis_figs.NAMES.

    python tools/thesis_pqm_fig.py docs/results/thesis_final.json OUT.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from thesis_figs import NAMES  # noqa: E402

GROUPS = [["persistence", "steps_c6_ar1_m8", "nowcastnet_zs_2km", "nowcastnet_ft_gan"],
          ["b3", "b4_time", "b4_ctx"],
          ["a_head", "a_head_w", "a_head_w8", "stldm_s017"]]
LABELS = {**NAMES, "steps_c6_ar1_m8": "pysteps STEPS (M = 8)", "stldm_s017": "STLDM (M = 8)", "a_head": "FlowHead",
          "a_head_w": "FlowHead-W24", "a_head_w8": "FlowHead-W8"}
BG, INK, MUTED, GRID = "#fbfbf9", "#1f1f1e", "#6b6a66", "#e4e3df"
C_P, C_QM, C_LINK = "#2a6fdb", "#e8643c", "#c6c6bb"


def est(x):
    return x["estimate"] if isinstance(x, dict) else x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("report", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    runs = json.loads(a.report.read_text())["splits"]["val_indep"]["runs"]
    rows = [m for g in GROUPS for m in g]
    fig, ax = plt.subplots(figsize=(9.6, 5.16), facecolor=BG)
    ax.set_facecolor(BG)
    n = len(rows)
    for i, m in enumerate(rows):
        y = n - 1 - i
        p, q = est(runs[m]["P"]), est(runs[m]["P_QM"])
        ax.plot([p, q], [y, y], color=C_LINK, lw=3, zorder=1, solid_capstyle="round")
        ax.scatter(p, y, color=C_P, s=42, zorder=3, edgecolor="white", lw=0.8, label="P" if i == 0 else None)
        ax.scatter(q, y, color=C_QM, marker="D", s=46, zorder=3, edgecolor="white", lw=0.8,
                   label="P_QM (ánh xạ fit trên val)" if i == 0 else None)
        b = est(runs[m]["bias10"])
        ax.text(1.003, y, f"{b:.2f}".replace(".", ","), transform=ax.get_yaxis_transform(), va="center", ha="left",
                fontsize=10, color=INK if not 0.5 <= b <= 1.5 else MUTED,
                fontweight="bold" if not 0.5 <= b <= 1.5 else "normal")
    k = 0
    for g in GROUPS[:-1]:
        k += len(g)
        ax.axhline(n - k - 0.5, color=GRID, lw=1.2, xmin=0, xmax=1.02, clip_on=False)
    ax.text(1.003, n - 0.35, "bias ≥ 10", transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=9,
            color=INK)
    ax.set_yticks(range(n))
    ax.set_yticklabels([LABELS[m] for m in reversed(rows)], fontsize=11, color="#3d3d3a")
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(0, 0.051)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
    ax.tick_params(axis="x", colors=MUTED, labelsize=10)
    ax.tick_params(axis="y", length=4, color=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.set_xlabel("CSI ≥ 10 mm/h trung bình +70…+180 phút", fontsize=11, color="#3d3d3a")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.93, 1))
    fig.savefig(a.out, dpi=150, facecolor=BG)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

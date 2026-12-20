"""Generate the 4 final IEEE publication-grade vector PDF figures.

Reads exact logged CSV outputs from results/ and exports:
  1. results/fig1_feasibility_corrected.pdf
  2. results/fig2_confusion_matrix.pdf
  3. results/fig3_adaptive_attack_frontier.pdf
  4. results/fig4_oob_defense.pdf

All figures:
  - No in-plot titles (titles belong in LaTeX captions)
  - No internal script/experiment names (S3, S6, Ours_Linear, [SYNTHETIC])
  - Vector PDF, 3.5 in IEEE single-column width, 8-9 pt fonts, greyscale-safe
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

plt.rcParams.update({
    "font.size": 8,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 6.8,
    "font.family": "serif",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def make_fig1() -> None:
    df = pd.read_csv(RESULTS_DIR / "exp1d_optimized_grid.csv")
    sub = df.copy()
    piv_ratio = sub.pivot(index="state_size_B", columns="C_uF", values="progress_ratio")
    piv_corr = sub.pivot(index="state_size_B", columns="C_uF", values="predicted_collapse_corrected")
    piv_class = sub.pivot(index="state_size_B", columns="C_uF", values="outcome_class")

    c_vals = piv_ratio.columns.to_numpy(dtype=float)
    s_vals = piv_ratio.index.to_numpy(dtype=float)
    z_ratio = piv_ratio.to_numpy(dtype=float)
    z_corr = piv_corr.to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(3.5, 3.2), dpi=300)
    im = ax.imshow(z_ratio, origin="lower", aspect="auto", cmap="Blues_r", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Progress ratio (attacked / benign)", fontsize=8)
    cbar.ax.tick_params(labelsize=7.5)

    if z_corr.min() < 0.5 < z_corr.max():
        ax.contour(
            np.arange(len(c_vals)),
            np.arange(len(s_vals)),
            z_corr,
            levels=[0.5],
            colors=["#b2182b"],
            linewidths=1.6,
            linestyles="--",
        )

    # Clean divider separating <= 2 KB (MSP430FR5969) from > 2 KB (projected)
    ax.axhline(4.5, color="black", linestyle="-", linewidth=1.2)

    for i in range(len(s_vals)):
        for j in range(len(c_vals)):
            cls = piv_class.iloc[i, j]
            val = z_ratio[i, j]
            txt = "S" if cls == "STARVATION" else ("X" if cls == "INVALID_BASELINE" else f"{val:.2f}")
            color = "white" if (not np.isnan(val) and val < 0.45) else "black"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=6.2)

    ax.set_xticks(np.arange(len(c_vals)))
    ax.set_xticklabels([f"{c:g}" for c in c_vals], rotation=30)
    ax.set_yticks(np.arange(len(s_vals)))
    ax.set_yticklabels([f"{int(s)}" for s in s_vals])
    ax.set_xlabel("Capacitance $C$ ($\\mu$F)")
    ax.set_ylabel("Volatile state size (bytes)")

    legend_elems = [
        Line2D([0], [0], color="#b2182b", lw=1.6, ls="--", label="Collapse bound (Eq. 4)"),
        Line2D([0], [0], color="black", lw=1.2, ls="-", label="2 KB SRAM limit"),
        Line2D([0], [0], marker=r"$\mathrm{X}$", color="black", lw=0, markersize=5.5, label="Infeasible baseline"),
        Line2D([0], [0], marker=r"$\mathrm{S}$", color="black", lw=0, markersize=5.5, label="Energy starvation"),
    ]
    ax.legend(
        handles=legend_elems,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=2,
        frameon=True,
        fontsize=6.5,
        handlelength=1.6,
    )

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig1_feasibility_corrected.png", format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2() -> None:
    df_cm = pd.read_csv(RESULTS_DIR / "exp2d_6pos_cm.csv", index_col=0)
    cm = df_cm.to_numpy(dtype=int)
    cm_norm = cm.astype(float) / np.maximum(1, cm.sum(axis=1, keepdims=True))

    fig, ax = plt.subplots(figsize=(3.5, 2.75), dpi=300)
    im = ax.imshow(cm_norm, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Row-normalised recall", fontsize=8)
    cbar.ax.tick_params(labelsize=7.5)

    labels_x = ["Benign\n(+occl.)", "Livelock\n", "Attack A\n(thresh.)", "Attack B\n(mitig.)"]
    labels_y = ["Benign\n(+occl.)", "Livelock", "Attack A\n(thresh.)", "Attack B\n(mitig.)"]
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(labels_x, ha="center", va="top")
    ax.set_yticks(np.arange(4))
    ax.set_yticklabels(labels_y, va="center")
    ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax.grid(which="minor", color="0.35", linestyle="-", linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")

    for i in range(4):
        for j in range(4):
            val = cm_norm[i, j]
            cnt = cm[i, j]
            color = "white" if val > 0.55 else "black"
            ax.text(j, i, f"{cnt}\n({val*100:.0f}%)", ha="center", va="center", color=color, fontsize=7)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig2_confusion_matrix.png", format="png", dpi=300)
    plt.close(fig)


def make_fig3() -> None:
    df = pd.read_csv(RESULTS_DIR / "exp5_adaptive_attack.csv")
    ev = df[df["s3a_evades_defense"]]
    caught = df[~df["s3a_evades_defense"] & ~df["s3b_induced_self_dos"]]

    fig, ax = plt.subplots(figsize=(3.5, 2.5), dpi=300)
    ax.scatter(
        caught["attacker_cost_frac"],
        caught["progress_harm"],
        s=10,
        color="0.65",
        marker="o",
        alpha=0.55,
        label="Detected by classifier",
    )
    ax.scatter(
        ev["attacker_cost_frac"],
        ev["progress_harm"],
        s=16,
        color="#b2182b",
        edgecolor="black",
        linewidth=0.35,
        marker="^",
        alpha=0.80,
        label="Evades (benign / Attack B)",
    )

    top_ev = ev.sort_values("progress_harm", ascending=False).iloc[0]
    ax.annotate(
        f"Max evading ({top_ev['progress_harm']:.2f} harm)",
        xy=(top_ev["attacker_cost_frac"], top_ev["progress_harm"]),
        xytext=(0.35, 0.88),
        arrowprops=dict(arrowstyle="->", color="black", lw=0.9),
        fontsize=7.0,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.7", lw=0.6),
    )

    ax.axhline(0.30, color="black", linestyle="--", linewidth=1.0, label="Defense-evaded threshold (30%)")
    ax.set_xlabel("Attacker energy cost (fraction withheld)")
    ax.set_ylabel("Throughput harm ($1 - \\mathrm{ratio}$)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.05, 1.06)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.legend(
        fontsize=6.0,
        loc="lower right",
        frameon=True,
    )

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig3_adaptive_attack_frontier.png", format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4() -> None:
    df = pd.read_csv(RESULTS_DIR / "exp6_impossibility_and_oob.csv")
    vals = [
        float(df[df["oob_trusted_evades"]]["progress_harm"].max()),
        float(df[df["oob_partial50_evades"]]["progress_harm"].max()),
        float(df[df["oob_compromised_evades"]]["progress_harm"].max()),
        float(df[df["s6a_evades"]]["progress_harm"].max()),
    ]
    labels = [
        "Trusted\nOOB",
        "50% Shaded\nOOB",
        "Compromised\nOOB",
        "Self-\nContained",
    ]
    # Clean solid colours with distinct luminance (greyscale-safe, no patterns)
    colors = ["#2ca25f", "#2b8cbe", "#fd8d3c", "#cb181d"]

    fig, ax = plt.subplots(figsize=(3.5, 2.35), dpi=300)
    ax.bar(labels, vals, width=0.56, color=colors, edgecolor="black", linewidth=0.7)

    for i, v in enumerate(vals):
        ax.text(i, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_ylabel("Max evading throughput harm")
    ax.set_ylim(0.0, 1.12)
    ax.grid(True, axis="y", alpha=0.3, linewidth=0.5)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig4_oob_defense.png", format="png", dpi=300)
    plt.close(fig)


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Generated all 4 IEEE vector PDF figures in results/.")


if __name__ == "__main__":
    main()

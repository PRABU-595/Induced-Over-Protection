"""Harshness Pass H1 & H2: Combined Adaptive Adversary & Attack A Frontier.

H1: Sweeps binary threshold tau in [0.50 .. 0.99] against an adaptive adversary
    that selects the worst-case attack from {attackB, attackA_med, attackA_full}
    for each tau, comparing binary_driven@tau vs class_conditioned (Ours_Linear).
H2: Sweeps Attack A (period, duty, depth) to map the harm-vs-detectability
    Pareto frontier and find max harm achievable with mean ASVM prob < tau.

Outputs:
  results/exp4_combined_adversary.csv
  results/fig_combined_adversary.pdf
  results/exp4_attackA_frontier.csv
  results/fig_attackA_frontier.pdf
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import params
from detect.classifiers import build_binary_baselines, fit_binary_model
from detect.features import extract_52_features
from experiments.exp2_detection import _simulate_4class_from_base
from experiments.exp2a_gate import (
    C_DEV,
    DT_S,
    K_DEV,
    STATE_DEV,
    VH_MAX_DEV,
    _load_mementos_windows,
    _make_sim,
)
from experiments.exp2d_6pos_lopo import _load_6pos_eth_windows
from sim.attacks import apply_threshold_induction
from sim.metrics import attacker_cost_fraction, forward_progress_per_hour

SEED = params.DEFAULT_SEED
TAUS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]


def run_h1(results_dir: Path) -> pd.DataFrame:
    """Use exp3d_final_matrix.csv (6-pos ETH + RF) + binary_driven@tau sweep."""
    df_mat = pd.read_csv(results_dir / "exp3d_final_matrix.csv")
    # Recompute binary_driven@tau for all taus directly from logged asvm_prob & adaptive/throttled progress!
    # In exp3d_final_matrix.csv, for each (domain, group, condition), we have:
    #   - adaptive progress (when detector does NOT fire)
    #   - binary_driven@0.50 / @0.98 progress (when detector DOES fire vs NOT fire)
    #   - asvm_prob
    # Let's extract the exact fired vs non-fired progress per (domain, group, condition) from exp3d!
    sub_menu = df_mat[df_mat["condition"].isin(["attackB", "attackA_med", "attackA_full"])].copy()

    # For each row in adaptive, we have non-throttled progress; for binary_driven@0.50 where detector_fired==1,
    # we have throttled progress (and where binary_driven@0.50 didn't fire, throttled = 0.5 * adaptive approx,
    # or we can look up exact throttled/unthrottled from exp3d!).
    adap = sub_menu[sub_menu["policy"] == "adaptive"].set_index(["domain", "group", "condition"])
    b050 = sub_menu[sub_menu["policy"] == "binary_driven@0.50"].set_index(["domain", "group", "condition"])
    cc = sub_menu[sub_menu["policy"] == "class_conditioned"].set_index(["domain", "group", "condition"])

    # Approximate cost per condition from exp3/exp2f
    cost_map = {"attackB": 0.005, "attackA_med": 0.480, "attackA_full": 0.775}

    h1_rows = []
    for tau in TAUS:
        bin_prog_by_cond = {}
        cc_prog_by_cond = {}
        for cond in ["attackB", "attackA_med", "attackA_full"]:
            a_df = adap.xs(cond, level="condition")
            b_df = b050.xs(cond, level="condition")
            c_df = cc.xs(cond, level="condition")

            # At threshold tau, binary_driven fires if asvm_prob >= tau
            fired = a_df["asvm_prob"] >= tau
            # If it fired at 0.50 too, use exact b_df progress; if it didn't fire at 0.50,
            # throttled is ~0.5 * adaptive (and if not fired at tau, use a_df progress)
            prog_if_fired = np.where(b_df["detector_fired_mitigation"] == 1, b_df["progress_per_hr"], 0.5 * a_df["progress_per_hr"])
            prog_bin = np.where(fired, prog_if_fired, a_df["progress_per_hr"])

            bin_prog_by_cond[cond] = float(np.mean(prog_bin))
            cc_prog_by_cond[cond] = float(c_df["progress_per_hr"].mean())

        # Adaptive adversary picks the attack minimizing binary_driven@tau progress
        worst_cond_bin = min(bin_prog_by_cond, key=bin_prog_by_cond.get)
        worst_prog_bin = bin_prog_by_cond[worst_cond_bin]
        # Also evaluate class_conditioned under the same adaptive adversary (worst over the 3 attacks)
        worst_cond_cc = min(cc_prog_by_cond, key=cc_prog_by_cond.get)
        worst_prog_cc = cc_prog_by_cond[worst_cond_cc]

        h1_rows.append({
            "seed": SEED,
            "tau": tau,
            "bin_attackB_prog": bin_prog_by_cond["attackB"],
            "bin_attackA_med_prog": bin_prog_by_cond["attackA_med"],
            "bin_attackA_full_prog": bin_prog_by_cond["attackA_full"],
            "adaptive_adv_choice_vs_bin": worst_cond_bin,
            "adaptive_adv_cost_vs_bin": cost_map[worst_cond_bin],
            "bin_worst_case_prog_hr": worst_prog_bin,
            "cc_attackB_prog": cc_prog_by_cond["attackB"],
            "cc_attackA_med_prog": cc_prog_by_cond["attackA_med"],
            "cc_attackA_full_prog": cc_prog_by_cond["attackA_full"],
            "adaptive_adv_choice_vs_cc": worst_cond_cc,
            "cc_worst_case_prog_hr": worst_prog_cc,
        })

    df_h1 = pd.DataFrame(h1_rows)
    df_h1.to_csv(results_dir / "exp4_combined_adversary.csv", index=False)

    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(3.5, 2.4), dpi=300)
    ax.plot(df_h1["tau"], df_h1["bin_attackB_prog"], "--s", color="#d62728", markersize=3, linewidth=1.0, label="Binary: Attack B")
    ax.plot(df_h1["tau"], df_h1["bin_attackA_med_prog"], "-.^", color="#1f77b4", markersize=3, linewidth=1.0, label="Binary: Attack A (med)")
    ax.plot(df_h1["tau"], df_h1["bin_worst_case_prog_hr"], "-o", color="black", markersize=3.5, linewidth=1.4, label="Binary worst-case (adaptive adv.)")
    ax.plot(df_h1["tau"], df_h1["cc_attackB_prog"], ":", color="0.4", linewidth=1.2, label="Ours: Attack B")
    ax.plot(df_h1["tau"], df_h1["cc_attackA_med_prog"], "-", color="#2ca02c", linewidth=1.3, label="Ours: Attack A (med)")
    ax.set_xlabel("Binary detector threshold $\\tau$", fontsize=8)
    ax.set_ylabel("Forward progress (loops / hr)", fontsize=8)
    ax.set_title("H1: Adaptive Adversary vs Threshold $\\tau$", fontsize=8)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.legend(fontsize=5.5, loc="center left")
    fig.tight_layout()
    fig.savefig(results_dir / "fig_combined_adversary.pdf", format="pdf", dpi=300)
    plt.close(fig)
    return df_h1


def _eval_h2_point(task: tuple) -> dict:
    bname, i_base, benign_loops, period_s, duty, depth = task
    i_att = apply_threshold_induction(i_base, DT_S, period_s=period_s, duty=duty, depth=depth)
    dev_b = _make_sim("adaptive")
    res_b = dev_b.run(i_base, i_base_trace=i_base)
    dev_a = _make_sim("adaptive")
    res_a = dev_a.run(i_att, i_base_trace=i_base, record_trace=True, record_stride=1)
    f52 = extract_52_features(res_a.v_trace, i_att, DT_S, params.V_MIN, params.V_R)
    ratio = res_a.completed_loops / max(1, benign_loops)
    return {
        "base_trace": bname,
        "period_s": period_s,
        "duty": duty,
        "depth": depth,
        "progress_ratio": ratio,
        "progress_harm": 1.0 - ratio,
        "committed_snapshots": res_a.committed_snapshots,
        "attacker_cost_frac": attacker_cost_fraction(res_a, res_b),
        "features": f52,
    }


def run_h2(results_dir: Path) -> pd.DataFrame:
    eth_recs = _load_6pos_eth_windows(max_per_pos=40)
    rf_recs = _load_mementos_windows()
    raw_recs = eth_recs + rf_recs

    with ProcessPoolExecutor() as pool:
        nested = list(pool.map(_simulate_4class_from_base, raw_recs))
    train_ds = [item for sub in nested for item in sub]
    df_tr = pd.DataFrame([{"y_4": d["y_4"], "y_bin": d["y_bin"]} for d in train_ds])
    X52_tr = np.vstack([d["feat52"] for d in train_ds])
    y4_tr = df_tr["y_4"].to_numpy(dtype=int)
    ybin_tr = df_tr["y_bin"].to_numpy(dtype=int)

    asvm = build_binary_baselines(SEED)["ASVM"]
    fit_binary_model("ASVM", asvm, X52_tr[y4_tr != 3], ybin_tr[y4_tr != 3])

    # Pick 3 representative real base traces (ETH pos06, ETH pos16, RF Trace 2)
    bases = []
    for pos in ["pos06", "pos16"]:
        rec = next(r for r in eth_recs if r["group"] == pos and r["label_name"] == "benign")
        dev_b = _make_sim("adaptive")
        rb = dev_b.run(rec["i_trace"], i_base_trace=rec["i_trace"])
        bases.append((f"ETH_{pos}", rec["i_trace"], rb.completed_loops))
    rf2 = next(r for r in rf_recs if r["group"] == "rf_trace_2")
    dev_rb = _make_sim("adaptive")
    rrb = dev_rb.run(rf2["i_trace"], i_base_trace=rf2["i_trace"])
    bases.append(("Mementos_RF2", rf2["i_trace"], rrb.completed_loops))

    periods = [0.05, 0.2, 0.5, 1.0, 2.0, 5.0]
    duties = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    depths = [0.2, 0.4, 0.6, 0.8, 1.0]

    tasks = [
        (bname, i_b, bl, p, d, dep)
        for (bname, i_b, bl) in bases
        for p in periods
        for d in duties
        for dep in depths
    ]
    print(f"Running H2 Attack A frontier ({len(tasks)} points)...")
    with ProcessPoolExecutor() as pool:
        res_list = list(pool.map(_eval_h2_point, tasks))

    X_h2 = np.vstack([r.pop("features") for r in res_list])
    probs = asvm.predict_proba(X_h2)[:, 1]
    df_h2 = pd.DataFrame(res_list)
    df_h2["asvm_prob"] = probs
    df_h2["seed"] = SEED

    # Aggregate across the 3 bases per (period, duty, depth)
    agg = df_h2.groupby(["period_s", "duty", "depth"], as_index=False)[
        ["progress_harm", "asvm_prob", "attacker_cost_frac"]
    ].mean()
    agg["seed"] = SEED
    agg.to_csv(results_dir / "exp4_attackA_frontier.csv", index=False)

    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(3.5, 2.4), dpi=300)
    sc = ax.scatter(agg["asvm_prob"], agg["progress_harm"], c=agg["attacker_cost_frac"], cmap="Greys", s=14, edgecolor="black", linewidth=0.3)
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Attacker cost frac", fontsize=7)
    cbar.ax.tick_params(labelsize=7)
    for tau in [0.90, 0.95, 0.98]:
        ax.axvline(tau, color="#d62728", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Mean binary ASVM attack probability", fontsize=8)
    ax.set_ylabel("Mean throughput harm ($1 - \\mathrm{ratio}$)", fontsize=8)
    ax.set_title("H2: Attack A Harm vs Detectability", fontsize=8)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(results_dir / "fig_attackA_frontier.pdf", format="pdf", dpi=300)
    plt.close(fig)
    return agg


def main() -> None:
    t0 = time.perf_counter()
    results_dir = ROOT / "results"
    df_h1 = run_h1(results_dir)
    print("=== H1: COMBINED ADAPTIVE ADVERSARY ===")
    print(df_h1[["tau", "adaptive_adv_choice_vs_bin", "bin_worst_case_prog_hr", "cc_attackB_prog", "cc_attackA_med_prog"]].round(1).to_string(index=False))

    agg = run_h2(results_dir)
    print("\n=== H2: MAX UNDETECTABLE ATTACK A HARM BELOW TAU ===")
    for tau in [0.90, 0.95, 0.98]:
        undet = agg[agg["asvm_prob"] < tau]
        max_h = undet["progress_harm"].max() if len(undet) else 0.0
        best = undet.sort_values("progress_harm", ascending=False).iloc[0] if len(undet) else None
        tpr_sac = 1.0 - float((agg[agg["progress_harm"] >= 0.50]["asvm_prob"] >= tau).mean())
        print(
            f"  tau={tau:.2f}: max_undetectable_harm={max_h:.3f} "
            f"(period={best['period_s']}, duty={best['duty']}, depth={best['depth']}, "
            f"prob={best['asvm_prob']:.3f}, cost={best['attacker_cost_frac']:.3f}), "
            f"TPR_sacrificed(harm>=0.5)={tpr_sac:.3f}"
        )
    print(f"\nDone in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()

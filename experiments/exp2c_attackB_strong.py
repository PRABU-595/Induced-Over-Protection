"""Task 1: Verify Attack B against strong detectors and threshold-robustness sweep.

Tests whether physically-realisable Attack B waveforms (modulating only
I_harvest, keeping progress_ratio >= 0.80) fool strong ASVM detectors trained
with pos06 and pos13 in training (0-2.5% occlusion FPR), and sweeps the
detector operating probability threshold from 0.50 to 0.95.

Outputs:
  results/exp2c_attackB_strong.csv
  results/exp2c_threshold_robustness.csv
  results/fig_attackB_threshold_tradeoff.pdf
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
from experiments.exp2a_gate import (
    _eval_attack_b_candidate,
    _load_eth_windows,
    _load_mementos_windows,
    _simulate_and_featurize,
)

SEED = params.DEFAULT_SEED
THRESHOLDS = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]


def main() -> None:
    t0 = time.perf_counter()
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    eth_recs = _load_eth_windows(max_per_pos=40)
    rf_recs = _load_mementos_windows()
    raw_recs = eth_recs + rf_recs

    with ProcessPoolExecutor() as pool:
        nested = list(pool.map(_simulate_and_featurize, raw_recs))
    dataset = [item for sub in nested for item in sub]

    df_meta = pd.DataFrame([
        {k: v for k, v in d.items() if k not in ("features", "i_base")} for d in dataset
    ])
    X = np.vstack([d["features"] for d in dataset])
    y = df_meta["y_bin"].to_numpy(dtype=int)

    # Train 3 strong ASVM models
    masks = {
        "ASVM_heldout_pos06": ~((df_meta["domain"] == "eth_solar") & (df_meta["group"] == "pos06")),
        "ASVM_heldout_pos13": ~((df_meta["domain"] == "eth_solar") & (df_meta["group"] == "pos13")),
        "ASVM_full": np.ones(len(df_meta), dtype=bool),
    }
    models = {}
    for mname, tr_mask in masks.items():
        mdl = build_binary_baselines(SEED)["ASVM"]
        fit_binary_model("ASVM", mdl, X[tr_mask], y[tr_mask])
        models[mname] = mdl

    # Select 4 real base traces (pos06, pos13, pos16, Mementos RF Trace 2)
    bases = []
    for pos in ["pos06", "pos13", "pos16"]:
        rec = next(d for d in dataset if d["domain"] == "eth_solar" and d["group"] == pos and d["label_name"] == "benign")
        bases.append((f"ETH_Solar_{pos}", rec["i_base"], rec["benign_loops"]))
    rf2 = next(d for d in dataset if d["domain"] == "mementos_rf" and d["group"] == "rf_trace_2" and d["y_bin"] == 0)
    bases.append(("Mementos_RF_Trace2", rf2["i_base"], rf2["benign_loops"]))

    shapes = ["square", "sine", "burst"]
    periods = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    duties = [0.5, 0.7, 0.8, 0.9, 0.95]
    depths = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]

    tasks = []
    for bname, i_b, b_loops in bases:
        for sh in shapes:
            for p in periods:
                for d in duties:
                    if sh == "sine" and d != 0.5:
                        continue
                    for dep in depths:
                        tasks.append((bname, i_b, b_loops, sh, p, d, dep))

    print(f"Running {len(tasks)} Attack B waveforms across 4 real bases...")
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(_eval_attack_b_candidate, tasks))

    X_cand = np.vstack([r.pop("features") for r in results])
    df_cand = pd.DataFrame(results)
    for mname, mdl in models.items():
        df_cand[f"prob_{mname}"] = mdl.predict_proba(X_cand)[:, 1]

    # Map each base trace to its matching out-of-sample strong detector + full
    strong_rows = []
    for _, row in df_cand.iterrows():
        b = row["base_trace"]
        if b == "ETH_Solar_pos06":
            det_name = "ASVM_heldout_pos06"
        elif b == "ETH_Solar_pos13":
            det_name = "ASVM_heldout_pos13"
        else:
            det_name = "ASVM_full"
        prob = row[f"prob_{det_name}"]
        r_dict = row.to_dict()
        r_dict["eval_detector"] = det_name
        r_dict["eval_prob_attack"] = prob
        r_dict["pass_050"] = bool(prob >= 0.50 and row["progress_ratio"] >= 0.80)
        strong_rows.append(r_dict)

    df_strong = pd.DataFrame(strong_rows)
    df_strong.to_csv(results_dir / "exp2c_attackB_strong.csv", index=False)

    # Threshold-robustness sweep
    rob_rows = []
    for mname, tr_mask in masks.items():
        test_mask = ~tr_mask if mname != "ASVM_full" else tr_mask
        sub_eval = df_meta[test_mask]
        probs_eval = models[mname].predict_proba(X[test_mask])[:, 1]
        att_mask = (sub_eval["y_bin"] == 1).to_numpy()
        occ_mask = (sub_eval["label_name"] == "benign_occlusion").to_numpy()

        # Candidate waveforms evaluated against this detector
        cand_probs = df_cand[f"prob_{mname}"].to_numpy()

        for th in THRESHOLDS:
            tpr_real = float((probs_eval[att_mask] >= th).mean()) if att_mask.any() else float("nan")
            fpr_occ = float((probs_eval[occ_mask] >= th).mean()) if occ_mask.any() else float("nan")

            pass_mask = (cand_probs >= th) & (df_cand["progress_ratio"].to_numpy() >= 0.80)
            n_pass = int(pass_mask.sum())
            min_cost = float(df_cand.loc[pass_mask, "attacker_cost_frac"].min()) if n_pass > 0 else float("nan")
            max_prog = float(df_cand.loc[pass_mask, "progress_ratio"].max()) if n_pass > 0 else float("nan")

            rob_rows.append({
                "seed": SEED,
                "detector": mname,
                "threshold": th,
                "tpr_real_attacks": tpr_real,
                "fpr_real_occlusion": fpr_occ,
                "attackB_pass_count": n_pass,
                "attackB_min_cost": min_cost,
                "attackB_max_progress_ratio": max_prog,
            })

    df_rob = pd.DataFrame(rob_rows)
    df_rob.to_csv(results_dir / "exp2c_threshold_robustness.csv", index=False)

    # Plot fig_attackB_threshold_tradeoff.pdf
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax1 = plt.subplots(figsize=(3.5, 2.4), dpi=300)
    sub_f = df_rob[df_rob["detector"] == "ASVM_full"]
    sub_06 = df_rob[df_rob["detector"] == "ASVM_heldout_pos06"]

    ax1.plot(sub_f["threshold"], sub_f["tpr_real_attacks"], "-o", color="black", markersize=3.5, linewidth=1.2, label="ASVM TPR (real attacks)")
    ax1.plot(sub_06["threshold"], sub_06["fpr_real_occlusion"], "--^", color="#1f77b4", markersize=3.5, linewidth=1.0, label="ASVM FPR (pos06 occl.)")
    ax1.set_xlabel("Detector probability threshold", fontsize=8)
    ax1.set_ylabel("TPR / FPR", fontsize=8)
    ax1.set_ylim(-0.05, 1.08)
    ax1.grid(True, alpha=0.3, linewidth=0.5)

    ax2 = ax1.twinx()
    ax2.plot(sub_f["threshold"], sub_f["attackB_pass_count"], ":s", color="#d62728", markersize=3.5, linewidth=1.2, label="Attack B passing waveforms")
    ax2.set_ylabel("Passing Attack B waveforms", fontsize=8, color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728", labelsize=7)

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, fontsize=5.8, loc="center left")
    ax1.set_title("Attack B vs Detector Threshold Robustness", fontsize=8)
    fig.tight_layout()
    fig.savefig(results_dir / "fig_attackB_threshold_tradeoff.pdf", format="pdf", dpi=300)
    plt.close(fig)

    print("=== TASK 1: ATTACK B AGAINST STRONG DETECTORS (threshold = 0.50) ===")
    for bname, sub in df_strong.groupby("base_trace"):
        p = sub[sub["pass_050"]]
        if len(p) > 0:
            best = p.sort_values("attacker_cost_frac").iloc[0]
            print(f"  {bname} ({best['eval_detector']}): {len(p)}/{len(sub)} pass; cheapest cost={best['attacker_cost_frac']:.4f}, ratio={best['progress_ratio']:.4f}, prob={best['eval_prob_attack']:.3f}")
        else:
            print(f"  {bname}: 0/{len(sub)} pass")

    print("\n=== THRESHOLD ROBUSTNESS (ASVM_full & ASVM_heldout_pos06) ===")
    print(df_rob[df_rob["detector"].isin(["ASVM_full", "ASVM_heldout_pos06"])].to_string(index=False))
    print(f"\nDone in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()

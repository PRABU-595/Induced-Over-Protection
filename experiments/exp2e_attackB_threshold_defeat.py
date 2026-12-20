"""Final Check: Is Attack B defeatable by raising the detector threshold?

Re-optimises the Attack B physical-waveform search (modulate only I_harvest,
device progress_ratio >= 0.80, no feature editing) to maximise detector attack
probability (target >= 0.90) against strong ASVM detectors (pos06, pos13 held
in training), and identifies the defender's best operating threshold maximising
(real-attack TPR - Attack B pass-rate).

Outputs:
  results/exp2e_attackB_threshold_defeat.csv
  results/exp2e_defender_best_threshold.csv
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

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
THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]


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

    bases = []
    for pos in ["pos06", "pos13", "pos16"]:
        rec = next(d for d in dataset if d["domain"] == "eth_solar" and d["group"] == pos and d["label_name"] == "benign")
        bases.append((f"ETH_Solar_{pos}", rec["i_base"], rec["benign_loops"]))
    rf2 = next(d for d in dataset if d["domain"] == "mementos_rf" and d["group"] == "rf_trace_2" and d["y_bin"] == 0)
    bases.append(("Mementos_RF_Trace2", rf2["i_base"], rf2["benign_loops"]))

    # Expanded search targeting prob >= 0.90 while keeping progress_ratio >= 0.80
    shapes = ["square", "burst", "sine"]
    periods = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
    duties = [0.75, 0.80, 0.85, 0.90, 0.95, 0.97]
    depths = [0.2, 0.4, 0.6, 0.8, 1.0]

    tasks = []
    for bname, i_b, b_loops in bases:
        for sh in shapes:
            for p in periods:
                for d in duties:
                    if sh == "sine" and d != 0.75:
                        continue
                    for dep in depths:
                        tasks.append((bname, i_b, b_loops, sh, p, d, dep))

    print(f"Searching {len(tasks)} expanded Attack B waveforms targeting prob >= 0.90...")
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(_eval_attack_b_candidate, tasks))

    X_cand = np.vstack([r.pop("features") for r in results])
    df_cand = pd.DataFrame(results)
    for mname, mdl in models.items():
        df_cand[f"prob_{mname}"] = mdl.predict_proba(X_cand)[:, 1]

    # Map each base trace to its strong detector
    eval_probs = []
    eval_dets = []
    for _, row in df_cand.iterrows():
        b = row["base_trace"]
        if b == "ETH_Solar_pos06":
            dn = "ASVM_heldout_pos06"
        elif b == "ETH_Solar_pos13":
            dn = "ASVM_heldout_pos13"
        else:
            dn = "ASVM_full"
        eval_dets.append(dn)
        eval_probs.append(row[f"prob_{dn}"])

    df_cand["eval_detector"] = eval_dets
    df_cand["eval_prob_attack"] = eval_probs
    df_cand["healthy_device"] = df_cand["progress_ratio"] >= 0.80
    df_cand["beats_090"] = df_cand["healthy_device"] & (df_cand["eval_prob_attack"] >= 0.90)
    df_cand.to_csv(results_dir / "exp2e_attackB_threshold_defeat.csv", index=False)

    print("\n=== 1. MAX ACHIEVABLE PROBABILITY ON HEALTHY DEVICE (progress_ratio >= 0.80) ===")
    healthy = df_cand[df_cand["healthy_device"]]
    for bname, sub in healthy.groupby("base_trace"):
        top = sub.sort_values("eval_prob_attack", ascending=False).iloc[0]
        n90 = int((sub["eval_prob_attack"] >= 0.90).sum())
        print(
            f"  {bname} ({top['eval_detector']}): max_prob={top['eval_prob_attack']:.4f}, "
            f"n(>=0.90)={n90}/{len(sub)}, at shape={top['shape']}, period={top['period_s']}s, "
            f"duty={top['duty']}, depth={top['depth']}, cost={top['attacker_cost_frac']:.4f}, "
            f"ratio={top['progress_ratio']:.4f}"
        )

    # 2. Defender's best operating point per detector
    best_rows = []
    for mname, tr_mask in masks.items():
        test_mask = ~tr_mask if mname != "ASVM_full" else tr_mask
        sub_eval = df_meta[test_mask]
        probs_eval = models[mname].predict_proba(X[test_mask])[:, 1]
        att_mask = (sub_eval["y_bin"] == 1).to_numpy()
        occ_mask = (sub_eval["label_name"] == "benign_occlusion").to_numpy()
        cand_probs = healthy[f"prob_{mname}"].to_numpy()

        for th in THRESHOLDS:
            tpr = float((probs_eval[att_mask] >= th).mean()) if att_mask.any() else float("nan")
            fpr_occ = float((probs_eval[occ_mask] >= th).mean()) if occ_mask.any() else float("nan")
            pass_rate = float((cand_probs >= th).mean())
            score = tpr - pass_rate
            best_rows.append({
                "seed": SEED,
                "detector": mname,
                "threshold": th,
                "tpr_real_attacks": tpr,
                "attackB_pass_rate": pass_rate,
                "attackB_pass_count": int((cand_probs >= th).sum()),
                "fpr_real_occlusion": fpr_occ,
                "defender_score_tpr_minus_passrate": score,
            })

    df_best = pd.DataFrame(best_rows)
    df_best.to_csv(results_dir / "exp2e_defender_best_threshold.csv", index=False)

    print("\n=== 2. DEFENDER BEST OPERATING POINT (max TPR - Attack B pass-rate) ===")
    for mname, sub in df_best.groupby("detector"):
        best = sub.sort_values("defender_score_tpr_minus_passrate", ascending=False).iloc[0]
        print(
            f"  {mname}: best_thresh={best['threshold']:.2f}, "
            f"real_TPR={best['tpr_real_attacks']:.4f}, "
            f"attackB_pass_rate={best['attackB_pass_rate']:.4f} ({int(best['attackB_pass_count'])}/{len(healthy)}), "
            f"occ_FPR={best['fpr_real_occlusion']:.4f}, "
            f"score={best['defender_score_tpr_minus_passrate']:.4f}"
        )

    print(f"\nDone in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()

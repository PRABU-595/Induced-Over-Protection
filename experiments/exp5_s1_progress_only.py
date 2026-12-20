"""Experiment 5 (S1): Progress-Only Baseline vs Full Four-Class Classifier.

Evaluates a progress-only detector (using ONLY ground-truth adequacy features:
loops_per_boot, committed_snaps_per_loop, active_energy_frac,
failed_snaps_per_boot, loops_per_hr — NO V/I sliding-window statistics and
NO binary ASVM probability) head-to-head against Ours_Linear on:
  1. 6-position ETH LOPO (+ cross-domain RF)
  2. Strong-to-weak attack mix (benign, occlusion, scarcity, livelock,
     attackA_full, attackA_med, attackA_mild, attackB, low_rate_sine)

Output: results/exp5_progress_only.csv
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import params
from detect.classifiers import build_4class_classifiers, build_binary_baselines, fit_binary_model
from detect.features import extract_ondevice_features
from experiments.exp2_detection import CLASS_NAMES, _simulate_4class_from_base
from experiments.exp2a_gate import DT_S, ETH_POSITIONS, _load_mementos_windows
from experiments.exp2d_6pos_lopo import ALL_ETH_POSITIONS, _load_6pos_eth_windows
from experiments.exp2f_attackmix_threshold_tradeoff import _eval_spectrum_on_base

SEED = params.DEFAULT_SEED


def extract_progress_only_features(res: object, dur_s: float) -> np.ndarray:
    """Extract 5 pure progress/adequacy features (NO V/I window stats)."""
    boots = max(1, res.num_restores)
    loops = res.completed_loops
    loops_per_boot = float(loops) / boots
    snaps_per_loop = float(res.committed_snapshots) / max(1, loops)
    failed_per_boot = float(res.failed_snapshots) / boots
    active_energy_frac = float(res.e_active_total) / max(1e-12, res.e_consumed_total)
    loops_per_hr = float(loops) * (3600.0 / max(1e-6, dur_s))
    return np.array([
        loops_per_boot,
        snaps_per_loop,
        failed_per_boot,
        active_energy_frac,
        loops_per_hr,
    ], dtype=float)


def main() -> None:
    t0 = time.perf_counter()
    results_dir = ROOT / "results"
    eth_recs = _load_6pos_eth_windows(max_per_pos=40)
    rf_recs = _load_mementos_windows()
    raw_recs = eth_recs + rf_recs

    print(f"Simulating 4-class dataset across {len(raw_recs)} real windows...")
    with ProcessPoolExecutor() as pool:
        nested = list(pool.map(_simulate_4class_from_base, raw_recs))
    ds = [item for sub in nested for item in sub]

    df_meta = pd.DataFrame([
        {
            "domain": d["domain"],
            "group": d["group"],
            "is_occlusion": d["is_occlusion"],
            "y_4": d["y_4"],
            "y_bin": d["y_bin"],
            "dur_s": len(d["res"].mode_trace) * DT_S,
        }
        for d in ds
    ])
    X52 = np.vstack([d["feat52"] for d in ds])
    X_prog = np.vstack([
        extract_progress_only_features(d["res"], df_meta.iloc[i]["dur_s"])
        for i, d in enumerate(ds)
    ])
    y4 = df_meta["y_4"].to_numpy(dtype=int)
    ybin = df_meta["y_bin"].to_numpy(dtype=int)

    rows = []
    # 1. 6-Position LOPO + Cross-Domain RF
    splits = [(f"LOOCV_{pos}", (df_meta["domain"] == "eth_solar") & (df_meta["group"] == pos)) for pos in ALL_ETH_POSITIONS]
    splits.append(("cross_domain_RF", df_meta["domain"] == "mementos_rf"))

    for sname, test_mask in splits:
        if not test_mask.any():
            continue
        train_mask = ~test_mask
        asvm = build_binary_baselines(SEED)["ASVM"]
        fit_binary_model("ASVM", asvm, X52[train_mask & (y4 != 3)], ybin[train_mask & (y4 != 3)])
        probs = asvm.predict_proba(X52)[:, 1]
        X_full = np.vstack([
            extract_ondevice_features(d["res"], DT_S, float(probs[i]))
            for i, d in enumerate(ds)
        ])

        models = {
            "Ours_Linear_Full15": (build_4class_classifiers(SEED)["Ours_Linear"], X_full),
            "ProgressOnly_Linear": (Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))]), X_prog),
            "ProgressOnly_Tree": (DecisionTreeClassifier(max_depth=4, random_state=SEED), X_prog),
        }

        for mname, (mdl, Xmat) in models.items():
            mdl.fit(Xmat[train_mask], y4[train_mask])
            yp = mdl.predict(Xmat[test_mask])
            yt = y4[test_mask]
            prec, rec, f1, _ = precision_recall_fscore_support(yt, yp, labels=[0, 1, 2, 3], zero_division=0)
            mf1 = float(f1_score(yt, yp, average="macro", zero_division=0))
            sub = df_meta[test_mask].copy()
            sub["pred"] = yp
            occ = sub[sub["is_occlusion"]]
            fpr_occ = float((occ["pred"] != 0).mean()) if len(occ) else float("nan")
            for idx, cname in enumerate(CLASS_NAMES):
                rows.append({
                    "seed": SEED,
                    "eval_suite": "6pos_LOPO_and_RF",
                    "split": sname,
                    "model": mname,
                    "class_name": cname,
                    "precision": float(prec[idx]),
                    "recall": float(rec[idx]),
                    "f1": float(f1[idx]),
                    "macro_f1": mf1,
                    "fpr_benign_occlusion": fpr_occ,
                })

    # 2. Attack-mix comparison (train on full 6-pos+RF standard set, test on spectrum)
    asvm_full = build_binary_baselines(SEED)["ASVM"]
    fit_binary_model("ASVM", asvm_full, X52[y4 != 3], ybin[y4 != 3])
    probs_tr = asvm_full.predict_proba(X52)[:, 1]
    X_full_tr = np.vstack([extract_ondevice_features(d["res"], DT_S, float(probs_tr[i])) for i, d in enumerate(ds)])

    full_clf = build_4class_classifiers(SEED)["Ours_Linear"]
    full_clf.fit(X_full_tr, y4)
    prog_lin = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])
    prog_lin.fit(X_prog, y4)
    prog_tree = DecisionTreeClassifier(max_depth=4, random_state=SEED)
    prog_tree.fit(X_prog, y4)

    eval_bases = []
    for pos in ETH_POSITIONS:
        eval_bases.extend([r for r in eth_recs if r["group"] == pos and r["label_name"] == "benign"][:15])
    eval_bases.extend(rf_recs)
    with ProcessPoolExecutor() as pool:
        nested_sp = list(pool.map(_eval_spectrum_on_base, eval_bases))
    sp_ds = [item for sub in nested_sp for item in sub]

    X52_sp = np.vstack([d["feat52"] for d in sp_ds])
    probs_sp = asvm_full.predict_proba(X52_sp)[:, 1]
    X_full_sp = np.vstack([extract_ondevice_features(d["res"], DT_S, float(probs_sp[i])) for i, d in enumerate(sp_ds)])
    X_prog_sp = np.vstack([extract_progress_only_features(d["res"], len(d["res"].mode_trace) * DT_S) for d in sp_ds])

    sp_preds = {
        "Ours_Linear_Full15": full_clf.predict(X_full_sp),
        "ProgressOnly_Linear": prog_lin.predict(X_prog_sp),
        "ProgressOnly_Tree": prog_tree.predict(X_prog_sp),
    }
    sp_rows = []
    for mname, preds in sp_preds.items():
        for i, d in enumerate(sp_ds):
            c_pred = CLASS_NAMES[int(preds[i])]
            sp_rows.append({
                "model": mname,
                "attack_variant": d["attack_variant"],
                "true_family": d["true_family"],
                "progress_harm": d["progress_harm"],
                "pred_class": c_pred,
                "caught_as_genuine_attack": c_pred in ("livelock", "threshold_induction"),
                "classified_attackB_or_benign": c_pred in ("benign", "mitigation_induction"),
            })
    df_sp = pd.DataFrame(sp_rows)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(results_dir / "exp5_progress_only.csv", index=False)

    print("\n=== S1: 6-POS LOPO MEAN MACRO-F1 & OCCLUSION FPR ===")
    loocv = df_out[df_out["split"].str.startswith("LOOCV_")]
    print(loocv.groupby("model")[["macro_f1", "fpr_benign_occlusion"]].mean().round(4).to_string())

    print("\n=== S1: 6-POS LOPO PER-CLASS F1 (MEAN) ===")
    print(loocv.pivot_table(index="class_name", columns="model", values="f1", aggfunc="mean").round(4).to_string())

    print("\n=== S1: CROSS-DOMAIN RF MACRO-F1 ===")
    rf_sub = df_out[df_out["split"] == "cross_domain_RF"]
    print(rf_sub.groupby("model")["macro_f1"].mean().round(4).to_string())

    print("\n=== S1: ATTACK MIX DETECTION (caught_as_genuine_attack) ===")
    print(df_sp.pivot_table(index="attack_variant", columns="model", values="caught_as_genuine_attack", aggfunc="mean").round(3).to_string())

    print(f"\nDone in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()

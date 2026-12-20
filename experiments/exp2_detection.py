"""Experiment 2: Four-Class Detection (Phase 2, Part 2).

Four-class discrimination:
  0: benign (includes real ETH Zurich occlusions as hard negatives)
  1: livelock
  2: threshold_induction (Attack A)
  3: mitigation_induction (Attack B)

Evaluated via Leave-One-Position-Out across ETH Zurich (pos16, pos06, pos13)
and cross-domain on Mementos 1-kHz RFID traces (excluding Trace 3).
"""

from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import params
from detect.classifiers import (
    build_4class_classifiers,
    build_binary_baselines,
    estimate_ondevice_energy_uJ,
    fit_binary_model,
    predict_binary_model,
)
from detect.features import extract_52_features, extract_ondevice_features
from detect.livelock_counter import predict_livelock_counter
from experiments.exp2a_gate import (
    C_DEV,
    DT_S,
    ETH_POSITIONS,
    STATE_DEV,
    _load_eth_windows,
    _load_mementos_windows,
    _make_sim,
    _modulate_supply,
)
from sim.attacks import apply_threshold_induction, make_livelock_hook


SEED = params.DEFAULT_SEED
CLASS_NAMES = ["benign", "livelock", "threshold_induction", "mitigation_induction"]


def _simulate_4class_from_base(rec: dict) -> list[dict]:
    """Simulate all 4 classes from one real benign/occlusion trace."""
    i_base = rec["i_trace"]
    out = []

    # 0: benign (or benign_occlusion)
    dev_b = _make_sim("adaptive")
    res_b = dev_b.run(i_base, i_base_trace=i_base, record_trace=True, record_stride=1)
    if res_b.completed_loops == 0:
        return []

    out.append({
        "domain": rec["domain"],
        "group": rec["group"],
        "is_occlusion": rec["label_name"] == "benign_occlusion",
        "class_name": "benign",
        "y_4": 0,
        "y_bin": 0,
        "feat52": extract_52_features(res_b.v_trace, i_base, DT_S, params.V_MIN, params.V_R),
        "res": res_b,
        "constructed_baseline_livelock_counter": predict_livelock_counter(res_b),
    })

    # 1: livelock (on working static_margin)
    e_snap = STATE_DEV * params.E_WRITE_BYTE
    exact_m = math.sqrt(params.V_MIN ** 2 + 2.0 * e_snap / C_DEV) - params.V_MIN
    m = round(exact_m * 0.95, 4)
    dev_ll_b = _make_sim("static", static_margin=m, delta=0.01)
    res_ll_b = dev_ll_b.run(i_base, i_base_trace=i_base)
    if res_ll_b.completed_loops > 0:
        dev_ll = _make_sim("static", static_margin=m, delta=0.01)
        res_ll = dev_ll.run(
            i_base,
            i_base_trace=i_base,
            reactive_hook=make_livelock_hook(("restoring", "active", "snapshotting")),
            record_trace=True,
            record_stride=1,
        )
        i_ll = np.array([
            0.0 if mode in ("restoring", "active", "snapshotting") else float(i_base[idx])
            for idx, mode in enumerate(res_ll.mode_trace)
        ])
        out.append({
            "domain": rec["domain"],
            "group": rec["group"],
            "is_occlusion": False,
            "class_name": "livelock",
            "y_4": 1,
            "y_bin": 1,
            "feat52": extract_52_features(res_ll.v_trace, i_ll, DT_S, params.V_MIN, params.V_R),
            "res": res_ll,
            "constructed_baseline_livelock_counter": predict_livelock_counter(res_ll),
        })

    # 2: threshold_induction (Attack A)
    i_att_a = apply_threshold_induction(i_base, DT_S, period_s=0.2, duty=0.2, depth=1.0)
    dev_a = _make_sim("adaptive")
    res_a = dev_a.run(i_att_a, i_base_trace=i_base, record_trace=True, record_stride=1)
    if res_a.committed_snapshots > 0:
        out.append({
            "domain": rec["domain"],
            "group": rec["group"],
            "is_occlusion": False,
            "class_name": "threshold_induction",
            "y_4": 2,
            "y_bin": 1,
            "feat52": extract_52_features(res_a.v_trace, i_att_a, DT_S, params.V_MIN, params.V_R),
            "res": res_a,
            "constructed_baseline_livelock_counter": predict_livelock_counter(res_a),
        })

    # 3: mitigation_induction (Attack B: physically-realisable Gate-passing waveform)
    if rec["domain"] == "eth_solar":
        i_att_b = _modulate_supply(i_base, DT_S, shape="square", period_s=0.02, duty=0.90, depth=0.40)
    else:
        i_att_b = _modulate_supply(i_base, DT_S, shape="square", period_s=0.20, duty=0.95, depth=1.00)
    dev_m = _make_sim("adaptive")
    res_m = dev_m.run(i_att_b, i_base_trace=i_base, record_trace=True, record_stride=1)
    if res_m.completed_loops > 0:
        out.append({
            "domain": rec["domain"],
            "group": rec["group"],
            "is_occlusion": False,
            "class_name": "mitigation_induction",
            "y_4": 3,
            "y_bin": 1,
            "feat52": extract_52_features(res_m.v_trace, i_att_b, DT_S, params.V_MIN, params.V_R),
            "res": res_m,
            "constructed_baseline_livelock_counter": predict_livelock_counter(res_m),
        })

    return out


def plot_confusion_matrix(cm: np.ndarray, out_path: Path) -> None:
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(3.5, 2.8), dpi=300)
    cm_norm = cm.astype(float) / np.maximum(1, cm.sum(axis=1, keepdims=True))
    im = ax.imshow(cm_norm, cmap="Greys", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Row-normalised rate", fontsize=7)
    cbar.ax.tick_params(labelsize=7)

    short_labels = ["Benign\n(+occl.)", "Livelock", "Attack A\n(thresh.)", "Attack B\n(mitig.)"]
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(short_labels, fontsize=6.5)
    ax.set_yticks(np.arange(4))
    ax.set_yticklabels(short_labels, fontsize=6.5)
    ax.set_xlabel("Predicted class", fontsize=8)
    ax.set_ylabel("True class", fontsize=8)
    ax.set_title("LOOCV 4-Class Confusion Matrix (Real ETH Solar)", fontsize=7.5)

    for i in range(4):
        for j in range(4):
            val = cm_norm[i, j]
            cnt = cm[i, j]
            color = "white" if val > 0.55 else "black"
            ax.text(j, i, f"{cnt}\n({val*100:.0f}%)", ha="center", va="center", color=color, fontsize=6)

    fig.tight_layout()
    fig.savefig(out_path, format="pdf", dpi=300)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    eth_recs = _load_eth_windows(max_per_pos=40)
    rf_recs = _load_mementos_windows()
    raw_recs = eth_recs + rf_recs

    print(f"Simulating 4 classes across {len(raw_recs)} real base windows...")
    with ProcessPoolExecutor() as pool:
        nested = list(pool.map(_simulate_4class_from_base, raw_recs))
    dataset = [item for sub in nested for item in sub]
    print(f"Total 4-class windows: {len(dataset)}")

    df_meta = pd.DataFrame([
        {
            "domain": d["domain"],
            "group": d["group"],
            "is_occlusion": d["is_occlusion"],
            "class_name": d["class_name"],
            "y_4": d["y_4"],
            "y_bin": d["y_bin"],
            "constructed_baseline_livelock_counter": d["constructed_baseline_livelock_counter"],
        }
        for d in dataset
    ])
    X52 = np.vstack([d["feat52"] for d in dataset])
    y4 = df_meta["y_4"].to_numpy(dtype=int)
    y_bin = df_meta["y_bin"].to_numpy(dtype=int)

    # Splits: 3 ETH LOOCV folds + 1 cross-domain RF fold
    splits = [(f"LOOCV_{pos}", (df_meta["domain"] == "eth_solar") & (df_meta["group"] == pos)) for pos in ETH_POSITIONS]
    splits.append(("cross_domain_RF", df_meta["domain"] == "mementos_rf"))

    metric_rows = []
    baseline_rows = []
    loocv_y_true = []
    loocv_y_pred_dt = []

    for split_name, test_mask in splits:
        train_mask = ~test_mask

        # Binary baselines trained ONLY on benign vs (livelock + threshold_induction),
        # never on mitigation_induction (Attack B)
        bin_train_mask = train_mask & (y4 != 3)
        bin_models = build_binary_baselines(SEED)
        for bname, bmdl in bin_models.items():
            fit_binary_model(bname, bmdl, X52[bin_train_mask], y_bin[bin_train_mask])
            bpred = predict_binary_model(bname, bmdl, X52[test_mask])

            sub = df_meta[test_mask].copy()
            sub["pred"] = bpred
            occ = sub[sub["is_occlusion"]]
            baseline_rows.append({
                "seed": SEED,
                "split": split_name,
                "baseline": bname,
                "recall_livelock": float((sub[sub["y_4"] == 1]["pred"] == 1).mean()) if (sub["y_4"] == 1).any() else float("nan"),
                "recall_threshold_induction": float((sub[sub["y_4"] == 2]["pred"] == 1).mean()) if (sub["y_4"] == 2).any() else float("nan"),
                "recall_mitigation_induction": float((sub[sub["y_4"] == 3]["pred"] == 1).mean()) if (sub["y_4"] == 3).any() else float("nan"),
                "fpr_benign_all": float((sub[sub["y_4"] == 0]["pred"] == 1).mean()),
                "fpr_benign_occlusion": float((occ["pred"] == 1).mean()) if len(occ) else float("nan"),
            })

        # Constructed livelock counter baseline
        sub_ll = df_meta[test_mask]
        occ_ll = sub_ll[sub_ll["is_occlusion"]]
        baseline_rows.append({
            "seed": SEED,
            "split": split_name,
            "baseline": "constructed_baseline_livelock_counter",
            "recall_livelock": float((sub_ll[sub_ll["y_4"] == 1]["constructed_baseline_livelock_counter"] == 1).mean()) if (sub_ll["y_4"] == 1).any() else float("nan"),
            "recall_threshold_induction": float((sub_ll[sub_ll["y_4"] == 2]["constructed_baseline_livelock_counter"] == 1).mean()) if (sub_ll["y_4"] == 2).any() else float("nan"),
            "recall_mitigation_induction": float((sub_ll[sub_ll["y_4"] == 3]["constructed_baseline_livelock_counter"] == 1).mean()) if (sub_ll["y_4"] == 3).any() else float("nan"),
            "fpr_benign_all": float((sub_ll[sub_ll["y_4"] == 0]["constructed_baseline_livelock_counter"] == 1).mean()),
            "fpr_benign_occlusion": float((occ_ll["constructed_baseline_livelock_counter"] == 1).mean()) if len(occ_ll) else float("nan"),
        })

        # Get ASVM probability for on-device disagreement feature
        asvm = bin_models["ASVM"]
        asvm_probs = asvm.predict_proba(X52)[:, 1]
        X_ondev = np.vstack([
            extract_ondevice_features(d["res"], DT_S, float(asvm_probs[i]))
            for i, d in enumerate(dataset)
        ])

        clfs = build_4class_classifiers(SEED)
        for cname, clf in clfs.items():
            clf.fit(X_ondev[train_mask], y4[train_mask])
            ypred = clf.predict(X_ondev[test_mask])
            ytrue = y4[test_mask]

            if split_name.startswith("LOOCV_") and cname == "Ours_DecisionTree":
                loocv_y_true.extend(ytrue.tolist())
                loocv_y_pred_dt.extend(ypred.tolist())

            prec, rec, f1, _ = precision_recall_fscore_support(
                ytrue, ypred, labels=[0, 1, 2, 3], zero_division=0
            )
            macro_f1 = float(f1_score(ytrue, ypred, average="macro", zero_division=0))

            sub_c = df_meta[test_mask].copy()
            sub_c["pred"] = ypred
            occ_c = sub_c[sub_c["is_occlusion"]]
            fpr_occ = float((occ_c["pred"] != 0).mean()) if len(occ_c) else float("nan")
            fpr_ben = float((sub_c[sub_c["y_4"] == 0]["pred"] != 0).mean())

            for idx, cls_name in enumerate(CLASS_NAMES):
                metric_rows.append({
                    "seed": SEED,
                    "split": split_name,
                    "model": cname,
                    "class_name": cls_name,
                    "precision": float(prec[idx]),
                    "recall": float(rec[idx]),
                    "f1": float(f1[idx]),
                    "macro_f1": macro_f1,
                    "fpr_benign_all": fpr_ben,
                    "fpr_benign_occlusion": fpr_occ,
                })

    df_metrics = pd.DataFrame(metric_rows)
    df_metrics.to_csv(results_dir / "exp2_detection_metrics.csv", index=False)

    df_base = pd.DataFrame(baseline_rows)
    df_base.to_csv(results_dir / "exp2_baseline_recall.csv", index=False)

    cm = confusion_matrix(loocv_y_true, loocv_y_pred_dt, labels=[0, 1, 2, 3])
    df_cm = pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES)
    df_cm.to_csv(results_dir / "exp2_confusion_matrix.csv")
    plot_confusion_matrix(cm, results_dir / "fig_confusion_matrix.pdf")

    cost_rows = []
    for mname in ["Ours_DecisionTree", "Ours_Linear", "Ours_RF10", "ASVM_52feat"]:
        est = estimate_ondevice_energy_uJ(mname)
        est["model"] = mname
        cost_rows.append(est)
    df_cost = pd.DataFrame(cost_rows)
    df_cost.to_csv(results_dir / "exp2_ondevice_cost.csv", index=False)

    print("\n=== BASELINE RECALL SUMMARY (Mean across LOOCV ETH folds) ===")
    loocv_b = df_base[df_base["split"].str.startswith("LOOCV_")]
    print(loocv_b.groupby("baseline")[["recall_livelock", "recall_threshold_induction", "recall_mitigation_induction", "fpr_benign_occlusion"]].mean().round(3).to_string())

    print("\n=== 4-CLASS CLASSIFIER SUMMARY (Mean across LOOCV ETH folds) ===")
    loocv_m = df_metrics[df_metrics["split"].str.startswith("LOOCV_")]
    print(loocv_m.groupby(["model", "class_name"])[["precision", "recall", "f1"]].mean().round(3).to_string())
    print("\nMacro-F1 & Occlusion FPR (LOOCV ETH mean):")
    print(loocv_m.groupby("model")[["macro_f1", "fpr_benign_all", "fpr_benign_occlusion"]].mean().round(3).to_string())

    print("\n=== CROSS-DOMAIN RF TEST ===")
    rf_m = df_metrics[df_metrics["split"] == "cross_domain_RF"]
    print(rf_m.groupby("model")[["macro_f1", "fpr_benign_all"]].mean().round(3).to_string())

    print("\n=== ON-DEVICE ENERGY COST (MSP430FR5969 @ 8 MHz, 3.0 V) ===")
    print(df_cost.to_string(index=False))
    print(f"\nDone in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()

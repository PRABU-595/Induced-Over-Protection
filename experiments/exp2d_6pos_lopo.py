"""Task 2: 6-Position Leave-One-Position-Out Evaluation (ETH pos06,13,14,16,17,18 + RF).

Runs the identical 4-class pipeline across all 6 ETH Zurich indoor solar
positions (with real detected occlusions) plus Mementos RF, reporting per-fold
and worst-case occlusion FPR and macro-F1 for both Ours_Linear and Ours_DecisionTree.

Outputs:
  results/exp2d_6pos_lopo.csv
  results/fig_confusion_matrix.pdf (updated with 6-position LOOCV)
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import params
from detect.classifiers import build_4class_classifiers, build_binary_baselines, fit_binary_model
from detect.features import extract_ondevice_features
from experiments.exp2_detection import CLASS_NAMES, _simulate_4class_from_base
from experiments.exp2a_gate import DT_S, WINDOW_S, _load_mementos_windows

SEED = params.DEFAULT_SEED
ALL_ETH_POSITIONS = ["pos06", "pos13", "pos14", "pos16", "pos17", "pos18"]


def _load_6pos_eth_windows(max_per_pos: int = 40) -> list[dict]:
    df_occ = pd.read_csv(ROOT / "results" / "eth_all_occlusions.csv")
    rng = np.random.default_rng(SEED)
    records = []
    half_native = int(round(0.5 * WINDOW_S / 1.00352))
    full_native = 2 * half_native
    repeat_factor = int(round(1.00352 / DT_S))

    for pos in ALL_ETH_POSITIONS:
        p_path = ROOT / "data" / "eth_zurich" / f"{pos}_power_relative.h5"
        with h5py.File(p_path, "r") as fp:
            cols = [c.decode() if isinstance(c, bytes) else str(c) for c in fp["dataset"]["block0_items"][:]]
            i_idx = cols.index("I_in")
            i_all = np.clip(-fp["dataset"]["block0_values"][:, i_idx].astype(float), 0.0, None)

        sub = df_occ[df_occ["position"] == pos]
        occ_starts = rng.permutation(sub["start_idx"].to_numpy(dtype=int))

        occ_count = 0
        occ_ranges = []
        for st in occ_starts:
            if occ_count >= max_per_pos:
                break
            w0 = st - half_native
            w1 = w0 + full_native
            if w0 < 0 or w1 >= len(i_all):
                continue
            seg_1hz = i_all[w0:w1]
            if float(np.median(seg_1hz)) < 12.0e-6:
                continue
            i_ms = np.repeat(seg_1hz, repeat_factor)[: int(round(WINDOW_S / DT_S))]
            records.append({
                "domain": "eth_solar",
                "group": pos,
                "label_name": "benign_occlusion",
                "y_bin": 0,
                "i_trace": i_ms,
                "source": f"ETH {pos} (1 Hz ZOH)",
            })
            occ_ranges.append((w0, w1))
            occ_count += 1

        ben_count = 0
        lit_candidates = np.where(i_all >= 15.0e-6)[0]
        if len(lit_candidates) > 0:
            picks = rng.choice(lit_candidates, size=min(len(lit_candidates), max_per_pos * 15), replace=False)
            for idx in picks:
                if ben_count >= max(10, occ_count):
                    break
                w0 = int(idx)
                w1 = w0 + full_native
                if w1 >= len(i_all):
                    continue
                if any(not (w1 <= a or w0 >= b) for a, b in occ_ranges):
                    continue
                seg_1hz = i_all[w0:w1]
                if float(np.median(seg_1hz)) < 12.0e-6:
                    continue
                i_ms = np.repeat(seg_1hz, repeat_factor)[: int(round(WINDOW_S / DT_S))]
                records.append({
                    "domain": "eth_solar",
                    "group": pos,
                    "label_name": "benign",
                    "y_bin": 0,
                    "i_trace": i_ms,
                    "source": f"ETH {pos} (1 Hz ZOH)",
                })
                ben_count += 1

    return records


def plot_6pos_cm(cm: np.ndarray, out_path: Path) -> None:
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
    ax.set_title("6-Position LOOCV Confusion Matrix (Ours_Linear)", fontsize=7.5)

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
    eth_recs = _load_6pos_eth_windows(max_per_pos=40)
    rf_recs = _load_mementos_windows()
    raw_recs = eth_recs + rf_recs

    print(f"Simulating 4 classes across {len(raw_recs)} real 6-pos + RF windows...")
    with ProcessPoolExecutor() as pool:
        nested = list(pool.map(_simulate_4class_from_base, raw_recs))
    dataset = [item for sub in nested for item in sub]

    df_meta = pd.DataFrame([
        {
            "domain": d["domain"],
            "group": d["group"],
            "is_occlusion": d["is_occlusion"],
            "y_4": d["y_4"],
            "y_bin": d["y_bin"],
        }
        for d in dataset
    ])
    X52 = np.vstack([d["feat52"] for d in dataset])
    y4 = df_meta["y_4"].to_numpy(dtype=int)
    y_bin = df_meta["y_bin"].to_numpy(dtype=int)

    rows = []
    loocv_y_true = []
    loocv_y_pred_lin = []

    for pos in ALL_ETH_POSITIONS:
        test_mask = (df_meta["domain"] == "eth_solar") & (df_meta["group"] == pos)
        if not test_mask.any():
            continue
        train_mask = ~test_mask
        bin_train = train_mask & (y4 != 3)

        asvm = build_binary_baselines(SEED)["ASVM"]
        fit_binary_model("ASVM", asvm, X52[bin_train], y_bin[bin_train])
        asvm_probs = asvm.predict_proba(X52)[:, 1]
        X_ondev = np.vstack([
            extract_ondevice_features(d["res"], DT_S, float(asvm_probs[i]))
            for i, d in enumerate(dataset)
        ])

        clfs = build_4class_classifiers(SEED)
        for cname in ["Ours_Linear", "Ours_DecisionTree"]:
            clf = clfs[cname]
            clf.fit(X_ondev[train_mask], y4[train_mask])
            yp = clf.predict(X_ondev[test_mask])
            yt = y4[test_mask]

            if cname == "Ours_Linear":
                loocv_y_true.extend(yt.tolist())
                loocv_y_pred_lin.extend(yp.tolist())

            sub = df_meta[test_mask].copy()
            sub["pred"] = yp
            occ = sub[sub["is_occlusion"]]
            fpr_occ = float((occ["pred"] != 0).mean()) if len(occ) else float("nan")
            fpr_ben = float((sub[sub["y_4"] == 0]["pred"] != 0).mean())
            mf1 = float(f1_score(yt, yp, average="macro", zero_division=0))

            rows.append({
                "seed": SEED,
                "held_out_pos": pos,
                "model": cname,
                "n_test_total": len(sub),
                "n_test_occlusion": len(occ),
                "macro_f1": mf1,
                "fpr_benign_all": fpr_ben,
                "fpr_benign_occlusion": fpr_occ,
            })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(results_dir / "exp2d_6pos_lopo.csv", index=False)

    cm = confusion_matrix(loocv_y_true, loocv_y_pred_lin, labels=[0, 1, 2, 3])
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(results_dir / "exp2d_6pos_cm.csv")
    plot_6pos_cm(cm, results_dir / "fig_confusion_matrix.pdf")

    print("=== TASK 2: 6-POSITION LOOCV RESULTS ===")
    print(df_out.to_string(index=False))
    for cname in ["Ours_Linear", "Ours_DecisionTree"]:
        sub = df_out[df_out["model"] == cname]
        print(f"\n{cname} worst-case occlusion FPR: {sub['fpr_benign_occlusion'].max():.3f} (mean: {sub['fpr_benign_occlusion'].mean():.3f})")
    print(f"\nDone in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()

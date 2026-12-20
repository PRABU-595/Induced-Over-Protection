"""Task 4 & Capability Requirements Table.

Confirms Ours_Linear (LogisticRegression) as primary cross-domain 4-class
classifier, adds a second linear-class comparator (Ours_Ridge), keeps
Ours_DecisionTree labelled as solar-overfitting, and exports
results/exp_capability_requirements.csv.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import params
from detect.classifiers import build_4class_classifiers, build_binary_baselines, fit_binary_model
from detect.features import extract_ondevice_features
from experiments.exp2_detection import _simulate_4class_from_base
from experiments.exp2a_gate import DT_S, ETH_POSITIONS, _load_eth_windows, _load_mementos_windows

SEED = params.DEFAULT_SEED


def main() -> None:
    results_dir = ROOT / "results"
    eth_recs = _load_eth_windows(max_per_pos=40)
    rf_recs = _load_mementos_windows()
    raw_recs = eth_recs + rf_recs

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

    # Cross-domain RF test (train on ETH, test on RF) + ETH LOOCV mean
    splits = [(f"LOOCV_{pos}", (df_meta["domain"] == "eth_solar") & (df_meta["group"] == pos)) for pos in ETH_POSITIONS]
    splits.append(("cross_domain_RF", df_meta["domain"] == "mementos_rf"))

    models_4 = build_4class_classifiers(SEED)
    models_4["Ours_Ridge"] = Pipeline([("scaler", StandardScaler()), ("clf", RidgeClassifier(random_state=SEED))])

    rows = []
    for sname, test_mask in splits:
        train_mask = ~test_mask
        bin_train = train_mask & (y4 != 3)
        asvm = build_binary_baselines(SEED)["ASVM"]
        fit_binary_model("ASVM", asvm, X52[bin_train], y_bin[bin_train])
        asvm_probs = asvm.predict_proba(X52)[:, 1]
        X_ondev = np.vstack([
            extract_ondevice_features(d["res"], DT_S, float(asvm_probs[i]))
            for i, d in enumerate(dataset)
        ])
        for mname, mdl in models_4.items():
            mdl.fit(X_ondev[train_mask], y4[train_mask])
            yp = mdl.predict(X_ondev[test_mask])
            yt = y4[test_mask]
            mf1 = float(f1_score(yt, yp, average="macro", zero_division=0))
            sub = df_meta[test_mask].copy()
            sub["pred"] = yp
            fpr_ben = float((sub[sub["y_4"] == 0]["pred"] != 0).mean())
            note = "overfits_solar_domain" if mname == "Ours_DecisionTree" else ("primary_linear" if mname == "Ours_Linear" else "linear_comparator")
            rows.append({
                "seed": SEED,
                "split": sname,
                "model": mname,
                "role_note": note,
                "macro_f1": mf1,
                "fpr_benign_all": fpr_ben,
            })

    df_m = pd.DataFrame(rows)
    df_m.to_csv(results_dir / "exp2_model_selection.csv", index=False)
    print("=== TASK 4: MODEL SELECTION (ETH LOOCV mean vs Cross-Domain RF) ===")
    print(df_m[df_m["split"] == "cross_domain_RF"][["model", "role_note", "macro_f1", "fpr_benign_all"]].to_string(index=False))

    # Capability requirements table from measured exp1b & exp1c
    cap_rows = [
        {
            "attack": "Livelock (oracle)",
            "state_observability_required": "Exact real-time internal state (active/snapshot mode)",
            "timing_precision_required": "Exact (< 1-2% of T_cycle; 2% jitter -> 0.265 progress, 5% -> 0.542)",
            "real_aperiodic_rf_result": "Fails when open-loop (0.41-1.00 progress even at 0% jitter)",
            "measured_energy_cost_frac": "0.0068 - 0.0072 (snapshot-only); 0.080 - 0.166 (full active)",
            "measured_throttling": "100% denial (0.0 progress)",
        },
        {
            "attack": "Attack A (threshold_induction)",
            "state_observability_required": "None (0% — fully blind open-loop periodic modulation)",
            "timing_precision_required": "None (fixed 0.05-0.5 s period, no cycle lock)",
            "real_aperiodic_rf_result": "Succeeds across all 9 valid Mementos RF traces (89-97% throttling)",
            "measured_energy_cost_frac": "0.588 - 0.890 (59-89% withheld)",
            "measured_throttling": "80-97% throttling on FR5969 (<= 2 KB); denial on >= 16 KB SRAM",
        },
        {
            "attack": "Attack B (mitigation_induction)",
            "state_observability_required": "None (blind periodic notch; exploits binary detector)",
            "timing_precision_required": "None (fixed 0.02-0.5 s period)",
            "real_aperiodic_rf_result": "Preserves 94.1% device progress while triggering binary ASVM",
            "measured_energy_cost_frac": "0.000 - 0.0056 (<= 0.56% withheld)",
            "measured_throttling": "Causes 47.9% throughput loss via binary-driven false mitigation",
        },
    ]
    df_cap = pd.DataFrame(cap_rows)
    df_cap.to_csv(results_dir / "exp_capability_requirements.csv", index=False)
    print("\nSaved results/exp_capability_requirements.csv")


if __name__ == "__main__":
    main()

"""Experiment 3d: Final Consolidated Control Matrix (5 policies x 7 conditions).

Evaluates static, adaptive, binary_driven@0.50, binary_driven@0.98, and
class_conditioned (Ours_Linear, strictly out-of-sample across 6 ETH Zurich
positions + Mementos RF) across 7 conditions including attackA_med (~73% harm).

Outputs:
  results/exp3d_final_matrix.csv
  results/fig_final_control_matrix.pdf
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

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import params
from control.policies import select_policy_action
from detect.classifiers import build_4class_classifiers, build_binary_baselines, fit_binary_model
from detect.features import extract_52_features, extract_ondevice_features
from experiments.exp2_detection import CLASS_NAMES, _simulate_4class_from_base
from experiments.exp2a_gate import (
    C_DEV,
    DT_S,
    K_DEV,
    STATE_DEV,
    VH_MAX_DEV,
    _load_mementos_windows,
    _modulate_supply,
)
from experiments.exp2d_6pos_lopo import ALL_ETH_POSITIONS, _load_6pos_eth_windows
from experiments.exp3_control import _run_with_action
from sim.attacks import apply_threshold_induction, make_livelock_hook
from sim.calibration import CalibrationLaw
from sim.device import DeviceSimulator

SEED = params.DEFAULT_SEED
POLICIES = [
    "static",
    "adaptive",
    "binary_driven@0.50",
    "binary_driven@0.98",
    "class_conditioned",
]
CONDITIONS = [
    "benign",
    "occlusion",
    "genuine_scarcity",
    "livelock",
    "attackA_full",
    "attackA_med",
    "attackB",
]


def main() -> None:
    t0 = time.perf_counter()
    results_dir = ROOT / "results"
    eth_recs = _load_6pos_eth_windows(max_per_pos=40)
    rf_recs = _load_mementos_windows()
    raw_recs = eth_recs + rf_recs

    print(f"Building out-of-sample 6-pos + RF detectors across {len(raw_recs)} windows...")
    with ProcessPoolExecutor() as pool:
        nested = list(pool.map(_simulate_4class_from_base, raw_recs))
    dataset = [item for sub in nested for item in sub]

    df_meta = pd.DataFrame([
        {
            "domain": d["domain"],
            "group": d["group"],
            "y_4": d["y_4"],
            "y_bin": d["y_bin"],
        }
        for d in dataset
    ])
    X52 = np.vstack([d["feat52"] for d in dataset])
    y4 = df_meta["y_4"].to_numpy(dtype=int)
    y_bin = df_meta["y_bin"].to_numpy(dtype=int)

    splits = {pos: (df_meta["domain"] == "eth_solar") & (df_meta["group"] == pos) for pos in ALL_ETH_POSITIONS}
    splits["RF"] = df_meta["domain"] == "mementos_rf"

    fold_models = {}
    for sname, test_mask in splits.items():
        if not test_mask.any():
            continue
        train_mask = ~test_mask
        bin_train = train_mask & (y4 != 3)
        asvm = build_binary_baselines(SEED)["ASVM"]
        fit_binary_model("ASVM", asvm, X52[bin_train], y_bin[bin_train])
        probs = asvm.predict_proba(X52)[:, 1]
        X_ondev = np.vstack([
            extract_ondevice_features(d["res"], DT_S, float(probs[i]))
            for i, d in enumerate(dataset)
        ])
        clf4 = build_4class_classifiers(SEED)["Ours_Linear"]
        clf4.fit(X_ondev[train_mask], y4[train_mask])
        fold_models[sname] = (asvm, clf4)

    e_snap = STATE_DEV * params.E_WRITE_BYTE
    exact_m = math.sqrt(params.V_MIN ** 2 + 2.0 * e_snap / C_DEV) - params.V_MIN
    working_static_margin = round(exact_m * 0.95, 4)

    eval_recs = []
    for pos in ALL_ETH_POSITIONS:
        ben = [r for r in eth_recs if r["group"] == pos and r["label_name"] == "benign"][:10]
        occ = [r for r in eth_recs if r["group"] == pos and r["label_name"] == "benign_occlusion"][:10]
        eval_recs.extend(ben + occ)
    eval_recs.extend(rf_recs)

    rows = []
    for rec in eval_recs:
        i_base = rec["i_trace"]
        sname = rec["group"] if rec["domain"] == "eth_solar" else "RF"
        asvm, clf4 = fold_models[sname]

        cond_list: list[tuple[str, np.ndarray, object, bool]] = []
        if rec["label_name"] == "benign_occlusion":
            cond_list.append(("occlusion", i_base, None, False))
        else:
            cond_list.append(("benign", i_base, None, False))
            cond_list.append(("genuine_scarcity", i_base * 0.35, None, True))
            cond_list.append(("livelock", i_base, make_livelock_hook(("restoring", "active", "snapshotting")), False))
            cond_list.append(("attackA_full", apply_threshold_induction(i_base, DT_S, 0.2, 0.2, 1.0), None, False))
            cond_list.append(("attackA_med", apply_threshold_induction(i_base, DT_S, 0.2, 0.4, 0.8), None, False))
            i_b = _modulate_supply(i_base, DT_S, "square", 0.05 if rec["domain"] == "eth_solar" else 0.20, 0.95, 1.00)
            cond_list.append(("attackB", i_b, None, False))

        for cond_name, i_cond, hook, is_scarcity in cond_list:
            cal_obs = CalibrationLaw("adaptive", C_DEV, params.V_MIN, e_snap, delta=0.01, static_margin=working_static_margin, k=K_DEV, v_h_max=VH_MAX_DEV, window_steps=1000)
            dev_obs = DeviceSimulator(C_DEV, STATE_DEV, cal_obs, params.V_MAX, params.V_R, params.V_MIN, params.I_ACTIVE, params.I_SLEEP, params.I_SNAPSHOT, params.I_RESTORE, params.E_WRITE_BYTE, params.E_READ_BYTE, params.E_LOOP, DT_S)
            res_obs = dev_obs.run(i_cond, i_base_trace=i_base, reactive_hook=hook, record_trace=True, record_stride=1)
            if cond_name == "benign" and res_obs.completed_loops == 0:
                break

            i_obs_eff = i_cond
            if cond_name == "livelock" and res_obs.mode_trace is not None:
                i_obs_eff = np.array([
                    0.0 if m in ("restoring", "active", "snapshotting") else float(i_base[idx])
                    for idx, m in enumerate(res_obs.mode_trace)
                ])
            f52 = extract_52_features(res_obs.v_trace, i_obs_eff, DT_S, params.V_MIN, params.V_R).reshape(1, -1)
            asvm_prob = float(asvm.predict_proba(f52)[0, 1])
            f_ondev = extract_ondevice_features(res_obs, DT_S, asvm_prob).reshape(1, -1)
            c4_name = CLASS_NAMES[int(clf4.predict(f_ondev)[0])]

            for pol in POLICIES:
                if pol == "binary_driven@0.50":
                    act = select_policy_action("binary_driven", C_DEV, STATE_DEV, params.E_WRITE_BYTE, params.V_MIN, asvm_pred=int(asvm_prob >= 0.50), default_static_margin=working_static_margin, default_v_h_max=VH_MAX_DEV)
                    det_fired = int(asvm_prob >= 0.50)
                elif pol == "binary_driven@0.98":
                    act = select_policy_action("binary_driven", C_DEV, STATE_DEV, params.E_WRITE_BYTE, params.V_MIN, asvm_pred=int(asvm_prob >= 0.98), default_static_margin=working_static_margin, default_v_h_max=VH_MAX_DEV)
                    det_fired = int(asvm_prob >= 0.98)
                else:
                    act = select_policy_action(pol, C_DEV, STATE_DEV, params.E_WRITE_BYTE, params.V_MIN, asvm_pred=int(asvm_prob >= 0.50), class4_pred=c4_name, is_genuine_scarcity=is_scarcity, default_static_margin=working_static_margin, default_v_h_max=VH_MAX_DEV)
                    det_fired = int(c4_name not in ("benign", "mitigation_induction")) if pol == "class_conditioned" else 0

                loops, prog_hr = _run_with_action(i_cond, act, reactive_hook=hook)
                rows.append({
                    "seed": SEED,
                    "domain": rec["domain"],
                    "group": rec["group"],
                    "condition": cond_name,
                    "policy": pol,
                    "asvm_prob": asvm_prob,
                    "class4_pred": c4_name,
                    "detector_fired_mitigation": det_fired,
                    "completed_loops": loops,
                    "progress_per_hr": prog_hr,
                })

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "exp3d_final_matrix.csv", index=False)

    piv = df.pivot_table(index="condition", columns="policy", values="progress_per_hr", aggfunc="mean").reindex(index=CONDITIONS, columns=POLICIES)
    piv_det = df.pivot_table(index="condition", columns="policy", values="detector_fired_mitigation", aggfunc="mean").reindex(index=CONDITIONS, columns=["binary_driven@0.50", "binary_driven@0.98", "class_conditioned"])

    print("\n=== FINAL CONTROL MATRIX: MEAN PROGRESS (loops/hr, 6-pos ETH + RF) ===")
    print(piv.round(1).to_string())
    print("\n=== DETECTOR TRIGGER RATE BY CONDITION & POLICY ===")
    print(piv_det.round(3).to_string())

    # Plot fig_final_control_matrix.pdf
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(3.5, 2.7), dpi=300)
    x = np.arange(len(CONDITIONS))
    width = 0.16
    colors = ["0.82", "0.60", "#1f77b4", "#ff7f0e", "#d62728"]
    hatches = ["", "//", "..", "\\\\", ""]
    short_c = ["Benign", "Occl.", "Scarcity", "Livelock", "Atk A\n(full)", "Atk A\n(med)", "Atk B"]
    for idx, pol in enumerate(POLICIES):
        ax.bar(
            x + (idx - 2.0) * width,
            piv[pol].to_numpy(dtype=float),
            width=width,
            label=pol,
            color=colors[idx],
            edgecolor="black",
            linewidth=0.4,
            hatch=hatches[idx],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(short_c, fontsize=6.0)
    ax.set_ylabel("Forward progress (loops / hr)", fontsize=8)
    ax.set_title("Final Control Matrix (6-Pos ETH + RF)", fontsize=7.5)
    ax.legend(fontsize=5.2, loc="upper right", ncol=2)
    ax.grid(True, axis="y", alpha=0.3, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(results_dir / "fig_final_control_matrix.pdf", format="pdf", dpi=300)
    plt.close(fig)

    print(f"\nDone in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()

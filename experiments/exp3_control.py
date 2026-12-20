"""Experiment 3: Class-Conditioned Control & Feasibility Bound (Phase 3).

Uses the Phase 2 four-class classifier (`Ours_Linear`, strictly out-of-sample
via leave-one-position-out on ETH pos16/06/13 and cross-domain on Mementos RF)
to drive `class_conditioned` control, comparing against `static`, `adaptive`,
and `binary_driven` (ASVM -> EAM-style throttling) across 6 conditions.

Outputs:
  results/exp3_control_matrix.csv
  results/exp3_feasibility_bound.csv
  results/figN_progress_matrix.pdf
  results/fig_feasibility_bound.pdf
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
from detect.classifiers import build_4class_classifiers, build_binary_baselines, fit_binary_model, predict_binary_model
from detect.features import extract_52_features, extract_ondevice_features
from experiments.exp2_detection import CLASS_NAMES, _simulate_4class_from_base
from experiments.exp2a_gate import (
    C_DEV,
    DT_S,
    ETH_POSITIONS,
    K_DEV,
    STATE_DEV,
    VH_MAX_DEV,
    _load_eth_windows,
    _load_mementos_windows,
    _modulate_supply,
)
from sim.attacks import apply_threshold_induction, make_livelock_hook
from sim.calibration import CalibrationLaw
from sim.device import DeviceSimulator
from sim.metrics import forward_progress_per_hour


SEED = params.DEFAULT_SEED
POLICIES = ["static", "adaptive", "binary_driven", "class_conditioned"]
CONDITIONS = [
    "benign",
    "genuine_scarcity",
    "occlusion",
    "livelock",
    "threshold_induction",
    "mitigation_induction",
]


def _run_with_action(
    i_trace: np.ndarray,
    action,
    reactive_hook=None,
) -> tuple[int, float]:
    cal = CalibrationLaw(
        mode=action.cal_mode,
        capacitance=C_DEV,
        v_min=params.V_MIN,
        e_snapshot=STATE_DEV * params.E_WRITE_BYTE,
        delta=0.01,
        static_margin=action.static_margin,
        k=K_DEV,
        v_h_max=action.v_h_max,
        window_steps=1000,
    )
    dev = DeviceSimulator(
        capacitance=C_DEV,
        state_size=STATE_DEV,
        calibration=cal,
        v_max=params.V_MAX,
        v_r=params.V_R,
        v_min=params.V_MIN,
        i_active=params.I_ACTIVE,
        i_sleep=params.I_SLEEP,
        i_snapshot=params.I_SNAPSHOT,
        i_restore=params.I_RESTORE,
        e_write_byte=params.E_WRITE_BYTE,
        e_read_byte=params.E_READ_BYTE,
        e_loop=params.E_LOOP,
        dt=DT_S,
    )
    res = dev.run(
        i_trace,
        i_base_trace=i_trace,
        reactive_hook=reactive_hook,
        active_duty_scale=action.active_duty_scale,
    )
    dur_s = len(i_trace) * DT_S
    return res.completed_loops, forward_progress_per_hour(res, dur_s)


def _eval_policy_matrix(raw_recs: list[dict]) -> pd.DataFrame:
    """3.2: Evaluate all 4 policies x 6 conditions with out-of-sample detectors."""
    print("Building Phase 2 training/eval features for out-of-sample control...")
    with ProcessPoolExecutor() as pool:
        nested = list(pool.map(_simulate_4class_from_base, raw_recs))
    dataset = [item for sub in nested for item in sub]

    df_meta = pd.DataFrame([
        {
            "domain": d["domain"],
            "group": d["group"],
            "is_occlusion": d["is_occlusion"],
            "class_name": d["class_name"],
            "y_4": d["y_4"],
            "y_bin": d["y_bin"],
        }
        for d in dataset
    ])
    X52 = np.vstack([d["feat52"] for d in dataset])
    y4 = df_meta["y_4"].to_numpy(dtype=int)
    y_bin = df_meta["y_bin"].to_numpy(dtype=int)

    # Pre-train out-of-sample detectors per group (LOOCV for ETH, ETH-trained for RF)
    splits = {pos: (df_meta["domain"] == "eth_solar") & (df_meta["group"] == pos) for pos in ETH_POSITIONS}
    splits["RF"] = df_meta["domain"] == "mementos_rf"

    fold_models = {}
    for sname, test_mask in splits.items():
        train_mask = ~test_mask
        bin_train = train_mask & (y4 != 3)
        asvm = build_binary_baselines(SEED)["ASVM"]
        fit_binary_model("ASVM", asvm, X52[bin_train], y_bin[bin_train])
        asvm_probs = asvm.predict_proba(X52)[:, 1]
        X_ondev = np.vstack([
            extract_ondevice_features(d["res"], DT_S, float(asvm_probs[i]))
            for i, d in enumerate(dataset)
        ])
        clf4 = build_4class_classifiers(SEED)["Ours_Linear"]
        clf4.fit(X_ondev[train_mask], y4[train_mask])
        fold_models[sname] = (asvm, clf4)

    e_snap = STATE_DEV * params.E_WRITE_BYTE
    exact_m = math.sqrt(params.V_MIN ** 2 + 2.0 * e_snap / C_DEV) - params.V_MIN
    working_static_margin = round(exact_m * 0.95, 4)

    rows = []
    # Evaluate across representative subset of valid real base windows (up to 15 per ETH pos + all 9 RF)
    eval_recs = []
    for pos in ETH_POSITIONS:
        ben = [r for r in raw_recs if r["domain"] == "eth_solar" and r["group"] == pos and r["label_name"] == "benign"][:15]
        occ = [r for r in raw_recs if r["domain"] == "eth_solar" and r["group"] == pos and r["label_name"] == "benign_occlusion"][:15]
        eval_recs.extend(ben + occ)
    eval_recs.extend([r for r in raw_recs if r["domain"] == "mementos_rf"])

    for rec in eval_recs:
        i_base = rec["i_trace"]
        sname = rec["group"] if rec["domain"] == "eth_solar" else "RF"
        asvm, clf4 = fold_models[sname]

        # Build condition traces
        cond_list: list[tuple[str, np.ndarray, object, bool]] = []
        if rec["label_name"] == "benign_occlusion":
            cond_list.append(("occlusion", i_base, None, False))
        else:
            cond_list.append(("benign", i_base, None, False))
            cond_list.append(("genuine_scarcity", i_base * 0.35, None, True))
            cond_list.append(("livelock", i_base, make_livelock_hook(("restoring", "active", "snapshotting")), False))
            cond_list.append(("threshold_induction", apply_threshold_induction(i_base, DT_S, 0.2, 0.2, 1.0), None, False))
            if rec["domain"] == "eth_solar":
                i_b = _modulate_supply(i_base, DT_S, "square", 0.02, 0.90, 0.40)
            else:
                i_b = _modulate_supply(i_base, DT_S, "square", 0.20, 0.95, 1.00)
            cond_list.append(("mitigation_induction", i_b, None, False))

        for cond_name, i_cond, hook, is_scarcity in cond_list:
            # First run adaptive observation to get detector inputs (simulates on-device sensing)
            act_obs = select_policy_action("adaptive", C_DEV, STATE_DEV, params.E_WRITE_BYTE, params.V_MIN, default_static_margin=working_static_margin)
            cal_obs = CalibrationLaw("adaptive", C_DEV, params.V_MIN, e_snap, delta=0.01, static_margin=working_static_margin, k=K_DEV, v_h_max=VH_MAX_DEV, window_steps=1000)
            dev_obs = DeviceSimulator(C_DEV, STATE_DEV, cal_obs, params.V_MAX, params.V_R, params.V_MIN, params.I_ACTIVE, params.I_SLEEP, params.I_SNAPSHOT, params.I_RESTORE, params.E_WRITE_BYTE, params.E_READ_BYTE, params.E_LOOP, DT_S)
            res_obs = dev_obs.run(i_cond, i_base_trace=i_base, reactive_hook=hook, record_trace=True, record_stride=1)
            if cond_name == "benign" and res_obs.completed_loops == 0:
                break  # Skip dark windows

            i_obs_eff = i_cond
            if cond_name == "livelock" and res_obs.mode_trace is not None:
                i_obs_eff = np.array([
                    0.0 if m in ("restoring", "active", "snapshotting") else float(i_base[idx])
                    for idx, m in enumerate(res_obs.mode_trace)
                ])
            f52 = extract_52_features(res_obs.v_trace, i_obs_eff, DT_S, params.V_MIN, params.V_R).reshape(1, -1)
            asvm_p = int(predict_binary_model("ASVM", asvm, f52)[0])
            asvm_prob = float(asvm.predict_proba(f52)[0, 1])
            f_ondev = extract_ondevice_features(res_obs, DT_S, asvm_prob).reshape(1, -1)
            c4_idx = int(clf4.predict(f_ondev)[0])
            c4_name = CLASS_NAMES[c4_idx]

            for pol in POLICIES:
                act = select_policy_action(
                    pol,
                    C_DEV,
                    STATE_DEV,
                    params.E_WRITE_BYTE,
                    params.V_MIN,
                    asvm_pred=asvm_p,
                    class4_pred=c4_name,
                    is_genuine_scarcity=is_scarcity,
                    default_static_margin=working_static_margin,
                    default_v_h_max=VH_MAX_DEV,
                )
                loops, prog_hr = _run_with_action(i_cond, act, reactive_hook=hook)
                rows.append({
                    "seed": SEED,
                    "domain": rec["domain"],
                    "group": rec["group"],
                    "condition": cond_name,
                    "policy": pol,
                    "asvm_pred": asvm_p,
                    "class4_pred": c4_name,
                    "action_taken": act.action_name,
                    "completed_loops": loops,
                    "progress_per_hr": prog_hr,
                })

    df_res = pd.DataFrame(rows)
    return df_res


def eval_feasibility_bound(results_dir: Path) -> pd.DataFrame:
    """3.3: Test P_harvest * T_deadline >= 0.5*C*(V_r^2 - V_h^2) under Attack A."""
    t_deadline_s = 10.0
    e_snap = STATE_DEV * params.E_WRITE_BYTE
    v_h_safe = math.sqrt(params.V_MIN ** 2 + 2.0 * e_snap / C_DEV) + 0.05
    e_bound_uJ = 0.5 * C_DEV * (params.V_R ** 2 - v_h_safe ** 2) * 1e6

    # Swept nominal harvest currents (uA) -> P_harvest = I_nom * V_avg_charge (~2.55 V)
    i_levels_uA = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 30.0, 50.0, 80.0, 120.0]
    n_steps = int(round(t_deadline_s / DT_S))
    rows = []

    for i_uA in i_levels_uA:
        i_base = np.full(n_steps, i_uA * 1e-6, dtype=float)
        i_att_a = apply_threshold_induction(i_base, DT_S, period_s=0.2, duty=0.2, depth=1.0)
        # Actual average harvested power under Attack A (mean current * nominal midpoint 2.55 V)
        p_harvest_uW = float(np.mean(i_att_a)) * 2.55 * 1e6
        e_delivered_uJ = p_harvest_uW * t_deadline_s
        bound_ratio = e_delivered_uJ / e_bound_uJ

        for pol in POLICIES:
            act = select_policy_action(
                pol,
                C_DEV,
                STATE_DEV,
                params.E_WRITE_BYTE,
                params.V_MIN,
                asvm_pred=1,
                class4_pred="threshold_induction",
                default_static_margin=v_h_safe - params.V_MIN,
                default_v_h_max=VH_MAX_DEV,
            )
            loops, _ = _run_with_action(i_att_a, act)
            rows.append({
                "seed": SEED,
                "T_deadline_s": t_deadline_s,
                "C_uF": C_DEV * 1e6,
                "V_r_V": params.V_R,
                "V_h_safe_V": v_h_safe,
                "E_bound_uJ": e_bound_uJ,
                "I_nom_uA": i_uA,
                "P_harvest_attack_uW": p_harvest_uW,
                "E_delivered_uJ": e_delivered_uJ,
                "bound_ratio": bound_ratio,
                "predicted_feasible": bool(bound_ratio >= 1.0),
                "policy": pol,
                "loops_in_deadline": loops,
            })

    df_b = pd.DataFrame(rows)
    df_b.to_csv(results_dir / "exp3_feasibility_bound.csv", index=False)
    return df_b


def plot_exp3_figures(results_dir: Path, df_mat: pd.DataFrame, df_bnd: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})

    # 1. figN_progress_matrix.pdf (ETH Solar + RF combined mean progress/hr)
    piv = df_mat.pivot_table(index="condition", columns="policy", values="progress_per_hr", aggfunc="mean")
    piv = piv.reindex(index=CONDITIONS, columns=POLICIES)

    fig, ax = plt.subplots(figsize=(3.5, 2.6), dpi=300)
    x = np.arange(len(CONDITIONS))
    width = 0.19
    hatches = ["", "//", "..", "xx"]
    colors = ["0.75", "0.50", "#1f77b4", "#d62728"]
    short_cond = ["Benign", "Scarcity", "Occl.", "Livelock", "Attack A", "Attack B"]

    for idx, pol in enumerate(POLICIES):
        ax.bar(
            x + (idx - 1.5) * width,
            piv[pol].to_numpy(dtype=float),
            width=width,
            label=pol.replace("_", " "),
            color=colors[idx],
            edgecolor="black",
            linewidth=0.5,
            hatch=hatches[idx],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(short_cond, fontsize=6.5, rotation=20)
    ax.set_ylabel("Forward progress (loops / hr)", fontsize=8)
    ax.set_title("Control Policy x Condition (Real ETH + RF)", fontsize=7.5)
    ax.legend(fontsize=6, loc="upper right", ncol=2)
    ax.grid(True, axis="y", alpha=0.3, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(results_dir / "figN_progress_matrix.pdf", format="pdf", dpi=300)
    plt.close(fig)

    # 2. fig_feasibility_bound.pdf
    fig, ax = plt.subplots(figsize=(3.5, 2.4), dpi=300)
    styles = {
        "static": ("0.6", "--", "o"),
        "adaptive": ("#1f77b4", "-.", "^"),
        "binary_driven": ("0.3", ":", "v"),
        "class_conditioned": ("#d62728", "-", "s"),
    }
    for pol in POLICIES:
        sub = df_bnd[df_bnd["policy"] == pol].sort_values("bound_ratio")
        col, ls, mk = styles[pol]
        ax.plot(sub["bound_ratio"], sub["loops_in_deadline"], color=col, linestyle=ls, marker=mk, markersize=3.5, linewidth=1.2, label=pol.replace("_", " "))

    ax.axvline(1.0, color="black", linestyle="--", linewidth=1.2, label="Analytical bound (1.0)")
    ax.set_xscale("log")
    ax.set_xlabel("Normalized energy $P_{\\mathrm{harvest}} T_{\\mathrm{deadline}} / E_{\\mathrm{band}}$", fontsize=7.5)
    ax.set_ylabel("Loops in $T_{\\mathrm{deadline}} = 10$ s", fontsize=8)
    ax.set_title("Recovery vs Policy-Layer Feasibility Bound", fontsize=7.5)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    fig.savefig(results_dir / "fig_feasibility_bound.pdf", format="pdf", dpi=300)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    eth_recs = _load_eth_windows(max_per_pos=40)
    rf_recs = _load_mementos_windows()
    raw_recs = eth_recs + rf_recs

    df_mat = _eval_policy_matrix(raw_recs)
    df_mat.to_csv(results_dir / "exp3_control_matrix.csv", index=False)

    df_bnd = eval_feasibility_bound(results_dir)
    plot_exp3_figures(results_dir, df_mat, df_bnd)

    print("\n=== 3.2 POLICY x CONDITION MATRIX (Mean loops/hr, Real ETH + RF) ===")
    piv = df_mat.pivot_table(index="condition", columns="policy", values="progress_per_hr", aggfunc="mean")
    print(piv.reindex(index=CONDITIONS, columns=POLICIES).round(1).to_string())

    print("\n=== 3.3 FEASIBILITY BOUND (Loops in 10s deadline under Attack A) ===")
    piv_b = df_bnd.pivot(index="bound_ratio", columns="policy", values="loops_in_deadline")
    print(piv_b.round(3).to_string())

    print(f"\nDone in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()

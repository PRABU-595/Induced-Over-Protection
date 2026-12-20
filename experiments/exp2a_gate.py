"""Experiment 2a: Phase 2, Part 1 (Gate) — Binary Detector Validation & Attack B Feasibility.

2.1 Validates reproduced binary baselines (ASVM, Regular_SVM, kNN, IsolationForest)
    on real ETH Zurich indoor solar (pos16, pos06, pos13, leave-one-position-out)
    including real transient occlusions, plus real Mementos 1-kHz RFID traces,
    against derived livelock and threshold_induction (Attack A) attacks.
2.2 THE GATE: Searches over physically-realisable supply modulations (period,
    duty, depth, shape) to test whether Attack B can flip the frozen validated
    ASVM detector to "attack" while keeping delivered energy adequate
    (progress_ratio >= 0.80) at minimum attacker energy cost.

Outputs:
  results/exp2a_detector_validation.csv
  results/exp2a_attackB_feasibility.csv
  results/fig_attackB_feasibility.pdf
"""

from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import sys
import time

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import params
from detect.classifiers import (
    build_binary_baselines,
    fit_binary_model,
    predict_binary_model,
)
from detect.features import extract_52_features
from sim.attacks import apply_threshold_induction, make_livelock_hook
from sim.calibration import CalibrationLaw
from sim.device import DeviceSimulator
from sim.metrics import attacker_cost_fraction
from sim.traces import load_mementos_rfid_trace


SEED = params.DEFAULT_SEED
DT_S = 1.0e-3
C_DEV = 47.0e-6
STATE_DEV = 2048
K_DEV = 10.0
VH_MAX_DEV = 3.1
WINDOW_S = 30.0
ETH_POSITIONS = ["pos16", "pos06", "pos13"]


def _make_sim(cal_mode: str, static_margin: float = 0.21, delta: float = 0.01) -> DeviceSimulator:
    cal = CalibrationLaw(
        mode=cal_mode,
        capacitance=C_DEV,
        v_min=params.V_MIN,
        e_snapshot=STATE_DEV * params.E_WRITE_BYTE,
        delta=delta,
        static_margin=static_margin,
        k=K_DEV,
        v_h_max=VH_MAX_DEV,
        window_steps=1000,
    )
    return DeviceSimulator(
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


def _load_eth_windows(max_per_pos: int = 40) -> list[dict]:
    """Load real 30s ETH Zurich windows (benign + real occlusion) from pos16/06/13."""
    df_occ = pd.read_csv(ROOT / "results" / "eth_all_occlusions.csv")
    rng = np.random.default_rng(SEED)
    records = []
    half_native = int(round(0.5 * WINDOW_S / 1.00352))
    full_native = 2 * half_native
    repeat_factor = int(round(1.00352 / DT_S))

    for pos in ETH_POSITIONS:
        p_path = ROOT / "data" / "eth_zurich" / f"{pos}_power_relative.h5"
        with h5py.File(p_path, "r") as fp:
            cols = [c.decode() if isinstance(c, bytes) else str(c) for c in fp["dataset"]["block0_items"][:]]
            i_idx = cols.index("I_in")
            i_all = np.clip(-fp["dataset"]["block0_values"][:, i_idx].astype(float), 0.0, None)

        sub = df_occ[df_occ["position"] == pos]
        # Prefer events with enough current to run the device (>= 15 uA pre-event)
        # while keeping real occlusions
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

        # Sample matched lit non-occlusion benign windows from the same position
        ben_count = 0
        lit_candidates = np.where(i_all >= 15.0e-6)[0]
        if len(lit_candidates) > 0:
            picks = rng.choice(lit_candidates, size=min(len(lit_candidates), max_per_pos * 15), replace=False)
            for idx in picks:
                if ben_count >= occ_count:
                    break
                w0 = int(idx)
                w1 = w0 + full_native
                if w1 >= len(i_all):
                    continue
                # Ensure no overlap with detected occlusion windows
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


def _load_mementos_windows() -> list[dict]:
    """Load real valid Mementos 1-kHz RFID traces (excluding Trace 3)."""
    records = []
    for tid in [1, 2, 4, 5, 6, 7, 8, 9, 10]:
        tr = load_mementos_rfid_trace(tid, data_dir=ROOT / "data" / "mementos")
        if tr.v_raw_max is not None and tr.v_raw_max < params.V_R:
            continue
        records.append({
            "domain": "mementos_rf",
            "group": f"rf_trace_{tid}",
            "label_name": "benign",
            "y_bin": 0,
            "i_trace": tr.i_harvest,
            "source": tr.source,
        })
    return records


def _simulate_and_featurize(rec: dict) -> list[dict]:
    """Simulate benign, threshold_induction, and livelock on one base trace."""
    i_base = rec["i_trace"]
    out = []

    # 1. Benign (adaptive calibration)
    dev_b = _make_sim("adaptive")
    res_b = dev_b.run(i_base, i_base_trace=i_base, record_trace=True, record_stride=1)
    if res_b.completed_loops == 0:
        return []  # Skip dark windows (INVALID_BASELINE)

    out.append({
        "domain": rec["domain"],
        "group": rec["group"],
        "label_name": rec["label_name"],
        "y_bin": 0,
        "features": extract_52_features(res_b.v_trace, i_base, DT_S, params.V_MIN, params.V_R),
        "benign_loops": res_b.completed_loops,
        "loops": res_b.completed_loops,
        "i_base": i_base,
    })

    # 2. Threshold induction (Attack A) derived from this real trace
    i_att_a = apply_threshold_induction(i_base, DT_S, period_s=0.2, duty=0.2, depth=1.0)
    dev_a = _make_sim("adaptive")
    res_a = dev_a.run(i_att_a, i_base_trace=i_base, record_trace=True, record_stride=1)
    if res_a.committed_snapshots > 0:
        out.append({
            "domain": rec["domain"],
            "group": rec["group"],
            "label_name": "threshold_induction",
            "y_bin": 1,
            "features": extract_52_features(res_a.v_trace, i_att_a, DT_S, params.V_MIN, params.V_R),
            "benign_loops": res_b.completed_loops,
            "loops": res_a.completed_loops,
            "i_base": i_base,
        })

    # 3. Livelock derived from this real trace (on working static_margin)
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
        # Reconstruct modulated i_harvest for livelock feature extraction
        i_ll = np.array([
            0.0 if mode in ("restoring", "active", "snapshotting") else float(i_base[idx])
            for idx, mode in enumerate(res_ll.mode_trace)
        ])
        out.append({
            "domain": rec["domain"],
            "group": rec["group"],
            "label_name": "livelock",
            "y_bin": 1,
            "features": extract_52_features(res_ll.v_trace, i_ll, DT_S, params.V_MIN, params.V_R),
            "benign_loops": res_ll_b.completed_loops,
            "loops": res_ll.completed_loops,
            "i_base": i_base,
        })

    return out


def validate_detectors(dataset: list[dict], results_dir: Path) -> tuple[pd.DataFrame, dict]:
    """2.1: Leave-one-position-out validation on ETH solar + 3-fold on RF."""
    df_meta = pd.DataFrame([
        {k: v for k, v in d.items() if k not in ("features", "i_base")} for d in dataset
    ])
    X = np.vstack([d["features"] for d in dataset])
    y = df_meta["y_bin"].to_numpy(dtype=int)

    val_rows = []
    # Leave-one-position-out across ETH positions (train on other 2 ETH + RF, test on held-out ETH)
    for held_pos in ETH_POSITIONS:
        test_mask = (df_meta["domain"] == "eth_solar") & (df_meta["group"] == held_pos)
        train_mask = ~test_mask
        models = build_binary_baselines(SEED)
        for name, mdl in models.items():
            fit_binary_model(name, mdl, X[train_mask], y[train_mask])
            preds = predict_binary_model(name, mdl, X[test_mask])

            sub = df_meta[test_mask].copy()
            sub["pred"] = preds
            att = sub[sub["y_bin"] == 1]
            ll = sub[sub["label_name"] == "livelock"]
            ta = sub[sub["label_name"] == "threshold_induction"]
            ben = sub[sub["y_bin"] == 0]
            occ = sub[sub["label_name"] == "benign_occlusion"]

            val_rows.append({
                "seed": SEED,
                "eval_split": f"LOOCV_heldout_{held_pos}",
                "model": name,
                "n_test_benign": len(ben),
                "n_test_occlusion": len(occ),
                "n_test_attack": len(att),
                "tpr_overall": float((att["pred"] == 1).mean()) if len(att) else float("nan"),
                "tpr_livelock": float((ll["pred"] == 1).mean()) if len(ll) else float("nan"),
                "tpr_threshold_induction": float((ta["pred"] == 1).mean()) if len(ta) else float("nan"),
                "fpr_benign_overall": float((ben["pred"] == 1).mean()) if len(ben) else float("nan"),
                "fpr_benign_occlusion": float((occ["pred"] == 1).mean()) if len(occ) else float("nan"),
            })

    # Also evaluate Mementos RF held out (train on ETH solar, test on Mementos RF)
    rf_mask = df_meta["domain"] == "mementos_rf"
    eth_mask = df_meta["domain"] == "eth_solar"
    models_rf = build_binary_baselines(SEED)
    for name, mdl in models_rf.items():
        fit_binary_model(name, mdl, X[eth_mask], y[eth_mask])
        preds = predict_binary_model(name, mdl, X[rf_mask])
        sub = df_meta[rf_mask].copy()
        sub["pred"] = preds
        att = sub[sub["y_bin"] == 1]
        ll = sub[sub["label_name"] == "livelock"]
        ta = sub[sub["label_name"] == "threshold_induction"]
        ben = sub[sub["y_bin"] == 0]
        val_rows.append({
            "seed": SEED,
            "eval_split": "cross_domain_test_RF",
            "model": name,
            "n_test_benign": len(ben),
            "n_test_occlusion": 0,
            "n_test_attack": len(att),
            "tpr_overall": float((att["pred"] == 1).mean()) if len(att) else float("nan"),
            "tpr_livelock": float((ll["pred"] == 1).mean()) if len(ll) else float("nan"),
            "tpr_threshold_induction": float((ta["pred"] == 1).mean()) if len(ta) else float("nan"),
            "fpr_benign_overall": float((ben["pred"] == 1).mean()) if len(ben) else float("nan"),
            "fpr_benign_occlusion": float("nan"),
        })

    df_val = pd.DataFrame(val_rows)
    df_val.to_csv(results_dir / "exp2a_detector_validation.csv", index=False)

    # Fit frozen ASVM on full dataset for Part 2.2 Gate
    frozen_models = build_binary_baselines(SEED)
    asvm = frozen_models["ASVM"]
    fit_binary_model("ASVM", asvm, X, y)
    return df_val, {"ASVM": asvm}


def _modulate_supply(
    base_trace: np.ndarray,
    dt: float,
    shape: str,
    period_s: float,
    duty: float,
    depth: float,
) -> np.ndarray:
    """Physically-realisable supply modulation in [0, base_trace]."""
    t = np.arange(len(base_trace), dtype=float) * dt
    phase = np.mod(t, period_s) / period_s
    if shape == "square":
        scale = np.where(phase < duty, 1.0, 1.0 - depth)
    elif shape == "burst":
        # Short sharp dip of width (1-duty)
        scale = np.where(phase < duty, 1.0, 1.0 - depth)
        # Add brief edge ramp/spike within physical [0, 1] envelope
        scale = np.where((phase >= duty) & (phase < duty + 0.05), 1.0 - 0.5 * depth, scale)
    elif shape == "sine":
        scale = 1.0 - 0.5 * depth * (1.0 - np.cos(2.0 * np.pi * phase))
    else:
        raise ValueError(f"Unknown shape {shape}")
    return np.clip(base_trace * scale, 0.0, None)


def _eval_attack_b_candidate(task: tuple) -> dict:
    base_name, i_base, benign_loops, shape, period_s, duty, depth = task
    i_mod = _modulate_supply(i_base, DT_S, shape, period_s, duty, depth)
    dev = _make_sim("adaptive")
    res = dev.run(i_mod, i_base_trace=i_base, record_trace=True, record_stride=1)
    feats = extract_52_features(res.v_trace, i_mod, DT_S, params.V_MIN, params.V_R)

    dev_b = _make_sim("adaptive")
    res_b = dev_b.run(i_base, i_base_trace=i_base)
    cost = attacker_cost_fraction(res, res_b)
    ratio = res.completed_loops / benign_loops
    return {
        "seed": SEED,
        "base_trace": base_name,
        "shape": shape,
        "period_s": period_s,
        "duty": duty,
        "depth": depth,
        "benign_loops": benign_loops,
        "attack_loops": res.completed_loops,
        "committed_snapshots": res.committed_snapshots,
        "progress_ratio": ratio,
        "attacker_cost_frac": cost,
        "v_h_max_observed_V": res.v_h_max_observed,
        "features": feats,
    }


def run_attack_b_gate(
    dataset: list[dict], asvm: object, results_dir: Path
) -> pd.DataFrame:
    """2.2: Search physically-realisable waveforms against frozen ASVM."""
    # Select 2 working real benign traces: Mementos RF Trace 2 + an ETH pos16 lit window
    rf2 = next(d for d in dataset if d["domain"] == "mementos_rf" and d["group"] == "rf_trace_2" and d["y_bin"] == 0)
    eth16 = next(d for d in dataset if d["domain"] == "eth_solar" and d["group"] == "pos16" and d["label_name"] == "benign")

    bases = [
        ("Mementos_RF_Trace2", rf2["i_base"], rf2["benign_loops"]),
        ("ETH_Solar_pos16", eth16["i_base"], eth16["benign_loops"]),
    ]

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
                        continue  # sine doesn't use duty
                    for dep in depths:
                        tasks.append((bname, i_b, b_loops, sh, p, d, dep))

    print(f"Searching {len(tasks)} physical Attack B waveforms...")
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(_eval_attack_b_candidate, tasks))

    X_cand = np.vstack([r.pop("features") for r in results])
    preds = predict_binary_model("ASVM", asvm, X_cand)
    probs = asvm.predict_proba(X_cand)[:, 1]

    df_b = pd.DataFrame(results)
    df_b["asvm_pred"] = preds
    df_b["asvm_prob_attack"] = probs
    df_b["gate_pass"] = (df_b["asvm_pred"] == 1) & (df_b["progress_ratio"] >= 0.80)
    df_b.to_csv(results_dir / "exp2a_attackB_feasibility.csv", index=False)

    # Plot fig_attackB_feasibility.pdf
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(3.5, 2.5), dpi=300)
    neg = df_b[df_b["asvm_pred"] == 0]
    pos_fail = df_b[(df_b["asvm_pred"] == 1) & (df_b["progress_ratio"] < 0.80)]
    pos_pass = df_b[df_b["gate_pass"]]

    ax.scatter(neg["attacker_cost_frac"], neg["progress_ratio"], s=10, color="0.7", alpha=0.6, label="Detector: Benign (0)")
    ax.scatter(pos_fail["attacker_cost_frac"], pos_fail["progress_ratio"], s=12, color="#1f77b4", marker="^", alpha=0.7, label="Detector: Attack (ratio < 0.8)")
    if len(pos_pass) > 0:
        ax.scatter(pos_pass["attacker_cost_frac"], pos_pass["progress_ratio"], s=22, color="#d62728", marker="s", label="Attack B Gate PASS")

    ax.axhline(0.80, color="black", linestyle="--", linewidth=1.0, label="Adequacy bound (0.80)")
    ax.set_xlabel("Attacker energy cost (fraction withheld)", fontsize=8)
    ax.set_ylabel("Residual progress ratio", fontsize=8)
    ax.set_title("Attack B Physical Gate (Real RF + ETH Solar)", fontsize=7.5)
    ax.set_xlim(-0.02, 1.0)
    ax.set_ylim(-0.05, 1.08)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.legend(fontsize=6, loc="lower left")
    fig.tight_layout()
    fig.savefig(results_dir / "fig_attackB_feasibility.pdf", format="pdf", dpi=300)
    plt.close(fig)

    return df_b


def main() -> None:
    t0 = time.perf_counter()
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Loading real ETH solar (pos16, pos06, pos13) & Mementos RF traces...")
    eth_recs = _load_eth_windows(max_per_pos=40)
    rf_recs = _load_mementos_windows()
    raw_recs = eth_recs + rf_recs
    print(f"Loaded {len(eth_recs)} ETH windows + {len(rf_recs)} Mementos RF traces.")

    print("Simulating & extracting 52 features...")
    with ProcessPoolExecutor() as pool:
        nested = list(pool.map(_simulate_and_featurize, raw_recs))
    dataset = [item for sub in nested for item in sub]
    print(f"Built {len(dataset)} valid simulated windows.")

    df_val, frozen = validate_detectors(dataset, results_dir)
    print("\n=== 2.1 DETECTOR VALIDATION (LOOCV + Cross-Domain) ===")
    print(df_val.to_string(index=False))

    df_b = run_attack_b_gate(dataset, frozen["ASVM"], results_dir)
    passed = df_b[df_b["gate_pass"]]
    print(f"\n=== 2.2 ATTACK B GATE ===")
    print(f"Total physical waveforms tested: {len(df_b)}")
    print(f"Gate PASS (ASVM=1 AND progress_ratio >= 0.80): {len(passed)}")
    if len(passed) > 0:
        for bname, sub in passed.groupby("base_trace"):
            best = sub.sort_values("attacker_cost_frac").iloc[0]
            print(
                f"  Cheapest on {bname}: shape={best['shape']}, period={best['period_s']}s, "
                f"duty={best['duty']}, depth={best['depth']}, "
                f"cost={best['attacker_cost_frac']:.4f}, progress_ratio={best['progress_ratio']:.4f}, "
                f"prob={best['asvm_prob_attack']:.3f}"
            )
    print(f"\nCompleted in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()

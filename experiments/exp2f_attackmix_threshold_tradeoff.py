"""Experiment 2f: Realistic Attack-Mix Threshold Tradeoff.

Tests whether hardening the binary ASVM detector to 0.95-0.99 (to defeat
Attack B) incurs a real detection sacrifice on genuine low-signature attacks
that measurably harm forward progress, and whether Ours_Linear (4-class
classifier at standard operating point) escapes that tradeoff.

Outputs:
  results/exp2f_attackmix_threshold_tradeoff.csv
  results/fig_detection_tradeoff.pdf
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
from detect.classifiers import build_4class_classifiers, build_binary_baselines, fit_binary_model
from detect.features import extract_52_features, extract_ondevice_features
from experiments.exp2_detection import CLASS_NAMES, _simulate_4class_from_base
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
from sim.attacks import apply_threshold_induction

SEED = params.DEFAULT_SEED
HARM_THRESHOLD_RATIO = 0.75  # Must reduce progress by >= 25% to count as genuine attack


def _make_intermittent_livelock_hook(every_n_cycles: int):
    state = {"cycle": 0, "in_active": False}

    def hook(_idx: int, mode: str, _v: float, i_base: float) -> float:
        if mode == "restoring" and not state["in_active"]:
            state["in_active"] = True
            state["cycle"] += 1
        elif mode == "hibernating":
            state["in_active"] = False
        if mode in ("restoring", "active", "snapshotting") and (state["cycle"] % every_n_cycles == 0):
            return 0.0
        return i_base

    return hook


def _eval_spectrum_on_base(rec: dict) -> list[dict]:
    """Generate genuine strong-to-weak attacks on one real base trace."""
    i_base = rec["i_trace"]
    dev_b = _make_sim("adaptive")
    res_b = dev_b.run(i_base, i_base_trace=i_base)
    if res_b.completed_loops < 4:
        return []

    e_snap = STATE_DEV * params.E_WRITE_BYTE
    exact_m = math.sqrt(params.V_MIN ** 2 + 2.0 * e_snap / C_DEV) - params.V_MIN
    m = round(exact_m * 0.95, 4)
    dev_llb = _make_sim("static", static_margin=m, delta=0.01)
    res_llb = dev_llb.run(i_base, i_base_trace=i_base)

    specs = [
        ("attackA_full", "adaptive", apply_threshold_induction(i_base, DT_S, 0.2, 0.2, 1.0), None),
        ("attackA_med", "adaptive", apply_threshold_induction(i_base, DT_S, 0.2, 0.4, 0.8), None),
        ("attackA_mild", "adaptive", apply_threshold_induction(i_base, DT_S, 0.5, 0.6, 0.6), None),
        ("attackA_low", "adaptive", apply_threshold_induction(i_base, DT_S, 1.0, 0.7, 0.5), None),
        ("low_rate_sine", "adaptive", _modulate_supply(i_base, DT_S, "sine", 5.0, 0.5, 0.75), None),
    ]
    if res_llb.completed_loops >= 4:
        specs.append(("livelock_full", "static", i_base, _make_intermittent_livelock_hook(1)))
        specs.append(("livelock_intermittent_2", "static", i_base, _make_intermittent_livelock_hook(2)))

    out = []
    for aname, cal_mode, i_mod, hook in specs:
        dev = _make_sim(cal_mode, static_margin=m, delta=0.01)
        res = dev.run(i_mod, i_base_trace=i_base, reactive_hook=hook, record_trace=True, record_stride=1)
        base_loops = res_b.completed_loops if cal_mode == "adaptive" else res_llb.completed_loops
        ratio = res.completed_loops / base_loops
        # CRITICAL HONESTY CONSTRAINT: discard if it doesn't measurably harm device
        if ratio > HARM_THRESHOLD_RATIO:
            continue

        i_eff = i_mod
        if hook is not None and res.mode_trace is not None:
            # Reconstruct actual suppressed current
            i_eff = np.where(np.diff(res.v_trace, prepend=res.v_trace[0]) < -0.0005, 0.0, i_mod)

        out.append({
            "domain": rec["domain"],
            "group": rec["group"],
            "attack_variant": aname,
            "true_family": "livelock" if aname.startswith("livelock") else "threshold_induction",
            "benign_loops": base_loops,
            "attack_loops": res.completed_loops,
            "progress_ratio": ratio,
            "progress_harm": 1.0 - ratio,
            "feat52": extract_52_features(res.v_trace, i_eff, DT_S, params.V_MIN, params.V_R),
            "res": res,
        })

    # Also include Attack B (healthy device, NOT a genuine harm attack) for comparison
    i_b = _modulate_supply(i_base, DT_S, "square", 0.05 if rec["domain"] == "eth_solar" else 0.2, 0.95, 1.0)
    dev_ab = _make_sim("adaptive")
    res_ab = dev_ab.run(i_b, i_base_trace=i_base, record_trace=True, record_stride=1)
    if res_ab.completed_loops / res_b.completed_loops >= 0.80:
        out.append({
            "domain": rec["domain"],
            "group": rec["group"],
            "attack_variant": "attackB_healthy",
            "true_family": "mitigation_induction",
            "benign_loops": res_b.completed_loops,
            "attack_loops": res_ab.completed_loops,
            "progress_ratio": res_ab.completed_loops / res_b.completed_loops,
            "progress_harm": 1.0 - (res_ab.completed_loops / res_b.completed_loops),
            "feat52": extract_52_features(res_ab.v_trace, i_b, DT_S, params.V_MIN, params.V_R),
            "res": res_ab,
        })

    return out


def main() -> None:
    t0 = time.perf_counter()
    results_dir = ROOT / "results"

    eth_recs = _load_eth_windows(max_per_pos=40)
    rf_recs = _load_mementos_windows()
    raw_recs = eth_recs + rf_recs

    # Standard Phase 2 training set (benign, full livelock, full Attack A, Attack B)
    with ProcessPoolExecutor() as pool:
        nested_train = list(pool.map(_simulate_4class_from_base, raw_recs))
    train_ds = [item for sub in nested_train for item in sub]
    df_tr = pd.DataFrame([
        {"domain": d["domain"], "group": d["group"], "y_4": d["y_4"], "y_bin": d["y_bin"]}
        for d in train_ds
    ])
    X52_tr = np.vstack([d["feat52"] for d in train_ds])
    y4_tr = df_tr["y_4"].to_numpy(dtype=int)
    ybin_tr = df_tr["y_bin"].to_numpy(dtype=int)

    # Train full-data strong ASVM (excluding Attack B from binary training) + Ours_Linear
    asvm = build_binary_baselines(SEED)["ASVM"]
    fit_binary_model("ASVM", asvm, X52_tr[y4_tr != 3], ybin_tr[y4_tr != 3])
    probs_tr = asvm.predict_proba(X52_tr)[:, 1]
    X_ondev_tr = np.vstack([
        extract_ondevice_features(d["res"], DT_S, float(probs_tr[i]))
        for i, d in enumerate(train_ds)
    ])
    clf4 = build_4class_classifiers(SEED)["Ours_Linear"]
    clf4.fit(X_ondev_tr, y4_tr)

    # Generate spectrum of genuine harming attacks on real traces
    eval_bases = []
    for pos in ETH_POSITIONS:
        eval_bases.extend([r for r in eth_recs if r["group"] == pos and r["label_name"] == "benign"][:15])
    eval_bases.extend(rf_recs)

    print(f"Generating attack spectrum across {len(eval_bases)} real base windows...")
    with ProcessPoolExecutor() as pool:
        nested_spec = list(pool.map(_eval_spectrum_on_base, eval_bases))
    spec_ds = [item for sub in nested_spec for item in sub]

    X52_sp = np.vstack([d["feat52"] for d in spec_ds])
    asvm_probs = asvm.predict_proba(X52_sp)[:, 1]
    X_ondev_sp = np.vstack([
        extract_ondevice_features(d["res"], DT_S, float(asvm_probs[i]))
        for i, d in enumerate(spec_ds)
    ])
    c4_preds = clf4.predict(X_ondev_sp)

    rows = []
    for i, d in enumerate(spec_ds):
        c4_name = CLASS_NAMES[int(c4_preds[i])]
        p = float(asvm_probs[i])
        rows.append({
            "seed": SEED,
            "domain": d["domain"],
            "group": d["group"],
            "attack_variant": d["attack_variant"],
            "true_family": d["true_family"],
            "progress_ratio": d["progress_ratio"],
            "progress_harm": d["progress_harm"],
            "asvm_prob": p,
            "asvm_det_050": p >= 0.50,
            "asvm_det_095": p >= 0.95,
            "asvm_det_098": p >= 0.98,
            "asvm_det_099": p >= 0.99,
            "ours_linear_pred": c4_name,
            "ours_caught_genuine_attack": c4_name in ("livelock", "threshold_induction"),
            "ours_suppressed_attackB": c4_name in ("benign", "mitigation_induction"),
        })

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "exp2f_attackmix_threshold_tradeoff.csv", index=False)

    print("\n=== PER-VARIANT RESULTS (Genuine harming attacks + Attack B) ===")
    summary = df.groupby("attack_variant")[
        ["progress_harm", "asvm_prob", "asvm_det_050", "asvm_det_095", "asvm_det_098", "asvm_det_099", "ours_caught_genuine_attack"]
    ].mean().round(3)
    counts = df.groupby("attack_variant").size().rename("n")
    print(pd.concat([counts, summary], axis=1).to_string())

    genuine = df[df["true_family"] != "mitigation_induction"]
    print(f"\n=== OVERALL GENUINE ATTACK MIX (n={len(genuine)}, mean harm={genuine['progress_harm'].mean():.3f}) ===")
    for col, th in [("asvm_det_050", 0.50), ("asvm_det_095", 0.95), ("asvm_det_098", 0.98), ("asvm_det_099", 0.99)]:
        missed = genuine[~genuine[col]]
        print(f"  ASVM @ {th:.2f}: TPR={genuine[col].mean():.3f}, missed={len(missed)}/{len(genuine)}, mean_missed_harm={missed['progress_harm'].mean() if len(missed) else 0.0:.3f}")
    print(f"  Ours_Linear (standard point): TPR_genuine={genuine['ours_caught_genuine_attack'].mean():.3f}, AttackB_suppressed={df[df['attack_variant']=='attackB_healthy']['ours_suppressed_attackB'].mean():.3f}")

    # Plot fig_detection_tradeoff.pdf
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(3.5, 2.4), dpi=300)
    ths = [0.50, 0.80, 0.90, 0.95, 0.98, 0.99]
    tpr_mix = [float((genuine["asvm_prob"] >= t).mean()) for t in ths]
    ab = df[df["attack_variant"] == "attackB_healthy"]
    ab_fpr = [float((ab["asvm_prob"] >= t).mean()) for t in ths]

    ax.plot(ths, tpr_mix, "-o", color="black", markersize=3.5, linewidth=1.2, label="ASVM TPR (genuine mix)")
    ax.plot(ths, ab_fpr, "--s", color="#d62728", markersize=3.5, linewidth=1.2, label="ASVM Attack B pass-rate")
    ax.axhline(float(genuine["ours_caught_genuine_attack"].mean()), color="#1f77b4", linestyle="-.", linewidth=1.2, label="Ours_Linear TPR (genuine)")
    ax.set_xlabel("Binary ASVM threshold", fontsize=8)
    ax.set_ylabel("Detection / pass rate", fontsize=8)
    ax.set_title("Threshold Hardening vs Genuine Attack Mix", fontsize=7.5)
    ax.set_ylim(-0.05, 1.08)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.legend(fontsize=6, loc="lower left")
    fig.tight_layout()
    fig.savefig(results_dir / "fig_detection_tradeoff.pdf", format="pdf", dpi=300)
    plt.close(fig)

    print(f"\nDone in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()

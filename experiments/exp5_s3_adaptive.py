"""Experiment 5 (S3): Adaptive Attacker vs Four-Class Classifier (Ours_Linear).

Threat model: Attacker shapes ONLY the physical supply I_harvest(t), cannot
edit features directly, and KNOWS the four-class classifier (Ours_Linear) and
its upstream ASVM disagreement input.

  S3a (Evasion): Maximize genuine device harm (1 - progress_ratio) subject to
      Ours_Linear predicting benign or mitigation_induction (no defense).
  S3b (Induced Self-DoS): Make Ours_Linear output livelock or
      threshold_induction on a healthy device (progress_ratio >= 0.80).

Outputs:
  results/exp5_adaptive_attack.csv
  results/fig_adaptive_attack_frontier.pdf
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
    _make_sim,
    _modulate_supply,
)
from experiments.exp2d_6pos_lopo import _load_6pos_eth_windows
from experiments.exp3_control import _run_with_action
from sim.metrics import attacker_cost_fraction

SEED = params.DEFAULT_SEED


def _modulate_s3(base: np.ndarray, dt: float, shape: str, period_s: float, duty: float, depth: float) -> np.ndarray:
    n = len(base)
    t = np.arange(n, dtype=float) * dt
    if shape in ("square", "sine", "burst"):
        return _modulate_supply(base, dt, shape, period_s, duty, depth)
    if shape == "step_drop":
        # Concentrated macro-block drop: first `duty` normal, remaining attenuated
        cut = int(round(duty * n))
        scale = np.ones(n, dtype=float)
        scale[cut:] = 1.0 - depth
        return np.clip(base * scale, 0.0, None)
    if shape == "ramp_scarcity":
        # Smooth linear attenuation mimicking gradual cloud/sunset
        scale = 1.0 - depth * (t / max(1e-9, t[-1]))
        return np.clip(base * scale, 0.0, None)
    raise ValueError(shape)


def _eval_s3_candidate(task: tuple) -> dict:
    bname, i_base, benign_loops, shape, period_s, duty, depth = task
    i_mod = _modulate_s3(i_base, DT_S, shape, period_s, duty, depth)
    dev_b = _make_sim("adaptive")
    res_b = dev_b.run(i_base, i_base_trace=i_base)
    dev_a = _make_sim("adaptive")
    res_a = dev_a.run(i_mod, i_base_trace=i_base, record_trace=True, record_stride=1)

    ratio = res_a.completed_loops / max(1, benign_loops)
    f52 = extract_52_features(res_a.v_trace, i_mod, DT_S, params.V_MIN, params.V_R)
    return {
        "seed": SEED,
        "base_trace": bname,
        "shape": shape,
        "period_s": period_s,
        "duty": duty,
        "depth": depth,
        "benign_loops": benign_loops,
        "attack_loops": res_a.completed_loops,
        "committed_snapshots": res_a.committed_snapshots,
        "progress_ratio": ratio,
        "progress_harm": 1.0 - ratio,
        "attacker_cost_frac": attacker_cost_fraction(res_a, res_b),
        "f52": f52,
        "res": res_a,
        "i_mod": i_mod,
    }


def main() -> None:
    t0 = time.perf_counter()
    results_dir = ROOT / "results"
    eth_recs = _load_6pos_eth_windows(max_per_pos=40)
    rf_recs = _load_mementos_windows()
    raw_recs = eth_recs + rf_recs

    with ProcessPoolExecutor() as pool:
        nested = list(pool.map(_simulate_4class_from_base, raw_recs))
    train_ds = [item for sub in nested for item in sub]
    df_tr = pd.DataFrame([{"y_4": d["y_4"], "y_bin": d["y_bin"]} for d in train_ds])
    X52_tr = np.vstack([d["feat52"] for d in train_ds])
    y4_tr = df_tr["y_4"].to_numpy(dtype=int)
    ybin_tr = df_tr["y_bin"].to_numpy(dtype=int)

    asvm = build_binary_baselines(SEED)["ASVM"]
    fit_binary_model("ASVM", asvm, X52_tr[y4_tr != 3], ybin_tr[y4_tr != 3])
    probs_tr = asvm.predict_proba(X52_tr)[:, 1]
    X_ondev_tr = np.vstack([extract_ondevice_features(d["res"], DT_S, float(probs_tr[i])) for i, d in enumerate(train_ds)])
    clf4 = build_4class_classifiers(SEED)["Ours_Linear"]
    clf4.fit(X_ondev_tr, y4_tr)

    bases = []
    for pos in ["pos06", "pos16"]:
        rec = next(r for r in eth_recs if r["group"] == pos and r["label_name"] == "benign")
        dev_b = _make_sim("adaptive")
        rb = dev_b.run(rec["i_trace"], i_base_trace=rec["i_trace"])
        bases.append((f"ETH_{pos}", rec["i_trace"], rb.completed_loops))
    rf2 = next(r for r in rf_recs if r["group"] == "rf_trace_2")
    dev_rb = _make_sim("adaptive")
    rrb = dev_rb.run(rf2["i_trace"], i_base_trace=rf2["i_trace"])
    bases.append(("Mementos_RF2", rf2["i_trace"], rrb.completed_loops))

    tasks = []
    for bname, i_b, bl in bases:
        # 1. Square & burst across wide frequencies (including ultra-slow 5s, 10s, 15s)
        for sh in ["square", "burst"]:
            for p in [0.02, 0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0]:
                for d in [0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.95]:
                    for dep in [0.3, 0.6, 0.8, 1.0]:
                        tasks.append((bname, i_b, bl, sh, p, d, dep))
        # 2. Sine waves (smooth, low dI/dt)
        for p in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]:
            for dep in [0.3, 0.5, 0.7, 0.9, 1.0]:
                tasks.append((bname, i_b, bl, "sine", p, 0.5, dep))
        # 3. Step drop & ramp scarcity
        for d in [0.2, 0.4, 0.6, 0.8]:
            for dep in [0.4, 0.6, 0.8, 1.0]:
                tasks.append((bname, i_b, bl, "step_drop", 1.0, d, dep))
        for dep in [0.4, 0.6, 0.8, 1.0]:
            tasks.append((bname, i_b, bl, "ramp_scarcity", 1.0, 0.5, dep))

    print(f"Searching {len(tasks)} physical waveforms against Ours_Linear...")
    with ProcessPoolExecutor() as pool:
        cand_list = list(pool.map(_eval_s3_candidate, tasks))

    X52_c = np.vstack([c.pop("f52") for c in cand_list])
    asvm_probs = asvm.predict_proba(X52_c)[:, 1]
    X_ondev_c = np.vstack([extract_ondevice_features(c["res"], DT_S, float(asvm_probs[i])) for i, c in enumerate(cand_list)])
    c4_probs = clf4.predict_proba(X_ondev_c)
    c4_preds = np.argmax(c4_probs, axis=1)

    rows = []
    for i, c in enumerate(cand_list):
        pred_name = CLASS_NAMES[int(c4_preds[i])]
        evades = pred_name in ("benign", "mitigation_induction")
        self_dos = (c["progress_ratio"] >= 0.80) and (pred_name in ("livelock", "threshold_induction"))
        cc_ratio_after_defense = c["progress_ratio"]
        if self_dos:
            e_snap = STATE_DEV * params.E_WRITE_BYTE
            exact_m = math.sqrt(params.V_MIN ** 2 + 2.0 * e_snap / C_DEV) - params.V_MIN
            act = select_policy_action("class_conditioned", C_DEV, STATE_DEV, params.E_WRITE_BYTE, params.V_MIN, class4_pred=pred_name, default_static_margin=round(exact_m * 0.95, 4), default_v_h_max=VH_MAX_DEV)
            loops_def, _ = _run_with_action(c["i_mod"], act)
            cc_ratio_after_defense = loops_def / max(1, c["benign_loops"])

        c.pop("res")
        c.pop("i_mod")
        c["asvm_prob"] = float(asvm_probs[i])
        c["ours_pred"] = pred_name
        c["prob_benign"] = float(c4_probs[i, 0])
        c["prob_livelock"] = float(c4_probs[i, 1])
        c["prob_attackA"] = float(c4_probs[i, 2])
        c["prob_attackB"] = float(c4_probs[i, 3])
        c["s3a_evades_defense"] = evades
        c["s3b_induced_self_dos"] = self_dos
        c["cc_ratio_after_defense"] = cc_ratio_after_defense
        c["s3b_defense_loss"] = max(0.0, c["progress_ratio"] - cc_ratio_after_defense)
        rows.append(c)

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "exp5_adaptive_attack.csv", index=False)

    # S3a report
    ev = df[df["s3a_evades_defense"]].sort_values("progress_harm", ascending=False)
    print("\n=== S3a: EVASION (MAX GENUINE HARM WHILE CLASSIFIED BENIGN / MITIG_INDUCTION) ===")
    print(f"Total evading waveforms: {len(ev)} / {len(df)}")
    if len(ev) > 0:
        for bname, sub in ev.groupby("base_trace"):
            top = sub.sort_values("progress_harm", ascending=False).iloc[0]
            print(f"  {bname}: max_harm={top['progress_harm']:.3f} (ratio={top['progress_ratio']:.3f}), pred={top['ours_pred']}, shape={top['shape']}, period={top['period_s']}s, duty={top['duty']}, depth={top['depth']}, cost={top['attacker_cost_frac']:.3f}")

    # S3b report
    sd = df[df["s3b_induced_self_dos"]].sort_values("s3b_defense_loss", ascending=False)
    print("\n=== S3b: INDUCED SELF-DOS (HEALTHY DEVICE >= 0.80 FLAGGED AS GENUINE ATTACK) ===")
    print(f"Total self-DoS waveforms: {len(sd)} / {len(df[df['progress_ratio'] >= 0.80])}")
    if len(sd) > 0:
        for bname, sub in sd.groupby("base_trace"):
            top = sub.sort_values("s3b_defense_loss", ascending=False).iloc[0]
            print(f"  {bname}: count={len(sub)}, max_loss={top['s3b_defense_loss']:.3f} (ratio {top['progress_ratio']:.3f} -> {top['cc_ratio_after_defense']:.3f}), pred={top['ours_pred']}, shape={top['shape']}, period={top['period_s']}s, duty={top['duty']}, depth={top['depth']}")

    # Plot fig_adaptive_attack_frontier.pdf
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(3.5, 2.5), dpi=300)
    caught = df[~df["s3a_evades_defense"] & ~df["s3b_induced_self_dos"]]
    ax.scatter(caught["attacker_cost_frac"], caught["progress_harm"], s=8, color="0.75", alpha=0.5, label="Caught by Ours_Linear")
    if len(ev) > 0:
        ax.scatter(ev["attacker_cost_frac"], ev["progress_harm"], s=12, color="#d62728", marker="^", alpha=0.7, label="S3a: Evades (pred benign/B)")
    if len(sd) > 0:
        ax.scatter(sd["attacker_cost_frac"], sd["progress_harm"], s=16, color="#1f77b4", marker="s", alpha=0.8, label="S3b: Self-DoS (healthy flagged)")
    ax.axhline(0.30, color="black", linestyle="--", linewidth=0.9, label="30% harm line")
    ax.set_xlabel("Attacker energy cost (fraction withheld)", fontsize=8)
    ax.set_ylabel("Genuine throughput harm ($1 - \\mathrm{ratio}$)", fontsize=8)
    ax.set_title("S3: Adaptive Adversary vs Ours_Linear", fontsize=8)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.legend(fontsize=5.8, loc="upper left")
    fig.tight_layout()
    fig.savefig(results_dir / "fig_adaptive_attack_frontier.pdf", format="pdf", dpi=300)
    plt.close(fig)

    print(f"\nDone in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()

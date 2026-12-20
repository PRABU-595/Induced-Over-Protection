"""Experiment 6 (S6): Self-Contained Impossibility & Out-of-Band Reference Escape.

Tests both defenses against the exact same S3a adaptive physical-waveform attacker:
  S6a: Self-contained classifier augmented with room-normal baseline features
       (cumulative progress & harvested energy vs room's own rolling normal,
       with genuine_scarcity included in the benign/non-attack envelope).
  S6b: Out-of-band (OOB) independent energy-reference defense under three
       reference-compromise levels:
         - trusted (alpha=0.0: attacker cannot shade the reference)
         - partial (alpha=0.5: attacker shades 50% of the reference)
         - compromised (alpha=1.0: attacker shades reference identically)

Outputs:
  results/exp6_impossibility_and_oob.csv
  results/fig_oob_defense.pdf
"""

from concurrent.futures import ProcessPoolExecutor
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
from experiments.exp2a_gate import DT_S, _load_mementos_windows, _make_sim
from experiments.exp2d_6pos_lopo import _load_6pos_eth_windows
from experiments.exp5_s3_adaptive import _eval_s3_candidate

SEED = params.DEFAULT_SEED


def _build_s6a_features(res: object, asvm_prob: float, room_med_loops: float, room_med_e: float) -> np.ndarray:
    base15 = extract_ondevice_features(res, DT_S, asvm_prob)
    prog_vs_room = float(res.completed_loops) / max(1.0, room_med_loops)
    e_vs_room = float(res.e_harvested_actual) / max(1e-12, room_med_e)
    return np.concatenate([base15, [prog_vs_room, e_vs_room]])


def main() -> None:
    t0 = time.perf_counter()
    results_dir = ROOT / "results"
    eth_recs = _load_6pos_eth_windows(max_per_pos=40)
    rf_recs = _load_mementos_windows()
    raw_recs = eth_recs + rf_recs

    with ProcessPoolExecutor() as pool:
        nested = list(pool.map(_simulate_4class_from_base, raw_recs))
    train_ds = [item for sub in nested for item in sub]

    # Also add genuine_scarcity (0.35x benign) to the benign class (y_4=0)
    # so the room's natural-scarcity envelope is represented in training.
    scarcity_ds = []
    for rec in raw_recs:
        if rec["label_name"] != "benign":
            continue
        i_sc = rec["i_trace"] * 0.35
        dev_s = _make_sim("adaptive")
        res_s = dev_s.run(i_sc, i_base_trace=i_sc, record_trace=True, record_stride=1)
        if res_s.completed_loops > 0:
            scarcity_ds.append({
                "domain": rec["domain"],
                "group": rec["group"],
                "is_occlusion": False,
                "class_name": "benign",
                "y_4": 0,
                "y_bin": 0,
                "feat52": extract_52_features(res_s.v_trace, i_sc, DT_S, params.V_MIN, params.V_R),
                "res": res_s,
            })

    full_train = train_ds + scarcity_ds
    df_tr = pd.DataFrame([
        {
            "domain": d["domain"],
            "group": d["group"],
            "y_4": d["y_4"],
            "y_bin": d["y_bin"],
            "loops": d["res"].completed_loops,
            "e_harv": d["res"].e_harvested_actual,
        }
        for d in full_train
    ])
    X52_tr = np.vstack([d["feat52"] for d in full_train])
    y4_tr = df_tr["y_4"].to_numpy(dtype=int)
    ybin_tr = df_tr["y_bin"].to_numpy(dtype=int)

    # Room normal (median benign+scarcity+occlusion loops & harvested energy per group)
    ben_tr = df_tr[df_tr["y_4"] == 0]
    room_med_loops = ben_tr.groupby("group")["loops"].median().to_dict()
    room_med_e = ben_tr.groupby("group")["e_harv"].median().to_dict()

    asvm = build_binary_baselines(SEED)["ASVM"]
    fit_binary_model("ASVM", asvm, X52_tr[y4_tr != 3], ybin_tr[y4_tr != 3])
    probs_tr = asvm.predict_proba(X52_tr)[:, 1]

    X_s6a_tr = np.vstack([
        _build_s6a_features(
            d["res"],
            float(probs_tr[i]),
            room_med_loops.get(d["group"], 50.0),
            room_med_e.get(d["group"], 1e-3),
        )
        for i, d in enumerate(full_train)
    ])
    clf_s6a = build_4class_classifiers(SEED)["Ours_Linear"]
    clf_s6a.fit(X_s6a_tr, y4_tr)

    # Build S3a adaptive candidate waveforms on 3 real bases
    bases = []
    for pos in ["pos06", "pos16"]:
        rec = next(r for r in eth_recs if r["group"] == pos and r["label_name"] == "benign")
        dev_b = _make_sim("adaptive")
        rb = dev_b.run(rec["i_trace"], i_base_trace=rec["i_trace"])
        bases.append((f"ETH_{pos}", pos, rec["i_trace"], rb.completed_loops, rb.e_harvested_actual))
    rf2 = next(r for r in rf_recs if r["group"] == "rf_trace_2")
    dev_rb = _make_sim("adaptive")
    rrb = dev_rb.run(rf2["i_trace"], i_base_trace=rf2["i_trace"])
    bases.append(("Mementos_RF2", "rf_trace_2", rf2["i_trace"], rrb.completed_loops, rrb.e_harvested_actual))

    tasks = []
    group_map = {}
    e_base_map = {}
    for bname, grp, i_b, bl, eb in bases:
        group_map[bname] = grp
        e_base_map[bname] = eb
        for sh in ["square", "burst"]:
            for p in [0.02, 0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0]:
                for d in [0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.95]:
                    for dep in [0.3, 0.6, 0.8, 1.0]:
                        tasks.append((bname, i_b, bl, sh, p, d, dep))
        for p in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]:
            for dep in [0.3, 0.5, 0.7, 0.9, 1.0]:
                tasks.append((bname, i_b, bl, "sine", p, 0.5, dep))
        for d in [0.2, 0.4, 0.6, 0.8]:
            for dep in [0.4, 0.6, 0.8, 1.0]:
                tasks.append((bname, i_b, bl, "step_drop", 1.0, d, dep))
        for dep in [0.4, 0.6, 0.8, 1.0]:
            tasks.append((bname, i_b, bl, "ramp_scarcity", 1.0, 0.5, dep))

    print(f"Running S6 adaptive attacker ({len(tasks)} waveforms)...")
    with ProcessPoolExecutor() as pool:
        cand_list = list(pool.map(_eval_s3_candidate, tasks))

    X52_c = np.vstack([c.pop("f52") for c in cand_list])
    asvm_probs = asvm.predict_proba(X52_c)[:, 1]
    X_s6a_c = np.vstack([
        _build_s6a_features(
            c["res"],
            float(asvm_probs[i]),
            room_med_loops.get(group_map[c["base_trace"]], 50.0),
            room_med_e.get(group_map[c["base_trace"]], 1e-3),
        )
        for i, c in enumerate(cand_list)
    ])
    s6a_preds = clf_s6a.predict(X_s6a_c)

    # S6b: Out-of-band reference detector: flags attack if oob_deficit > 0.20
    # (Attack B has <= 5% deficit; genuine scarcity has ~0% deficit when reference is unshaded!)
    OOB_DEFICIT_THRESH = 0.20

    rows = []
    for i, c in enumerate(cand_list):
        res_a = c.pop("res")
        c.pop("i_mod")
        s6a_name = CLASS_NAMES[int(s6a_preds[i])]
        s6a_evades = s6a_name in ("benign", "mitigation_induction")

        e_dev = float(res_a.e_harvested_actual)
        e_ref_true = e_base_map[c["base_trace"]]

        # Reference under alpha=0.0 (trusted), 0.5 (partial), 1.0 (compromised)
        oob_evades = {}
        for alpha in (0.0, 0.5, 1.0):
            e_ref_obs = (1.0 - alpha) * e_ref_true + alpha * e_dev
            deficit = 1.0 - (e_dev / max(1e-12, e_ref_obs))
            oob_flags = deficit > OOB_DEFICIT_THRESH
            # Combined OOB + S6a: evades only if NEITHER S6a nor OOB flags genuine harm
            oob_evades[alpha] = bool((not oob_flags) and s6a_evades)

        rows.append({
            "seed": SEED,
            "base_trace": c["base_trace"],
            "shape": c["shape"],
            "period_s": c["period_s"],
            "duty": c["duty"],
            "depth": c["depth"],
            "progress_ratio": c["progress_ratio"],
            "progress_harm": c["progress_harm"],
            "attacker_cost_frac": c["attacker_cost_frac"],
            "s6a_pred": s6a_name,
            "s6a_evades": s6a_evades,
            "oob_trusted_evades": oob_evades[0.0],
            "oob_partial50_evades": oob_evades[0.5],
            "oob_compromised_evades": oob_evades[1.0],
        })

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "exp6_impossibility_and_oob.csv", index=False)

    print("\n=== S6a: SELF-CONTAINED + ROOM-NORMAL BASELINE (MAX EVADING HARM) ===")
    ev_6a = df[df["s6a_evades"]]
    for bname, sub in ev_6a.groupby("base_trace"):
        top = sub.sort_values("progress_harm", ascending=False).iloc[0]
        print(f"  {bname}: max_harm={top['progress_harm']:.3f}, pred={top['s6a_pred']}, shape={top['shape']}, period={top['period_s']}s, duty={top['duty']}, cost={top['attacker_cost_frac']:.3f}")

    print("\n=== S6b: OUT-OF-BAND REFERENCE DEFENSE (MAX EVADING HARM BY REFERENCE TRUST) ===")
    for col, label in [
        ("oob_trusted_evades", "Trusted OOB (alpha=0.0)"),
        ("oob_partial50_evades", "Partial OOB (alpha=0.5)"),
        ("oob_compromised_evades", "Compromised OOB (alpha=1.0)"),
    ]:
        ev_b = df[df[col]]
        max_h = ev_b["progress_harm"].max() if len(ev_b) else 0.0
        print(f"  {label}: evading_count={len(ev_b)}/{len(df)}, max_evading_harm={max_h:.3f}")

    # Plot fig_oob_defense.pdf
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(3.5, 2.3), dpi=300)
    labels = ["Self-contained\n(+room normal)", "OOB ref\n(compromised)", "OOB ref\n(50% shaded)", "OOB ref\n(trusted)"]
    vals = [
        float(df[df["s6a_evades"]]["progress_harm"].max()),
        float(df[df["oob_compromised_evades"]]["progress_harm"].max()),
        float(df[df["oob_partial50_evades"]]["progress_harm"].max()),
        float(df[df["oob_trusted_evades"]]["progress_harm"].max()),
    ]
    colors = ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c"]
    ax.bar(labels, vals, color=colors, edgecolor="black", linewidth=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_ylabel("Max evading throughput harm", fontsize=8)
    ax.set_title("S6: Self-Contained Impossibility vs OOB Escape", fontsize=7.5)
    ax.set_ylim(0, 1.12)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.grid(True, axis="y", alpha=0.3, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(results_dir / "fig_oob_defense.pdf", format="pdf", dpi=300)
    plt.close(fig)

    print(f"\nDone in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()

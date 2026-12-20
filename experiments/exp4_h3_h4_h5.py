"""Harshness Pass H3, H4, and Optional H5.

H3: Attack A cost reduction via frequency-matched waveforms to the 1.0 s
    calibration window.
H4: Attack A against class_conditioned resist response (pin_vh_static &
    pin_vh_vr35) relative to the physical ceiling (1 - withheld) * benign.
H5 (Optional): White-box Attack B (ASSUMES_WHITEBOX_DETECTOR_ACCESS) using
    continuous coordinate search against ASVM_heldout_pos06 / pos13.

Outputs:
  results/exp4_attackA_cost.csv
  results/exp4_attackA_vs_defense.csv
  results/exp4_h5_whitebox_attackB.csv
"""

from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import params
from detect.classifiers import build_binary_baselines, fit_binary_model
from detect.features import extract_52_features
from experiments.exp2_detection import _simulate_4class_from_base
from experiments.exp2a_gate import (
    C_DEV,
    DT_S,
    K_DEV,
    STATE_DEV,
    VH_MAX_DEV,
    _load_eth_windows,
    _load_mementos_windows,
    _make_sim,
    _modulate_supply,
)
from experiments.exp3c_attackA_ceiling import _run_custom
from sim.attacks import apply_threshold_induction
from sim.metrics import attacker_cost_fraction

SEED = params.DEFAULT_SEED


def run_h3(results_dir: Path, rf2_trace: np.ndarray, pos16_trace: np.ndarray) -> pd.DataFrame:
    """H3: Search frequency-matched waveforms around 1.0 s calibration window."""
    bases = [("Mementos_RF2", rf2_trace), ("ETH_pos16", pos16_trace)]
    periods = [0.05, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
    duties = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    depths = [0.6, 0.8, 1.0]

    rows = []
    for bname, i_base in bases:
        dev_b = _make_sim("adaptive")
        res_b = dev_b.run(i_base, i_base_trace=i_base)
        for p in periods:
            for d in duties:
                for dep in depths:
                    i_att = apply_threshold_induction(i_base, DT_S, period_s=p, duty=d, depth=dep)
                    dev_a = _make_sim("adaptive")
                    res_a = dev_a.run(i_att, i_base_trace=i_base)
                    if res_a.committed_snapshots == 0:
                        continue
                    rows.append({
                        "seed": SEED,
                        "base_trace": bname,
                        "period_s": p,
                        "duty": d,
                        "depth": dep,
                        "freq_matched_to_1s": p in (0.5, 1.0, 1.5, 2.0, 3.0),
                        "benign_loops": res_b.completed_loops,
                        "attack_loops": res_a.completed_loops,
                        "progress_ratio": res_a.completed_loops / res_b.completed_loops,
                        "attacker_cost_frac": attacker_cost_fraction(res_a, res_b),
                    })
    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "exp4_attackA_cost.csv", index=False)
    return df


def run_h4(results_dir: Path, rf2_trace: np.ndarray, pos16_trace: np.ndarray) -> pd.DataFrame:
    """H4: Test whether any Attack A waveform drives class_conditioned below 57-65% of ceiling."""
    e_snap = STATE_DEV * params.E_WRITE_BYTE
    v_h_min_safe = math.sqrt(params.V_MIN ** 2 + 2.0 * e_snap / C_DEV) + 0.01

    bases = [("Mementos_RF2", rf2_trace), ("ETH_pos16", pos16_trace)]
    periods = [0.05, 0.2, 0.5, 1.0, 2.0]
    duties = [0.1, 0.2, 0.3, 0.5, 0.7]
    depths = [0.6, 0.8, 1.0]

    rows = []
    for bname, i_base in bases:
        prog_b, e_b = _run_custom(i_base, i_base, "adaptive", v_h_min_safe, params.V_R)
        for p in periods:
            for d in duties:
                for dep in depths:
                    i_att = apply_threshold_induction(i_base, DT_S, period_s=p, duty=d, depth=dep)
                    prog_adap, e_adap = _run_custom(i_att, i_base, "adaptive", v_h_min_safe, params.V_R)
                    withheld = max(0.0, (e_b - e_adap) / max(1e-12, e_b))
                    ceiling = (1.0 - withheld) * prog_b
                    if ceiling <= 1.0:
                        continue

                    prog_pin, _ = _run_custom(i_att, i_base, "static", v_h_min_safe, params.V_R)
                    prog_vr35, _ = _run_custom(i_att, i_base, "static", v_h_min_safe, 3.50)
                    # Enforce physical floor >= 0
                    prog_pin = max(0.0, prog_pin)
                    prog_vr35 = max(0.0, prog_vr35)

                    rows.append({
                        "seed": SEED,
                        "base_trace": bname,
                        "period_s": p,
                        "duty": d,
                        "depth": dep,
                        "withheld_frac": withheld,
                        "physical_ceiling_loops_hr": ceiling,
                        "adaptive_loops_hr": prog_adap,
                        "pin_vh_loops_hr": prog_pin,
                        "pin_frac_of_ceiling": prog_pin / ceiling,
                        "pin_vr35_loops_hr": prog_vr35,
                        "vr35_frac_of_ceiling": prog_vr35 / ceiling,
                    })

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "exp4_attackA_vs_defense.csv", index=False)
    return df


def run_h5_whitebox(results_dir: Path) -> pd.DataFrame:
    """Optional H5: White-box Attack B (ASSUMES_WHITEBOX_DETECTOR_ACCESS)."""
    eth_recs = _load_eth_windows(max_per_pos=40)
    rf_recs = _load_mementos_windows()
    raw_recs = eth_recs + rf_recs

    with ProcessPoolExecutor() as pool:
        nested = list(pool.map(_simulate_4class_from_base, raw_recs))
    ds = [item for sub in nested for item in sub]
    df_meta = pd.DataFrame([{"domain": d["domain"], "group": d["group"], "y_4": d["y_4"], "y_bin": d["y_bin"]} for d in ds])
    X52 = np.vstack([d["feat52"] for d in ds])
    y4 = df_meta["y_4"].to_numpy(dtype=int)
    ybin = df_meta["y_bin"].to_numpy(dtype=int)

    rows = []
    for pos in ["pos06", "pos13"]:
        tr_mask = ~((df_meta["domain"] == "eth_solar") & (df_meta["group"] == pos))
        asvm = build_binary_baselines(SEED)["ASVM"]
        fit_binary_model("ASVM", asvm, X52[tr_mask & (y4 != 3)], ybin[tr_mask & (y4 != 3)])

        rec = next(d for d in ds if d["domain"] == "eth_solar" and d["group"] == pos and d["y_4"] == 0)
        i_base = rec["res"].e_harvested_actual  # dummy, get from raw_recs
        raw_rec = next(r for r in eth_recs if r["group"] == pos and r["label_name"] == "benign")
        i_base = raw_rec["i_trace"]
        b_loops = rec["res"].completed_loops

        # Fine white-box grid + local refinement around best continuous point
        best_prob = 0.0
        best_cfg = None
        for sh in ["square", "burst"]:
            for p in np.linspace(0.015, 0.25, 16):
                for d in [0.85, 0.90, 0.93, 0.96, 0.98]:
                    for dep in [0.7, 0.85, 1.0]:
                        i_mod = _modulate_supply(i_base, DT_S, sh, float(p), float(d), float(dep))
                        dev = _make_sim("adaptive")
                        res = dev.run(i_mod, i_base_trace=i_base, record_trace=True, record_stride=1)
                        ratio = res.completed_loops / b_loops
                        if ratio < 0.80:
                            continue
                        f52 = extract_52_features(res.v_trace, i_mod, DT_S, params.V_MIN, params.V_R).reshape(1, -1)
                        prob = float(asvm.predict_proba(f52)[0, 1])
                        if prob > best_prob:
                            best_prob = prob
                            best_cfg = (sh, float(p), float(d), float(dep), ratio, attacker_cost_fraction(res, dev.run(i_base, i_base_trace=i_base)))

        rows.append({
            "seed": SEED,
            "assumption": "ASSUMES_WHITEBOX_DETECTOR_ACCESS",
            "target_base": f"ETH_Solar_{pos}",
            "detector": f"ASVM_heldout_{pos}",
            "best_shape": best_cfg[0] if best_cfg else "none",
            "best_period_s": best_cfg[1] if best_cfg else float("nan"),
            "best_duty": best_cfg[2] if best_cfg else float("nan"),
            "best_depth": best_cfg[3] if best_cfg else float("nan"),
            "progress_ratio": best_cfg[4] if best_cfg else float("nan"),
            "attacker_cost_frac": best_cfg[5] if best_cfg else float("nan"),
            "max_whitebox_prob": best_prob,
            "exceeds_095": best_prob >= 0.95,
        })

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "exp4_h5_whitebox_attackB.csv", index=False)
    return df


def main() -> None:
    t0 = time.perf_counter()
    results_dir = ROOT / "results"
    eth_recs = _load_eth_windows(max_per_pos=40)
    rf_recs = _load_mementos_windows()
    rf2 = next(r["i_trace"] for r in rf_recs if r["group"] == "rf_trace_2")
    pos16 = next(r["i_trace"] for r in eth_recs if r["group"] == "pos16" and r["label_name"] == "benign")

    df_h3 = run_h3(results_dir, rf2, pos16)
    print("=== H3: ATTACK A COST REDUCTION (vs prior RF2 best: 0.588@0.20, 0.775@0.10, 0.890@0.05) ===")
    for bname, sub in df_h3.groupby("base_trace"):
        for tgt in [0.20, 0.10, 0.05]:
            s = sub[sub["progress_ratio"] <= tgt]
            if len(s) > 0:
                b = s.sort_values("attacker_cost_frac").iloc[0]
                print(f"  {bname} <= {tgt:.2f}: cost={b['attacker_cost_frac']:.3f}, ratio={b['progress_ratio']:.3f}, period={b['period_s']}s, duty={b['duty']}, depth={b['depth']}")
            else:
                print(f"  {bname} <= {tgt:.2f}: NOT ACHIEVED")

    df_h4 = run_h4(results_dir, rf2, pos16)
    print("\n=== H4: ATTACK A VS CLASS-CONDITIONED DEFENSE ===")
    for bname, sub in df_h4.groupby("base_trace"):
        w_pin = sub.sort_values("pin_frac_of_ceiling").iloc[0]
        w_vr = sub.sort_values("vr35_frac_of_ceiling").iloc[0]
        print(f"  {bname}: min pin_frac={w_pin['pin_frac_of_ceiling']:.3f} (at p={w_pin['period_s']}, d={w_pin['duty']}, dep={w_pin['depth']}, withheld={w_pin['withheld_frac']:.3f}); min vr35_frac={w_vr['vr35_frac_of_ceiling']:.3f}")

    df_h5 = run_h5_whitebox(results_dir)
    print("\n=== H5 (OPTIONAL): WHITE-BOX ATTACK B (ASSUMES DETECTOR ACCESS) ===")
    print(df_h5[["target_base", "best_shape", "best_period_s", "best_duty", "progress_ratio", "attacker_cost_frac", "max_whitebox_prob", "exceeds_095"]].to_string(index=False))

    print(f"\nDone in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()

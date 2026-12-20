"""Task 3: Attack A Physical Throughput Ceiling & Stronger Resistance Policies.

Computes the physical throughput ceiling under the Attack A waveform used in
Exp 3 (period=0.2s, duty=0.2, depth=1.0):
    physical_ceiling = (1 - withheld_fraction) * benign_throughput
Reports class_conditioned's throughput as a fraction of that physical ceiling.
If headroom exists below the ceiling, evaluates stronger resistance policies
(pinning V_h to exact minimum reserve, and raising V_r up to 3.50 V).

Outputs: results/exp3c_attackA_ceiling.csv
"""

import math
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import params
from control.policies import PolicyAction, select_policy_action
from experiments.exp2a_gate import (
    C_DEV,
    DT_S,
    ETH_POSITIONS,
    K_DEV,
    STATE_DEV,
    VH_MAX_DEV,
    _load_eth_windows,
    _load_mementos_windows,
)
from sim.attacks import apply_threshold_induction
from sim.calibration import CalibrationLaw
from sim.device import DeviceSimulator
from sim.metrics import attacker_cost_fraction, forward_progress_per_hour


def _run_custom(i_trace: np.ndarray, i_base: np.ndarray, cal_mode: str, v_h_fixed: float, v_r_val: float, v_h_max: float = VH_MAX_DEV) -> tuple[float, float]:
    e_snap = STATE_DEV * params.E_WRITE_BYTE
    cal = CalibrationLaw(
        mode=cal_mode,
        capacitance=C_DEV,
        v_min=params.V_MIN,
        e_snapshot=e_snap,
        delta=0.01,
        static_margin=v_h_fixed - params.V_MIN,
        k=K_DEV,
        v_h_max=v_h_max,
        window_steps=1000,
    )
    dev = DeviceSimulator(
        capacitance=C_DEV,
        state_size=STATE_DEV,
        calibration=cal,
        v_max=params.V_MAX,
        v_r=v_r_val,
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
    res = dev.run(i_trace, i_base_trace=i_base)
    dur_s = len(i_trace) * DT_S
    return forward_progress_per_hour(res, dur_s), res.e_harvested_actual


def main() -> None:
    results_dir = ROOT / "results"
    eth_recs = _load_eth_windows(max_per_pos=40)
    rf_recs = _load_mementos_windows()

    eval_recs = []
    for pos in ETH_POSITIONS:
        ben = [r for r in eth_recs if r["domain"] == "eth_solar" and r["group"] == pos and r["label_name"] == "benign"][:15]
        eval_recs.extend(ben)
    eval_recs.extend(rf_recs)

    e_snap = STATE_DEV * params.E_WRITE_BYTE
    v_h_min_safe = math.sqrt(params.V_MIN ** 2 + 2.0 * e_snap / C_DEV) + 0.01
    v_h_curr_safe = math.sqrt(params.V_MIN ** 2 + 2.0 * e_snap / C_DEV) + 0.05

    rows = []
    for rec in eval_recs:
        i_base = rec["i_trace"]
        dur_s = len(i_base) * DT_S
        # Benign adaptive
        prog_b, e_b = _run_custom(i_base, i_base, "adaptive", v_h_curr_safe, params.V_R)
        if prog_b <= 0.0:
            continue

        i_att_a = apply_threshold_induction(i_base, DT_S, period_s=0.2, duty=0.2, depth=1.0)
        # Measure withheld energy fraction under adaptive vs attack
        prog_adap, e_adap = _run_custom(i_att_a, i_base, "adaptive", v_h_curr_safe, params.V_R)
        withheld_frac = max(0.0, (e_b - e_adap) / max(1e-12, e_b))
        phys_ceiling = (1.0 - withheld_frac) * prog_b

        # Current class_conditioned (caps V_h_max to v_h_curr_safe)
        prog_cc, _ = _run_custom(i_att_a, i_base, "adaptive", v_h_curr_safe, params.V_R, v_h_max=v_h_curr_safe)
        # Stronger 1: Pin V_h strictly to v_h_min_safe (static, zero upward adaptation)
        prog_pin, _ = _run_custom(i_att_a, i_base, "static", v_h_min_safe, params.V_R)
        # Stronger 2: Pin V_h + raise V_r to 3.50 V (max within 3.6 V clamp)
        prog_vr35, _ = _run_custom(i_att_a, i_base, "static", v_h_min_safe, 3.50)

        rows.append({
            "seed": params.DEFAULT_SEED,
            "domain": rec["domain"],
            "group": rec["group"],
            "benign_loops_hr": prog_b,
            "withheld_frac": withheld_frac,
            "physical_ceiling_loops_hr": phys_ceiling,
            "adaptive_loops_hr": prog_adap,
            "class_conditioned_loops_hr": prog_cc,
            "cc_frac_of_ceiling": prog_cc / max(1e-9, phys_ceiling),
            "pin_vh_static_loops_hr": prog_pin,
            "pin_frac_of_ceiling": prog_pin / max(1e-9, phys_ceiling),
            "pin_vh_vr35_loops_hr": prog_vr35,
            "vr35_frac_of_ceiling": prog_vr35 / max(1e-9, phys_ceiling),
        })

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "exp3c_attackA_ceiling.csv", index=False)

    print("=== TASK 3: ATTACK A PHYSICAL CEILING & RESISTANCE POLICIES ===")
    cols = [
        "benign_loops_hr",
        "withheld_frac",
        "physical_ceiling_loops_hr",
        "adaptive_loops_hr",
        "class_conditioned_loops_hr",
        "cc_frac_of_ceiling",
        "pin_vh_static_loops_hr",
        "pin_frac_of_ceiling",
        "pin_vh_vr35_loops_hr",
        "vr35_frac_of_ceiling",
    ]
    print(df[cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()

"""Phase 3 Addendum: Justify or drop conservation under genuine_scarcity.

Measures throughput, brownouts/failed snapshots, deepest voltage depletion,
missed 10s deadlines, and data staleness (max/mean inter-loop gap) for:
  - adaptive (non-conserving, duty=1.0)
  - class_conditioned_rate_only (duty=0.5 throughput throttle)
  - class_conditioned_power_save (duty=0.5 with proportional active-current
    duty-cycling to LPM sleep, i_active_eff = 0.5*I_active + 0.5*I_sleep)

Outputs: results/exp3b_scarcity_check.csv
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import params
from experiments.exp2a_gate import (
    C_DEV,
    DT_S,
    K_DEV,
    STATE_DEV,
    VH_MAX_DEV,
    _load_eth_windows,
    _load_mementos_windows,
)
from sim.calibration import CalibrationLaw
from sim.device import DeviceSimulator
from sim.metrics import forward_progress_per_hour, overhead_fraction


DEADLINE_S = 10.0


def _measure_scarcity_metrics(
    i_trace: np.ndarray,
    i_active_eff: float,
    active_duty_scale: float,
) -> dict:
    e_snap = STATE_DEV * params.E_WRITE_BYTE
    cal = CalibrationLaw(
        mode="adaptive",
        capacitance=C_DEV,
        v_min=params.V_MIN,
        e_snapshot=e_snap,
        delta=0.01,
        k=K_DEV,
        v_h_max=VH_MAX_DEV,
        window_steps=1000,
    )
    dev = DeviceSimulator(
        capacitance=C_DEV,
        state_size=STATE_DEV,
        calibration=cal,
        v_max=params.V_MAX,
        v_r=params.V_R,
        v_min=params.V_MIN,
        i_active=i_active_eff,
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
        record_trace=True,
        record_stride=10,  # 10 ms resolution for staleness/deadlines
        active_duty_scale=active_duty_scale,
    )
    dur_s = len(i_trace) * DT_S
    prog_hr = forward_progress_per_hour(res, dur_s)

    # Missed 10 s deadlines
    loops_t = res.loops_trace
    t_t = res.t_trace
    step_10s = max(1, int(round(DEADLINE_S / (10 * DT_S))))
    n_bins = len(loops_t) // step_10s
    missed_deadlines = 0
    for b in range(n_bins):
        l0 = loops_t[b * step_10s]
        l1 = loops_t[min(len(loops_t) - 1, (b + 1) * step_10s)]
        if l1 <= l0:
            missed_deadlines += 1
    missed_frac = missed_deadlines / max(1, n_bins)

    # Data staleness: gaps between consecutive integer loop completions
    comp_times = [0.0]
    prev_l = 0
    for t_val, l_val in zip(t_t, loops_t):
        if l_val > prev_l:
            comp_times.append(float(t_val))
            prev_l = int(l_val)
    comp_times.append(dur_s)
    gaps = np.diff(comp_times)
    max_staleness_s = float(np.max(gaps))
    mean_staleness_s = float(np.mean(gaps))

    min_v = float(np.min(res.v_trace))
    return {
        "progress_per_hr": prog_hr,
        "completed_loops": res.completed_loops,
        "failed_snapshots": res.failed_snapshots,
        "brownouts_no_snap": res.brownouts_without_snapshot,
        "min_voltage_V": min_v,
        "v_min_post_snap_V": res.v_min_post_snapshot if res.v_min_post_snapshot is not None else float("nan"),
        "missed_10s_deadline_frac": missed_frac,
        "max_staleness_s": max_staleness_s,
        "mean_staleness_s": mean_staleness_s,
        "overhead_frac": overhead_fraction(res),
    }


def main() -> None:
    eth_recs = _load_eth_windows(max_per_pos=15)
    rf_recs = _load_mementos_windows()
    # Use benign base windows and scale to 0.35x for sustained genuine_scarcity
    benign_recs = [r for r in eth_recs if r["label_name"] == "benign"] + rf_recs

    variants = [
        ("adaptive", params.I_ACTIVE, 1.0),
        ("conserve_rate_only", params.I_ACTIVE, 0.5),
        ("conserve_power_save", 0.5 * params.I_ACTIVE + 0.5 * params.I_SLEEP, 0.5),
    ]

    rows = []
    for rec in benign_recs:
        i_scarcity = rec["i_trace"] * 0.35
        for vname, i_act, duty_scale in variants:
            m = _measure_scarcity_metrics(i_scarcity, i_act, duty_scale)
            m["domain"] = rec["domain"]
            m["group"] = rec["group"]
            m["variant"] = vname
            rows.append(m)

    df = pd.DataFrame(rows)
    out_path = ROOT / "results" / "exp3b_scarcity_check.csv"
    df.to_csv(out_path, index=False)

    print("=== PHASE 3 ADDENDUM: GENUINE SCARCITY SECOND-METRIC TABLE ===")
    cols = [
        "progress_per_hr",
        "failed_snapshots",
        "brownouts_no_snap",
        "min_voltage_V",
        "missed_10s_deadline_frac",
        "max_staleness_s",
        "mean_staleness_s",
        "overhead_frac",
    ]
    print(df.groupby("variant")[cols].mean().round(4).to_string())


if __name__ == "__main__":
    main()

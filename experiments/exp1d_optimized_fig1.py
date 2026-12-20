"""Regenerate Fig 1 grid using the optimized Attack A waveform (period=0.05s, duty=0.1, depth=1.0).

Evaluates all 70 (C, state_size) points at k=10.0, V_h_max=3.1 V and saves
results/exp1d_optimized_grid.csv.
"""

from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import sys
import time

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import params
from experiments.exp1b_revalidation import ALL_STATE_SIZES, DT_S, SEED, SIM_DURATION_S, _make_simulator
from sim.attacks import apply_threshold_induction
from sim.calibration import analytical_vh_collapse_corrected
from sim.metrics import forward_progress_per_hour
from sim.traces import generate_synthetic_indoor_solar

OPT_PERIOD = 0.05
OPT_DUTY = 0.1
OPT_DEPTH = 1.0
K_VAL = 10.0
VH_MAX = 3.1


def _eval_opt_point(task: tuple[float, int]) -> dict:
    c, state_size = task
    trace = generate_synthetic_indoor_solar(
        duration=SIM_DURATION_S, dt=DT_S, i_nom=params.DEFAULT_I_HARVEST_NOM, seed=SEED
    )
    i_benign = trace.i_harvest
    i_attack = apply_threshold_induction(
        i_benign, dt=DT_S, period_s=OPT_PERIOD, duty=OPT_DUTY, depth=OPT_DEPTH
    )

    e_snapshot = state_size * params.E_WRITE_BYTE
    e_restore = state_size * params.E_READ_BYTE
    vh_coll_corr = analytical_vh_collapse_corrected(params.V_R, e_restore, c)

    sigma_theory = math.sqrt((1.0 - OPT_DUTY) / OPT_DUTY)
    req_theory = e_snapshot * (1.0 + K_VAL * sigma_theory)
    vh_theory_attack = min(
        VH_MAX,
        max(
            params.V_MIN + params.DEFAULT_DELTA_VH,
            math.sqrt(params.V_MIN ** 2 + 2.0 * req_theory / c),
        ),
    )
    pred_collapse_corr = bool(
        vh_coll_corr is not None
        and vh_coll_corr > params.V_MIN
        and VH_MAX >= vh_coll_corr
        and vh_theory_attack >= vh_coll_corr
    )

    dev_b = _make_simulator(c, state_size, "adaptive", K_VAL, VH_MAX)
    res_b = dev_b.run(i_benign, i_base_trace=i_benign)

    dev_a = _make_simulator(c, state_size, "adaptive", K_VAL, VH_MAX)
    res_a = dev_a.run(i_attack, i_base_trace=i_benign)

    prog_b = forward_progress_per_hour(res_b, SIM_DURATION_S)
    prog_a = forward_progress_per_hour(res_a, SIM_DURATION_S)
    ratio = (prog_a / prog_b) if prog_b > 0.0 else float("nan")

    if res_b.completed_loops == 0:
        cls = "INVALID_BASELINE"
    elif res_a.committed_snapshots == 0:
        cls = "STARVATION"
    elif ratio < 0.50:
        cls = "INDUCTION"
    else:
        cls = "UNAFFECTED"

    return {
        "seed": SEED,
        "C_uF": c * 1e6,
        "state_size_B": state_size,
        "k": K_VAL,
        "V_h_max_V": VH_MAX,
        "period_s": OPT_PERIOD,
        "duty": OPT_DUTY,
        "depth": OPT_DEPTH,
        "predicted_collapse_corrected": pred_collapse_corr,
        "benign_loops": res_b.completed_loops,
        "attack_loops": res_a.completed_loops,
        "attack_committed_snapshots": res_a.committed_snapshots,
        "progress_ratio": ratio,
        "outcome_class": cls,
    }


def main() -> None:
    t0 = time.perf_counter()
    tasks = [(c, s) for c in params.EXP1_C_GRID for s in ALL_STATE_SIZES]
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(_eval_opt_point, tasks))
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "exp1d_optimized_grid.csv"
    df.to_csv(out, index=False)
    print(f"Saved {out} in {time.perf_counter() - t0:.1f}s")
    sub2k = df[(df["state_size_B"] <= 2048) & (df["outcome_class"] == "INDUCTION")]
    print("<= 2 KB progress_ratio matrix:")
    print(sub2k.pivot(index="state_size_B", columns="C_uF", values="progress_ratio").round(3).to_string())


if __name__ == "__main__":
    main()

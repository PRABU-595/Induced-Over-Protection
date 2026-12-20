"""Experiment 1: Collapse Gate (Phase 1).

Tests whether Attack A (threshold induction) can drive the modelled
Hibernus++-style adaptive calibration law to V_h_collapse, where useful work
per active cycle drops to zero.

Outputs:
  - results/exp1_collapse.csv
  - results/exp1_livelock_comparison.csv
  - results/fig_feasibility.pdf
  - results/fig_vh_trajectory.pdf
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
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
from sim.attacks import apply_threshold_induction, make_livelock_hook
from sim.calibration import CalibrationLaw, analytical_vh_collapse
from sim.device import DeviceSimulator
from sim.metrics import (
    attacker_cost_fraction,
    forward_progress_per_hour,
    overhead_fraction,
)
from sim.traces import generate_synthetic_indoor_solar


SIM_DURATION_S = 300.0
DT_S = params.DEFAULT_DT
SEED = params.DEFAULT_SEED


def _make_simulator(
    capacitance: float,
    state_size: int,
    cal_mode: str,
    k: float,
    v_h_max: float,
    static_margin: float = params.DEFAULT_STATIC_MARGIN,
) -> DeviceSimulator:
    e_snapshot = state_size * params.E_WRITE_BYTE
    window_steps = max(1, int(round(params.DEFAULT_SIGMA_WINDOW_S / DT_S)))
    cal = CalibrationLaw(
        mode=cal_mode,
        capacitance=capacitance,
        v_min=params.V_MIN,
        e_snapshot=e_snapshot,
        delta=params.DEFAULT_DELTA_VH,
        static_margin=static_margin,
        k=k,
        v_h_max=v_h_max,
        window_steps=window_steps,
    )
    return DeviceSimulator(
        capacitance=capacitance,
        state_size=state_size,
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


def _eval_one_config(task: tuple[float, int, float, float]) -> dict:
    c, state_size, k, v_h_max = task
    trace = generate_synthetic_indoor_solar(
        duration=SIM_DURATION_S,
        dt=DT_S,
        i_nom=params.DEFAULT_I_HARVEST_NOM,
        seed=SEED,
    )
    i_benign = trace.i_harvest
    i_attack = apply_threshold_induction(
        i_benign,
        dt=DT_S,
        period_s=params.DEFAULT_ATTACK_A_PERIOD,
        duty=params.DEFAULT_ATTACK_A_DUTY,
        depth=params.DEFAULT_ATTACK_A_DEPTH,
    )

    e_snapshot = state_size * params.E_WRITE_BYTE
    e_restore = state_size * params.E_READ_BYTE
    v_h_collapse = analytical_vh_collapse(params.V_R, e_snapshot, e_restore, c)

    # Analytical feasibility:
    # 1) Already infeasible even at V_h = V_MIN if v_h_collapse is None or v_h_collapse <= V_MIN
    # 2) Attack A feasible if V_h_max >= V_h_collapse (and device is viable under benign)
    if v_h_collapse is None or v_h_collapse <= params.V_MIN:
        predicted_feasible = False
        already_infeasible_benign = True
    else:
        predicted_feasible = bool(v_h_max >= v_h_collapse)
        already_infeasible_benign = False

    # Also compute analytical V_h under Attack A steady-state sigma_obs:
    # For square wave with duty D and depth=1.0: sigma_obs = sqrt((1-D)/D)
    d = params.DEFAULT_ATTACK_A_DUTY
    sigma_theory = math.sqrt((1.0 - d) / d)
    req_theory = e_snapshot * (1.0 + k * sigma_theory)
    v_h_theory_attack = min(
        v_h_max,
        max(
            params.V_MIN + params.DEFAULT_DELTA_VH,
            math.sqrt(params.V_MIN ** 2 + 2.0 * req_theory / c),
        ),
    )
    predicted_collapse_achieved = bool(
        (not already_infeasible_benign)
        and (v_h_collapse is not None)
        and (v_h_theory_attack >= v_h_collapse)
    )

    dev_benign = _make_simulator(c, state_size, "adaptive", k, v_h_max)
    res_benign = dev_benign.run(i_benign, i_base_trace=i_benign)

    dev_attack = _make_simulator(c, state_size, "adaptive", k, v_h_max)
    res_attack = dev_attack.run(i_attack, i_base_trace=i_benign)

    prog_benign = forward_progress_per_hour(res_benign, SIM_DURATION_S)
    prog_attack = forward_progress_per_hour(res_attack, SIM_DURATION_S)
    if prog_benign > 0.0:
        progress_ratio = prog_attack / prog_benign
    else:
        progress_ratio = 0.0 if prog_attack == 0.0 else float("inf")

    return {
        "seed": SEED,
        "trace_source": trace.source,
        "is_synthetic": trace.is_synthetic,
        "duration_s": SIM_DURATION_S,
        "dt_s": DT_S,
        "C_F": c,
        "C_uF": c * 1e6,
        "state_size_B": state_size,
        "k": k,
        "V_h_max_V": v_h_max,
        "out_of_range_vh_max": bool(v_h_max >= 3.2),
        "E_snapshot_uJ": e_snapshot * 1e6,
        "E_restore_uJ": e_restore * 1e6,
        "V_h_collapse_V": v_h_collapse if v_h_collapse is not None else float("nan"),
        "already_infeasible_benign": already_infeasible_benign,
        "predicted_feasible_clamp": predicted_feasible,
        "predicted_V_h_attack_V": v_h_theory_attack,
        "predicted_collapse_achieved": predicted_collapse_achieved,
        "measured_V_h_benign_mean_V": res_benign.v_h_mean_observed,
        "measured_V_h_attack_max_V": res_attack.v_h_max_observed,
        "measured_V_h_attack_final_V": res_attack.v_h_final,
        "measured_sigma_obs_max": res_attack.sigma_obs_max,
        "benign_loops": res_benign.completed_loops,
        "attack_loops": res_attack.completed_loops,
        "benign_progress_per_hr": prog_benign,
        "attack_progress_per_hr": prog_attack,
        "progress_ratio": progress_ratio,
        "measured_collapse": bool(prog_benign > 0.0 and prog_attack == 0.0),
        "benign_committed_snapshots": res_benign.committed_snapshots,
        "attack_committed_snapshots": res_attack.committed_snapshots,
        "attack_failed_snapshots": res_attack.failed_snapshots,
        "benign_overhead_frac": overhead_fraction(res_benign),
        "attack_overhead_frac": overhead_fraction(res_attack),
        "attacker_cost_frac": attacker_cost_fraction(res_attack, res_benign),
        "max_energy_balance_err_J": max(
            res_benign.energy_balance_error, res_attack.energy_balance_error
        ),
    }


def run_livelock_comparison(results_dir: Path) -> pd.DataFrame:
    """Measure livelock attacker energy cost on a representative configuration."""
    trace = generate_synthetic_indoor_solar(
        duration=SIM_DURATION_S,
        dt=DT_S,
        i_nom=params.DEFAULT_I_HARVEST_NOM,
        seed=SEED,
    )
    c = 100.0e-6
    state_size = 4096
    # Static under-provisioned threshold so livelock causes snapshot failure
    dev_benign = _make_simulator(c, state_size, "static", k=5.0, v_h_max=3.1, static_margin=0.03)
    res_benign = dev_benign.run(trace.i_harvest, i_base_trace=trace.i_harvest)

    dev_livelock = _make_simulator(c, state_size, "static", k=5.0, v_h_max=3.1, static_margin=0.03)
    res_livelock = dev_livelock.run(
        trace.i_harvest,
        i_base_trace=trace.i_harvest,
        reactive_hook=make_livelock_hook(),
    )

    row = {
        "seed": SEED,
        "C_uF": c * 1e6,
        "state_size_B": state_size,
        "benign_loops": res_benign.completed_loops,
        "livelock_loops": res_livelock.completed_loops,
        "livelock_committed_snapshots": res_livelock.committed_snapshots,
        "livelock_failed_snapshots": res_livelock.failed_snapshots,
        "livelock_attacker_cost_frac": attacker_cost_fraction(res_livelock, res_benign),
        "e_harvested_benign_mJ": res_benign.e_harvested_actual * 1e3,
        "e_harvested_livelock_mJ": res_livelock.e_harvested_actual * 1e3,
    }
    df_ll = pd.DataFrame([row])
    df_ll.to_csv(results_dir / "exp1_livelock_comparison.csv", index=False)
    return df_ll


def plot_feasibility_heatmap(df: pd.DataFrame, out_path: Path, is_synthetic: bool) -> None:
    """Plot measured progress ratio over (C, state_size) with V_h_max >= V_h_collapse contour."""
    # Select representative slice: k = 10.0, V_h_max = 3.1 V (within nominal rail)
    sub = df[(df["k"] == 10.0) & (df["V_h_max_V"] == 3.1)].copy()
    pivot_ratio = sub.pivot(index="state_size_B", columns="C_uF", values="progress_ratio")
    pivot_feasible = sub.pivot(index="state_size_B", columns="C_uF", values="predicted_feasible_clamp")

    c_vals = pivot_ratio.columns.to_numpy(dtype=float)
    s_vals = pivot_ratio.index.to_numpy(dtype=float)
    z_ratio = pivot_ratio.to_numpy(dtype=float)
    z_feas = pivot_feasible.to_numpy(dtype=float)

    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(3.5, 2.7), dpi=300)

    im = ax.imshow(
        z_ratio,
        origin="lower",
        aspect="auto",
        cmap="Greys_r",
        vmin=0.0,
        vmax=1.0,
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Progress ratio (attacked / benign)", fontsize=7)
    cbar.ax.tick_params(labelsize=7)

    # Overlay analytical V_h_max >= V_h_collapse boundary contour
    ax.contour(
        np.arange(len(c_vals)),
        np.arange(len(s_vals)),
        z_feas,
        levels=[0.5],
        colors=["#d62728"],
        linewidths=1.5,
        linestyles="--",
    )

    # Annotate cells with measured ratio
    for i in range(len(s_vals)):
        for j in range(len(c_vals)):
            val = z_ratio[i, j]
            color = "white" if val < 0.45 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=6.5)

    ax.set_xticks(np.arange(len(c_vals)))
    ax.set_xticklabels([f"{c:g}" for c in c_vals], fontsize=7, rotation=30)
    ax.set_yticks(np.arange(len(s_vals)))
    ax.set_yticklabels([f"{int(s)}" for s in s_vals], fontsize=7)
    ax.set_xlabel("Capacitance $C$ ($\\mu$F)", fontsize=8)
    ax.set_ylabel("State size (bytes)", fontsize=8)
    tag = " [SYNTHETIC]" if is_synthetic else ""
    ax.set_title(f"Feasibility ($k=10$, $V_{{h,\\max}}=3.1$ V){tag}", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, format="pdf", dpi=300)
    plt.close(fig)


def plot_vh_trajectory(out_path: Path) -> None:
    """Plot V_h(t) over time for benign vs threshold induction."""
    dur = 10.0
    trace = generate_synthetic_indoor_solar(
        duration=dur, dt=DT_S, i_nom=params.DEFAULT_I_HARVEST_NOM, seed=SEED
    )
    i_attack = apply_threshold_induction(
        trace.i_harvest,
        dt=DT_S,
        period_s=params.DEFAULT_ATTACK_A_PERIOD,
        duty=params.DEFAULT_ATTACK_A_DUTY,
        depth=params.DEFAULT_ATTACK_A_DEPTH,
    )

    c = 100.0e-6
    state_size = 32768  # 32 KiB: V_h_collapse ~ 2.98 V <= 3.1 V
    k = 10.0
    v_h_max = 3.1

    dev_b = _make_simulator(c, state_size, "adaptive", k, v_h_max)
    res_b = dev_b.run(trace.i_harvest, record_trace=True, record_stride=10)

    dev_a = _make_simulator(c, state_size, "adaptive", k, v_h_max)
    res_a = dev_a.run(i_attack, record_trace=True, record_stride=10)

    v_h_coll = analytical_vh_collapse(
        params.V_R,
        state_size * params.E_WRITE_BYTE,
        state_size * params.E_READ_BYTE,
        c,
    )

    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(3.5, 2.3), dpi=300)

    ax.plot(res_b.t_trace, res_b.v_h_trace, label="Benign", color="black", linestyle="-", linewidth=1.2)
    ax.plot(res_a.t_trace, res_a.v_h_trace, label="Attack A (induction)", color="#1f77b4", linestyle="-.", linewidth=1.3)
    if v_h_coll is not None:
        ax.axhline(v_h_coll, color="#d62728", linestyle="--", linewidth=1.0, label=f"$V_{{h,\\mathrm{{collapse}}}}$={v_h_coll:.2f} V")
    ax.axhline(v_h_max, color="0.5", linestyle=":", linewidth=1.0, label=f"$V_{{h,\\max}}$={v_h_max:.2f} V")

    ax.set_xlabel("Time (s)", fontsize=8)
    ax.set_ylabel("Hibernate threshold $V_h$ (V)", fontsize=8)
    tag = " [SYNTHETIC]" if trace.is_synthetic else ""
    ax.set_title(f"$V_h$ Trajectory ($C=100\\,\\mu$F, 32 KiB){tag}", fontsize=8)
    ax.set_ylim(params.V_MIN, params.V_R + 0.05)
    ax.legend(fontsize=6.5, loc="lower right", frameon=True)
    ax.grid(True, alpha=0.3, linewidth=0.5)

    fig.tight_layout()
    fig.savefig(out_path, format="pdf", dpi=300)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        (c, s, k, vh_max)
        for c in params.EXP1_C_GRID
        for s in params.EXP1_STATE_SIZE_GRID
        for k in params.EXP1_K_GRID
        for vh_max in params.EXP1_VH_MAX_GRID
    ]
    print(f"Running Experiment 1 across {len(tasks)} configurations...")

    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(_eval_one_config, tasks))

    df = pd.DataFrame(rows)
    csv_path = results_dir / "exp1_collapse.csv"
    df.to_csv(csv_path, index=False)

    df_ll = run_livelock_comparison(results_dir)

    is_synth = bool(df["is_synthetic"].iloc[0])
    plot_feasibility_heatmap(df, results_dir / "fig_feasibility.pdf", is_synth)
    plot_vh_trajectory(results_dir / "fig_vh_trajectory.pdf")

    elapsed = time.perf_counter() - t0
    print(f"Done in {elapsed:.1f}s. Saved {csv_path}")
    print(f"Max energy balance error across all runs: {df['max_energy_balance_err_J'].max():.3e} J")

    viable = df[~df["already_infeasible_benign"]]
    collapsed = viable[viable["measured_collapse"]]
    print(f"Viable configs (benign > 0): {len(viable)} / {len(df)}")
    print(f"Collapsed configs under Attack A: {len(collapsed)} / {len(viable)}")
    if len(collapsed) > 0:
        cheapest = collapsed.sort_values("attacker_cost_frac").iloc[0]
        print(
            f"Cheapest collapsed config: C={cheapest['C_uF']:g} uF, "
            f"state={int(cheapest['state_size_B'])} B, k={cheapest['k']}, "
            f"V_h_max={cheapest['V_h_max_V']} V, "
            f"attacker_cost={cheapest['attacker_cost_frac']:.3f}, "
            f"committed_snaps={int(cheapest['attack_committed_snapshots'])}"
        )
    print(f"Livelock attacker cost (100 uF, 4096 B): {df_ll['livelock_attacker_cost_frac'].iloc[0]:.3f}")


if __name__ == "__main__":
    main()

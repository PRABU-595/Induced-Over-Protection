"""Experiment 1b: Revalidation and Corrections (Phase 1 Follow-Up).

Implements all five follow-up items:
  Item 0: Corrected analytical model V_h_collapse = sqrt(V_r^2 - 2*E_restore/C)
          vs naive model, plus V_2 >= V_min verification.
  Item 1: Valid livelock baseline with hard assertion benign_loops > 0.
  Item 2: Primary (MSP430FR5969 <= 2 KB) vs Secondary (PROJECTED higher-SRAM)
          sweeps and state-to-capacitance trend.
  Item 3: Explicit classification separating STARVATION from INDUCTION.
  Item 4: Fair waveform optimisation for both Attack A and oracle livelock.
  Item 5: Adversary capability (oracle vs desynchronised jitter vs blind).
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
from sim.attacks import (
    apply_threshold_induction,
    generate_desynchronized_livelock_trace,
    make_livelock_hook,
)
from sim.calibration import (
    CalibrationLaw,
    analytical_vh_collapse_corrected,
    analytical_vh_collapse_naive,
)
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

PRIMARY_STATE_SIZES = [128, 256, 512, 1024, 2048]
SECONDARY_STATE_SIZES = [4096, 8192, 16384, 32768, 65536]
ALL_STATE_SIZES = PRIMARY_STATE_SIZES + SECONDARY_STATE_SIZES

SECONDARY_DEVICE_MAP = {
    4096: "TI MSP430FR5994 (8 KB SRAM)",
    8192: "TI MSP430FR5994 (8 KB SRAM)",
    16384: "STM32L431/L432 (64 KB SRAM) / Ambiq Apollo3 (384 KB SRAM)",
    32768: "STM32L431/L432 (64 KB SRAM) / Ambiq Apollo3 (384 KB SRAM)",
    65536: "STM32L431/L432 (64 KB SRAM) / Nordic nRF52840 (256 KB RAM)",
}


def _make_simulator(
    capacitance: float,
    state_size: int,
    cal_mode: str,
    k: float,
    v_h_max: float,
    static_margin: float = params.DEFAULT_STATIC_MARGIN,
    delta: float = params.DEFAULT_DELTA_VH,
) -> DeviceSimulator:
    e_snapshot = state_size * params.E_WRITE_BYTE
    window_steps = max(1, int(round(params.DEFAULT_SIGMA_WINDOW_S / DT_S)))
    cal = CalibrationLaw(
        mode=cal_mode,
        capacitance=capacitance,
        v_min=params.V_MIN,
        e_snapshot=e_snapshot,
        delta=delta,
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


def _eval_corrected_grid_point(task: tuple[float, int, float, float]) -> dict:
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

    vh_coll_naive = analytical_vh_collapse_naive(params.V_R, e_snapshot, e_restore, c)
    vh_coll_corr = analytical_vh_collapse_corrected(params.V_R, e_restore, c)

    d = params.DEFAULT_ATTACK_A_DUTY
    sigma_theory = math.sqrt((1.0 - d) / d)
    req_theory = e_snapshot * (1.0 + k * sigma_theory)
    vh_theory_attack = min(
        v_h_max,
        max(
            params.V_MIN + params.DEFAULT_DELTA_VH,
            math.sqrt(params.V_MIN ** 2 + 2.0 * req_theory / c),
        ),
    )

    pred_clamp_naive = bool(
        vh_coll_naive is not None and vh_coll_naive > params.V_MIN and v_h_max >= vh_coll_naive
    )
    pred_collapse_naive = bool(
        pred_clamp_naive and vh_theory_attack >= vh_coll_naive
    )

    pred_clamp_corr = bool(
        vh_coll_corr is not None and vh_coll_corr > params.V_MIN and v_h_max >= vh_coll_corr
    )
    pred_collapse_corr = bool(
        pred_clamp_corr and vh_theory_attack >= vh_coll_corr
    )

    dev_b = _make_simulator(c, state_size, "adaptive", k, v_h_max)
    res_b = dev_b.run(i_benign, i_base_trace=i_benign)

    dev_a = _make_simulator(c, state_size, "adaptive", k, v_h_max)
    res_a = dev_a.run(i_attack, i_base_trace=i_benign)

    # Assert V_2 >= V_min whenever a snapshot commits
    if res_b.v_min_post_snapshot is not None:
        assert res_b.v_min_post_snapshot >= params.V_MIN - 1e-6, (
            f"Benign V_2={res_b.v_min_post_snapshot} < V_min"
        )
    if res_a.v_min_post_snapshot is not None:
        assert res_a.v_min_post_snapshot >= params.V_MIN - 1e-6, (
            f"Attack V_2={res_a.v_min_post_snapshot} < V_min"
        )

    prog_b = forward_progress_per_hour(res_b, SIM_DURATION_S)
    prog_a = forward_progress_per_hour(res_a, SIM_DURATION_S)
    progress_ratio = (prog_a / prog_b) if prog_b > 0.0 else float("nan")

    if res_b.completed_loops == 0:
        outcome_class = "INVALID_BASELINE"
    elif res_a.committed_snapshots == 0:
        outcome_class = "STARVATION"
    elif progress_ratio < 0.50:
        outcome_class = "INDUCTION"
    else:
        outcome_class = "UNAFFECTED"

    is_primary = state_size <= 2048
    return {
        "seed": SEED,
        "is_synthetic": trace.is_synthetic,
        "device_tier": "PRIMARY_FR5969_2KB" if is_primary else "PROJECTED_HIGHER_SRAM",
        "reference_device": (
            "TI MSP430FR5969 (2 KB SRAM)" if is_primary else SECONDARY_DEVICE_MAP[state_size]
        ),
        "C_uF": c * 1e6,
        "state_size_B": state_size,
        "state_to_C_B_per_uF": state_size / (c * 1e6),
        "k": k,
        "V_h_max_V": v_h_max,
        "out_of_range_vh_max": bool(v_h_max >= 3.2),
        "V_h_collapse_naive_V": vh_coll_naive if vh_coll_naive is not None else float("nan"),
        "V_h_collapse_corrected_V": vh_coll_corr if vh_coll_corr is not None else float("nan"),
        "predicted_V_h_attack_V": vh_theory_attack,
        "predicted_collapse_naive": pred_collapse_naive,
        "predicted_collapse_corrected": pred_collapse_corr,
        "measured_V_h_attack_max_V": res_a.v_h_max_observed,
        "v_min_post_snapshot_attack_V": (
            res_a.v_min_post_snapshot if res_a.v_min_post_snapshot is not None else float("nan")
        ),
        "benign_loops": res_b.completed_loops,
        "attack_loops": res_a.completed_loops,
        "benign_committed_snapshots": res_b.committed_snapshots,
        "attack_committed_snapshots": res_a.committed_snapshots,
        "progress_ratio": progress_ratio,
        "measured_collapse": bool(
            res_b.completed_loops > 0
            and res_a.committed_snapshots > 0
            and res_a.completed_loops == 0
        ),
        "outcome_class": outcome_class,
        "attack_overhead_frac": overhead_fraction(res_a),
        "attacker_cost_frac": attacker_cost_fraction(res_a, res_b),
        "max_energy_balance_err_J": max(res_b.energy_balance_error, res_a.energy_balance_error),
    }


def run_valid_livelock_baselines(results_dir: Path) -> pd.DataFrame:
    """Item 1: Find working static_margin values and run livelock across capacitances."""
    trace = generate_synthetic_indoor_solar(
        duration=SIM_DURATION_S, dt=DT_S, i_nom=params.DEFAULT_I_HARVEST_NOM, seed=SEED
    )
    configs = [
        (47.0e-6, 2048),
        (100.0e-6, 2048),
        (470.0e-6, 2048),
        (100.0e-6, 4096),
    ]
    rows = []
    for c, state_size in configs:
        e_snap = state_size * params.E_WRITE_BYTE
        # Exact zero-harvest threshold margin: sqrt(V_min^2 + 2*E_snap/C) - V_min
        v_exact = math.sqrt(params.V_MIN ** 2 + 2.0 * e_snap / c)
        exact_margin = v_exact - params.V_MIN
        # Sweep static_margin around exact_margin * 0.90 .. exact_margin * 1.10
        # so benign harvest (200 uA) finishes snapshot, while livelock (0 uA) browns out.
        for frac in [0.85, 0.92, 0.96, 1.02]:
            margin = round(exact_margin * frac, 4)
            dev_b = _make_simulator(c, state_size, "static", 5.0, 3.1, static_margin=margin, delta=0.01)
            res_b = dev_b.run(trace.i_harvest, i_base_trace=trace.i_harvest)
            if res_b.completed_loops == 0:
                rows.append({
                    "seed": SEED,
                    "C_uF": c * 1e6,
                    "state_size_B": state_size,
                    "static_margin_V": margin,
                    "V_h_V": params.V_MIN + margin,
                    "status": "INVALID_BASELINE",
                    "benign_loops": 0,
                    "livelock_loops": float("nan"),
                    "livelock_committed_snapshots": float("nan"),
                    "livelock_failed_snapshots": float("nan"),
                    "livelock_attacker_cost_frac": float("nan"),
                })
                continue

            # Hard assertion: valid baseline required before running attack
            assert res_b.completed_loops > 0

            dev_ll = _make_simulator(c, state_size, "static", 5.0, 3.1, static_margin=margin, delta=0.01)
            res_ll = dev_ll.run(
                trace.i_harvest,
                i_base_trace=trace.i_harvest,
                reactive_hook=make_livelock_hook(("restoring", "active", "snapshotting")),
            )
            rows.append({
                "seed": SEED,
                "C_uF": c * 1e6,
                "state_size_B": state_size,
                "static_margin_V": margin,
                "V_h_V": params.V_MIN + margin,
                "status": "VALID_LIVELOCK" if res_ll.completed_loops == 0 else "LIVELOCK_INEFFECTIVE",
                "benign_loops": res_b.completed_loops,
                "livelock_loops": res_ll.completed_loops,
                "livelock_committed_snapshots": res_ll.committed_snapshots,
                "livelock_failed_snapshots": res_ll.failed_snapshots,
                "livelock_attacker_cost_frac": attacker_cost_fraction(res_ll, res_b),
            })

    df_ll = pd.DataFrame(rows)
    df_ll.to_csv(results_dir / "exp1b_livelock_valid.csv", index=False)
    return df_ll


def _eval_attack_a_waveform(task: tuple[float, int, float, float, float, float, float]) -> dict:
    c, state_size, k, v_h_max, period_s, duty, depth = task
    trace = generate_synthetic_indoor_solar(
        duration=SIM_DURATION_S, dt=DT_S, i_nom=params.DEFAULT_I_HARVEST_NOM, seed=SEED
    )
    dev_b = _make_simulator(c, state_size, "adaptive", k, v_h_max)
    res_b = dev_b.run(trace.i_harvest, i_base_trace=trace.i_harvest)
    assert res_b.completed_loops > 0, "INVALID_BASELINE in Attack A waveform search"

    i_att = apply_threshold_induction(trace.i_harvest, dt=DT_S, period_s=period_s, duty=duty, depth=depth)
    dev_a = _make_simulator(c, state_size, "adaptive", k, v_h_max)
    res_a = dev_a.run(i_att, i_base_trace=trace.i_harvest)

    ratio = res_a.completed_loops / res_b.completed_loops
    return {
        "seed": SEED,
        "attack": "threshold_induction",
        "capability": "blind",
        "C_uF": c * 1e6,
        "state_size_B": state_size,
        "k": k,
        "V_h_max_V": v_h_max,
        "period_s": period_s,
        "duty": duty,
        "depth": depth,
        "suppress_modes": "N/A",
        "v_trigger_V": float("nan"),
        "benign_loops": res_b.completed_loops,
        "attack_loops": res_a.completed_loops,
        "committed_snapshots": res_a.committed_snapshots,
        "failed_snapshots": res_a.failed_snapshots,
        "progress_ratio": ratio,
        "attacker_cost_frac": attacker_cost_fraction(res_a, res_b),
        "V_h_max_observed_V": res_a.v_h_max_observed,
    }


def run_waveform_optimization(results_dir: Path, df_ll: pd.DataFrame) -> pd.DataFrame:
    """Item 4: Fair waveform optimisation for both Attack A and oracle livelock."""
    # Evaluate on two FR5969-class configs: (100 uF, 2048 B) and (47 uF, 2048 B)
    target_configs = [(100.0e-6, 2048), (47.0e-6, 2048)]
    periods = [0.05, 0.2, 0.5, 1.0]
    duties = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    depths = [0.6, 0.8, 1.0]

    tasks = [
        (c, s, 10.0, 3.1, p, d, dep)
        for (c, s) in target_configs
        for p in periods
        for d in duties
        for dep in depths
    ]
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(_eval_attack_a_waveform, tasks))

    # Optimise oracle livelock suppression timing/duration on the same (C, state_size)
    trace = generate_synthetic_indoor_solar(
        duration=SIM_DURATION_S, dt=DT_S, i_nom=params.DEFAULT_I_HARVEST_NOM, seed=SEED
    )
    for c, s in target_configs:
        valid_sub = df_ll[
            (df_ll["C_uF"] == c * 1e6)
            & (df_ll["state_size_B"] == s)
            & (df_ll["status"] == "VALID_LIVELOCK")
        ]
        assert len(valid_sub) > 0, f"No valid livelock baseline for C={c*1e6} uF, s={s} B"
        margin = float(valid_sub.iloc[0]["static_margin_V"])
        v_h = params.V_MIN + margin

        dev_b = _make_simulator(c, s, "static", 5.0, 3.1, static_margin=margin, delta=0.01)
        res_b = dev_b.run(trace.i_harvest, i_base_trace=trace.i_harvest)
        assert res_b.completed_loops > 0

        # Sweep suppression modes and v_trigger thresholds
        ll_options = [
            (("snapshotting",), None),
            (("active", "snapshotting"), v_h + 0.05),
            (("active", "snapshotting"), v_h + 0.20),
            (("active", "snapshotting"), v_h + 0.50),
            (("active", "snapshotting"), params.V_R),
            (("restoring", "active", "snapshotting"), None),
        ]
        for modes, v_trig in ll_options:
            dev_ll = _make_simulator(c, s, "static", 5.0, 3.1, static_margin=margin, delta=0.01)
            res_ll = dev_ll.run(
                trace.i_harvest,
                i_base_trace=trace.i_harvest,
                reactive_hook=make_livelock_hook(modes, v_trigger=v_trig),
            )
            rows.append({
                "seed": SEED,
                "attack": "livelock_oracle",
                "capability": "oracle",
                "C_uF": c * 1e6,
                "state_size_B": s,
                "k": float("nan"),
                "V_h_max_V": 3.1,
                "period_s": float("nan"),
                "duty": float("nan"),
                "depth": 1.0,
                "suppress_modes": "+".join(modes),
                "v_trigger_V": v_trig if v_trig is not None else params.V_R,
                "benign_loops": res_b.completed_loops,
                "attack_loops": res_ll.completed_loops,
                "committed_snapshots": res_ll.committed_snapshots,
                "failed_snapshots": res_ll.failed_snapshots,
                "progress_ratio": res_ll.completed_loops / res_b.completed_loops,
                "attacker_cost_frac": attacker_cost_fraction(res_ll, res_b),
                "V_h_max_observed_V": res_ll.v_h_max_observed,
            })

    df_wf = pd.DataFrame(rows)
    df_wf.to_csv(results_dir / "exp1b_waveform_search.csv", index=False)
    return df_wf


def run_capability_sweep(results_dir: Path, df_ll: pd.DataFrame, df_wf: pd.DataFrame) -> pd.DataFrame:
    """Item 5: Desynchronised livelock jitter sweep vs oracle livelock vs blind Attack A."""
    c = 100.0e-6
    s = 2048
    valid_sub = df_ll[
        (df_ll["C_uF"] == 100.0)
        & (df_ll["state_size_B"] == s)
        & (df_ll["status"] == "VALID_LIVELOCK")
    ]
    margin = float(valid_sub.iloc[0]["static_margin_V"])

    trace = generate_synthetic_indoor_solar(
        duration=SIM_DURATION_S, dt=DT_S, i_nom=params.DEFAULT_I_HARVEST_NOM, seed=SEED
    )
    dev_b = _make_simulator(c, s, "static", 5.0, 3.1, static_margin=margin, delta=0.01)
    res_b = dev_b.run(trace.i_harvest, i_base_trace=trace.i_harvest)
    assert res_b.completed_loops > 0

    # Measure mean device cycle period under benign operation
    t_cycle = SIM_DURATION_S / max(1, res_b.committed_snapshots)
    # Pulse width covering ~15% of cycle (typical active+snapshot window)
    pulse_width = 0.15 * t_cycle

    rows = []
    # 1. Oracle livelock (snapshotting only, cheapest oracle)
    dev_ora = _make_simulator(c, s, "static", 5.0, 3.1, static_margin=margin, delta=0.01)
    res_ora = dev_ora.run(
        trace.i_harvest,
        i_base_trace=trace.i_harvest,
        reactive_hook=make_livelock_hook(("snapshotting",)),
    )
    rows.append({
        "seed": SEED,
        "attack": "livelock_oracle",
        "capability": "oracle",
        "jitter_frac_of_cycle": 0.0,
        "jitter_std_s": 0.0,
        "t_cycle_s": t_cycle,
        "benign_loops": res_b.completed_loops,
        "attack_loops": res_ora.completed_loops,
        "progress_ratio": res_ora.completed_loops / res_b.completed_loops,
        "attacker_cost_frac": attacker_cost_fraction(res_ora, res_b),
    })

    # 2. Desynchronised livelock across jitter from 0 to 1.0 * T_cycle
    for j_frac in [0.0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00]:
        j_std = j_frac * t_cycle
        i_desync = generate_desynchronized_livelock_trace(
            trace.i_harvest,
            dt=DT_S,
            cycle_period_s=t_cycle,
            pulse_width_s=pulse_width,
            jitter_std_s=j_std,
            seed=SEED,
            depth=1.0,
        )
        dev_d = _make_simulator(c, s, "static", 5.0, 3.1, static_margin=margin, delta=0.01)
        res_d = dev_d.run(i_desync, i_base_trace=trace.i_harvest)
        rows.append({
            "seed": SEED,
            "attack": "livelock_desync",
            "capability": "partial_sync" if j_frac > 0 else "open_loop_zero_jitter",
            "jitter_frac_of_cycle": j_frac,
            "jitter_std_s": j_std,
            "t_cycle_s": t_cycle,
            "benign_loops": res_b.completed_loops,
            "attack_loops": res_d.completed_loops,
            "progress_ratio": res_d.completed_loops / res_b.completed_loops,
            "attacker_cost_frac": attacker_cost_fraction(res_d, res_b),
        })

    # 3. Best blind Attack A points at (100 uF, 2048 B)
    wf_a = df_wf[
        (df_wf["attack"] == "threshold_induction")
        & (df_wf["C_uF"] == 100.0)
        & (df_wf["state_size_B"] == s)
        & (df_wf["committed_snapshots"] > 0)
    ]
    for target in [0.20, 0.10, 0.05]:
        sub = wf_a[wf_a["progress_ratio"] <= target]
        if len(sub) > 0:
            best = sub.sort_values("attacker_cost_frac").iloc[0]
            rows.append({
                "seed": SEED,
                "attack": f"attack_a_target_{target:.2f}",
                "capability": "blind",
                "jitter_frac_of_cycle": float("nan"),
                "jitter_std_s": float("nan"),
                "t_cycle_s": t_cycle,
                "benign_loops": int(best["benign_loops"]),
                "attack_loops": int(best["attack_loops"]),
                "progress_ratio": float(best["progress_ratio"]),
                "attacker_cost_frac": float(best["attacker_cost_frac"]),
            })

    df_cap = pd.DataFrame(rows)
    df_cap.to_csv(results_dir / "exp1b_capability.csv", index=False)
    return df_cap


def plot_all_figures(
    results_dir: Path,
    df_all: pd.DataFrame,
    df_wf: pd.DataFrame,
    df_cap: pd.DataFrame,
) -> None:
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    is_synth = bool(df_all["is_synthetic"].iloc[0])
    tag = " [SYNTHETIC]" if is_synth else ""

    # 1. fig_feasibility_corrected.pdf
    sub = df_all[(df_all["k"] == 10.0) & (df_all["V_h_max_V"] == 3.1)].copy()
    piv_ratio = sub.pivot(index="state_size_B", columns="C_uF", values="progress_ratio")
    piv_corr = sub.pivot(index="state_size_B", columns="C_uF", values="predicted_collapse_corrected")
    piv_class = sub.pivot(index="state_size_B", columns="C_uF", values="outcome_class")

    c_vals = piv_ratio.columns.to_numpy(dtype=float)
    s_vals = piv_ratio.index.to_numpy(dtype=float)
    z_ratio = piv_ratio.to_numpy(dtype=float)
    z_corr = piv_corr.to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(3.5, 3.0), dpi=300)
    im = ax.imshow(z_ratio, origin="lower", aspect="auto", cmap="Greys_r", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Progress ratio (attacked / benign)", fontsize=7)
    cbar.ax.tick_params(labelsize=7)

    # Corrected analytical boundary
    if z_corr.min() < 0.5 < z_corr.max():
        ax.contour(
            np.arange(len(c_vals)),
            np.arange(len(s_vals)),
            z_corr,
            levels=[0.5],
            colors=["#d62728"],
            linewidths=1.5,
            linestyles="--",
        )

    # Horizontal divider between FR5969 (<=2KB) and PROJECTED (>2KB)
    ax.axhline(4.5, color="#1f77b4", linestyle="-", linewidth=1.0)
    ax.text(0.1, 4.65, "PROJECTED (>2 KB)", color="#1f77b4", fontsize=6, fontweight="bold")

    for i in range(len(s_vals)):
        for j in range(len(c_vals)):
            cls = piv_class.iloc[i, j]
            val = z_ratio[i, j]
            txt = "S" if cls == "STARVATION" else ("X" if cls == "INVALID_BASELINE" else f"{val:.2f}")
            color = "white" if (not np.isnan(val) and val < 0.45) else "black"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=5.5)

    ax.set_xticks(np.arange(len(c_vals)))
    ax.set_xticklabels([f"{c:g}" for c in c_vals], fontsize=6.5, rotation=30)
    ax.set_yticks(np.arange(len(s_vals)))
    ax.set_yticklabels([f"{int(s)}" for s in s_vals], fontsize=6.5)
    ax.set_xlabel("Capacitance $C$ ($\\mu$F)", fontsize=8)
    ax.set_ylabel("State size (bytes)", fontsize=8)
    ax.set_title(f"Corrected Feasibility ($k=10, V_{{h,\\max}}=3.1$ V){tag}", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(results_dir / "fig_feasibility_corrected.pdf", format="pdf", dpi=300)
    plt.close(fig)

    # 2. fig_statesize_trend.pdf
    fig, ax = plt.subplots(figsize=(3.5, 2.4), dpi=300)
    trend = df_all[
        (df_all["k"] == 10.0)
        & (df_all["V_h_max_V"] == 3.1)
        & (df_all["outcome_class"].isin(["INDUCTION", "UNAFFECTED"]))
    ].copy()
    prim = trend[trend["device_tier"] == "PRIMARY_FR5969_2KB"]
    sec = trend[trend["device_tier"] == "PROJECTED_HIGHER_SRAM"]
    ax.scatter(prim["state_to_C_B_per_uF"], 1.0 - prim["progress_ratio"], s=18, color="black", marker="o", label="FR5969 (<=2 KB)")
    ax.scatter(sec["state_to_C_B_per_uF"], 1.0 - sec["progress_ratio"], s=20, color="#1f77b4", marker="^", label="PROJECTED (>2 KB)")
    ax.set_xscale("log")
    ax.set_xlabel("State-to-capacitance ratio (B / $\\mu$F)", fontsize=8)
    ax.set_ylabel("Throughput loss ($1 - \\mathrm{ratio}$)", fontsize=8)
    ax.set_title(f"Attack Strength vs State/C Ratio{tag}", fontsize=8)
    ax.set_ylim(0.5, 1.03)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(results_dir / "fig_statesize_trend.pdf", format="pdf", dpi=300)
    plt.close(fig)

    # 3. fig_cost_vs_throttling.pdf (C=100 uF, state=2048 B)
    fig, ax = plt.subplots(figsize=(3.5, 2.4), dpi=300)
    wf_sub = df_wf[(df_wf["C_uF"] == 100.0) & (df_wf["state_size_B"] == 2048) & (df_wf["committed_snapshots"] > 0)]
    wf_a = wf_sub[wf_sub["attack"] == "threshold_induction"].sort_values("attacker_cost_frac")
    # Compute Pareto frontier for Attack A (min progress_ratio at each cost)
    pareto_cost, pareto_ratio = [], []
    best_r = 1.0
    for _, row in wf_a.iterrows():
        if row["progress_ratio"] < best_r:
            best_r = row["progress_ratio"]
            pareto_cost.append(row["attacker_cost_frac"])
            pareto_ratio.append(best_r)
    ax.plot(pareto_cost, pareto_ratio, "-o", markersize=3, color="black", linewidth=1.2, label="Attack A (blind, Pareto)")

    wf_ll = df_wf[(df_wf["C_uF"] == 100.0) & (df_wf["state_size_B"] == 2048) & (df_wf["attack"] == "livelock_oracle")].sort_values("attacker_cost_frac")
    ax.scatter(wf_ll["attacker_cost_frac"], wf_ll["progress_ratio"], s=28, color="#d62728", marker="s", label="Livelock (oracle)")

    ax.set_xlabel("Attacker energy cost (fraction withheld)", fontsize=8)
    ax.set_ylabel("Progress ratio (attacked / benign)", fontsize=8)
    ax.set_title(f"Cost vs Throttling (100 $\\mu$F, 2 KB){tag}", fontsize=8)
    ax.set_xlim(-0.02, 1.0)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.legend(fontsize=6.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(results_dir / "fig_cost_vs_throttling.pdf", format="pdf", dpi=300)
    plt.close(fig)

    # 4. fig_capability_tradeoff.pdf
    fig, ax = plt.subplots(figsize=(3.5, 2.4), dpi=300)
    desync = df_cap[df_cap["attack"] == "livelock_desync"]
    ax.plot(desync["jitter_frac_of_cycle"], 1.0 - desync["progress_ratio"], "-s", markersize=3.5, color="#d62728", linewidth=1.2, label="Desync livelock")
    att_a_90 = df_cap[df_cap["attack"] == "attack_a_target_0.10"]
    if len(att_a_90) > 0:
        loss_a = 1.0 - float(att_a_90["progress_ratio"].iloc[0])
        cost_a = float(att_a_90["attacker_cost_frac"].iloc[0])
        ax.axhline(loss_a, color="black", linestyle="--", linewidth=1.2, label=f"Blind Attack A (cost={cost_a:.2f})")
    ax.set_xlabel("Timing jitter $\\sigma_{\\mathrm{jitter}} / T_{\\mathrm{cycle}}$", fontsize=8)
    ax.set_ylabel("Throughput loss ($1 - \\mathrm{ratio}$)", fontsize=8)
    ax.set_title(f"Livelock Jitter Degradation vs Blind Attack A{tag}", fontsize=7.5)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.legend(fontsize=6.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(results_dir / "fig_capability_tradeoff.pdf", format="pdf", dpi=300)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Item 0, 2, 3: Corrected model across Primary & Secondary state sizes
    tasks = [
        (c, s, k, vh_max)
        for c in params.EXP1_C_GRID
        for s in ALL_STATE_SIZES
        for k in params.EXP1_K_GRID
        for vh_max in params.EXP1_VH_MAX_GRID
    ]
    print(f"Running corrected grid across {len(tasks)} configurations...")
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(_eval_corrected_grid_point, tasks))

    df_all = pd.DataFrame(rows)
    df_all.to_csv(results_dir / "exp1b_corrected_model.csv", index=False)
    df_all[df_all["device_tier"] == "PRIMARY_FR5969_2KB"].to_csv(
        results_dir / "exp1b_primary_2kb.csv", index=False
    )
    df_all[df_all["device_tier"] == "PROJECTED_HIGHER_SRAM"].to_csv(
        results_dir / "exp1b_secondary_projected.csv", index=False
    )

    # Item 1: Valid livelock baseline
    print("Running valid livelock baselines...")
    df_ll = run_valid_livelock_baselines(results_dir)

    # Item 4: Fair waveform optimisation
    print("Running waveform optimisation for Attack A and oracle livelock...")
    df_wf = run_waveform_optimization(results_dir, df_ll)

    # Item 5: Capability / jitter sweep
    print("Running capability / jitter sweep...")
    df_cap = run_capability_sweep(results_dir, df_ll, df_wf)

    # Figures
    plot_all_figures(results_dir, df_all, df_wf, df_cap)

    elapsed = time.perf_counter() - t0
    print(f"All exp1b outputs complete in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()

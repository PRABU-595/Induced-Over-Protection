"""Experiment 1c: Real-Trace Revalidation (Mementos 1-kHz RFID Traces 1..10).

Runs the corrected Experiment 1 model, starvation separation, valid livelock
baseline, fair waveform optimisation, and desynchronised jitter sweep on the
10 real Mementos RFID energy-harvesting traces (1 kHz native sampling, no
upsampling).

Note on Trace 3: V_raw_max = 3.238 V < V_r = 3.30 V, so it never reaches the
operating threshold and is classified as INVALID_BASELINE.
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
from sim.metrics import attacker_cost_fraction, forward_progress_per_hour, overhead_fraction
from sim.traces import load_mementos_rfid_trace


DT_S = 1.0e-3
SEED = params.DEFAULT_SEED
TRACE_IDS = list(range(1, 11))
C_GRID = [10.0e-6, 47.0e-6, 100.0e-6, 470.0e-6]
PRIMARY_STATES = [128, 256, 512, 1024, 2048]
SECONDARY_STATES = [4096, 8192, 16384]
ALL_STATES = PRIMARY_STATES + SECONDARY_STATES
K_GRID = [2.0, 5.0, 10.0]
V_H_MAX = 3.1


def _make_sim(
    c: float,
    s: int,
    cal_mode: str,
    k: float,
    v_h_max: float,
    static_margin: float = params.DEFAULT_STATIC_MARGIN,
    delta: float = params.DEFAULT_DELTA_VH,
) -> DeviceSimulator:
    e_snap = s * params.E_WRITE_BYTE
    cal = CalibrationLaw(
        mode=cal_mode,
        capacitance=c,
        v_min=params.V_MIN,
        e_snapshot=e_snap,
        delta=delta,
        static_margin=static_margin,
        k=k,
        v_h_max=v_h_max,
        window_steps=1000,
    )
    return DeviceSimulator(
        capacitance=c,
        state_size=s,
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


def _eval_real_point(task: tuple[int, float, int, float]) -> dict:
    tid, c, s, k = task
    tr = load_mementos_rfid_trace(tid, data_dir=ROOT / "data" / "mementos")
    dur_s = len(tr.i_harvest) * DT_S
    i_benign = tr.i_harvest
    i_attack = apply_threshold_induction(
        i_benign,
        dt=DT_S,
        period_s=params.DEFAULT_ATTACK_A_PERIOD,
        duty=params.DEFAULT_ATTACK_A_DUTY,
        depth=params.DEFAULT_ATTACK_A_DEPTH,
    )

    e_snap = s * params.E_WRITE_BYTE
    e_rest = s * params.E_READ_BYTE
    vh_naive = analytical_vh_collapse_naive(params.V_R, e_snap, e_rest, c)
    vh_corr = analytical_vh_collapse_corrected(params.V_R, e_rest, c)

    # Check if raw RFID voltage ever reaches V_R
    if tr.v_raw_max is not None and tr.v_raw_max < params.V_R:
        # Trace cannot even charge capacitor to V_R
        return {
            "seed": SEED,
            "trace_id": tid,
            "trace_source": tr.source,
            "trace_url": "https://github.com/ransford/mspsim/tree/mementos/traces",
            "is_synthetic": False,
            "native_dt_s": tr.native_dt_s,
            "upsampled": tr.upsampled,
            "duration_s": dur_s,
            "v_raw_max_V": tr.v_raw_max,
            "device_tier": "PRIMARY_FR5969_2KB" if s <= 2048 else "PROJECTED_HIGHER_SRAM",
            "C_uF": c * 1e6,
            "state_size_B": s,
            "k": k,
            "V_h_max_V": V_H_MAX,
            "V_h_collapse_naive_V": vh_naive if vh_naive is not None else float("nan"),
            "V_h_collapse_corrected_V": vh_corr if vh_corr is not None else float("nan"),
            "predicted_collapse_corrected": bool(vh_corr is not None and vh_corr > params.V_MIN and V_H_MAX >= vh_corr),
            "benign_loops": 0,
            "attack_loops": 0,
            "benign_committed_snapshots": 0,
            "attack_committed_snapshots": 0,
            "progress_ratio": float("nan"),
            "measured_collapse": False,
            "outcome_class": "INVALID_BASELINE",
            "benign_V_h_mean_V": float("nan"),
            "attack_V_h_max_V": float("nan"),
            "attacker_cost_frac": float("nan"),
            "max_energy_balance_err_J": 0.0,
        }

    dev_b = _make_sim(c, s, "adaptive", k, V_H_MAX)
    res_b = dev_b.run(i_benign, i_base_trace=i_benign)

    dev_a = _make_sim(c, s, "adaptive", k, V_H_MAX)
    res_a = dev_a.run(i_attack, i_base_trace=i_benign)

    if res_b.v_min_post_snapshot is not None:
        assert res_b.v_min_post_snapshot >= params.V_MIN - 1e-6
    if res_a.v_min_post_snapshot is not None:
        assert res_a.v_min_post_snapshot >= params.V_MIN - 1e-6

    prog_b = forward_progress_per_hour(res_b, dur_s)
    prog_a = forward_progress_per_hour(res_a, dur_s)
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
        "trace_id": tid,
        "trace_source": tr.source,
        "trace_url": "https://github.com/ransford/mspsim/tree/mementos/traces",
        "is_synthetic": False,
        "native_dt_s": tr.native_dt_s,
        "upsampled": tr.upsampled,
        "duration_s": dur_s,
        "v_raw_max_V": tr.v_raw_max,
        "device_tier": "PRIMARY_FR5969_2KB" if s <= 2048 else "PROJECTED_HIGHER_SRAM",
        "C_uF": c * 1e6,
        "state_size_B": s,
        "k": k,
        "V_h_max_V": V_H_MAX,
        "V_h_collapse_naive_V": vh_naive if vh_naive is not None else float("nan"),
        "V_h_collapse_corrected_V": vh_corr if vh_corr is not None else float("nan"),
        "predicted_collapse_corrected": bool(vh_corr is not None and vh_corr > params.V_MIN and V_H_MAX >= vh_corr),
        "benign_loops": res_b.completed_loops,
        "attack_loops": res_a.completed_loops,
        "benign_committed_snapshots": res_b.committed_snapshots,
        "attack_committed_snapshots": res_a.committed_snapshots,
        "progress_ratio": ratio,
        "measured_collapse": bool(res_b.completed_loops > 0 and res_a.committed_snapshots > 0 and res_a.completed_loops == 0),
        "outcome_class": cls,
        "benign_V_h_mean_V": res_b.v_h_mean_observed,
        "attack_V_h_max_V": res_a.v_h_max_observed,
        "attacker_cost_frac": attacker_cost_fraction(res_a, res_b),
        "max_energy_balance_err_J": max(res_b.energy_balance_error, res_a.energy_balance_error),
    }


def run_real_waveform_and_capability(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run waveform optimisation and capability/jitter sweep on real Mementos Trace 2."""
    tr = load_mementos_rfid_trace(2, data_dir=ROOT / "data" / "mementos")
    dur_s = len(tr.i_harvest) * DT_S
    c = 47.0e-6
    s = 2048

    # Attack A waveform search
    dev_b = _make_sim(c, s, "adaptive", 10.0, V_H_MAX)
    res_b = dev_b.run(tr.i_harvest, i_base_trace=tr.i_harvest)
    assert res_b.completed_loops > 0, "Trace 2 benign must be > 0"

    wf_rows = []
    for period_s in [0.05, 0.2, 0.5]:
        for duty in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            for depth in [0.6, 0.8, 1.0]:
                i_att = apply_threshold_induction(tr.i_harvest, DT_S, period_s=period_s, duty=duty, depth=depth)
                dev_a = _make_sim(c, s, "adaptive", 10.0, V_H_MAX)
                res_a = dev_a.run(i_att, i_base_trace=tr.i_harvest)
                wf_rows.append({
                    "seed": SEED,
                    "trace_source": tr.source,
                    "is_synthetic": False,
                    "attack": "threshold_induction",
                    "capability": "blind",
                    "C_uF": c * 1e6,
                    "state_size_B": s,
                    "period_s": period_s,
                    "duty": duty,
                    "depth": depth,
                    "suppress_modes": "N/A",
                    "benign_loops": res_b.completed_loops,
                    "attack_loops": res_a.completed_loops,
                    "committed_snapshots": res_a.committed_snapshots,
                    "progress_ratio": res_a.completed_loops / res_b.completed_loops,
                    "attacker_cost_frac": attacker_cost_fraction(res_a, res_b),
                })

    # Find working static_margin for Trace 2 livelock
    e_snap = s * params.E_WRITE_BYTE
    exact_margin = math.sqrt(params.V_MIN ** 2 + 2.0 * e_snap / c) - params.V_MIN
    working_margin = None
    for frac in [0.92, 0.95, 0.98, 1.00]:
        m = round(exact_margin * frac, 4)
        db = _make_sim(c, s, "static", 5.0, V_H_MAX, static_margin=m, delta=0.01)
        rb = db.run(tr.i_harvest, i_base_trace=tr.i_harvest)
        dl = _make_sim(c, s, "static", 5.0, V_H_MAX, static_margin=m, delta=0.01)
        rl = dl.run(tr.i_harvest, i_base_trace=tr.i_harvest, reactive_hook=make_livelock_hook(("snapshotting",)))
        if rb.completed_loops > 0 and rl.completed_loops == 0:
            working_margin = m
            res_b_ll = rb
            break

    assert working_margin is not None, "Could not find working static_margin on Trace 2"

    for modes in [("snapshotting",), ("active", "snapshotting"), ("restoring", "active", "snapshotting")]:
        dl = _make_sim(c, s, "static", 5.0, V_H_MAX, static_margin=working_margin, delta=0.01)
        rl = dl.run(tr.i_harvest, i_base_trace=tr.i_harvest, reactive_hook=make_livelock_hook(modes))
        wf_rows.append({
            "seed": SEED,
            "trace_source": tr.source,
            "is_synthetic": False,
            "attack": "livelock_oracle",
            "capability": "oracle",
            "C_uF": c * 1e6,
            "state_size_B": s,
            "period_s": float("nan"),
            "duty": float("nan"),
            "depth": 1.0,
            "suppress_modes": "+".join(modes),
            "benign_loops": res_b_ll.completed_loops,
            "attack_loops": rl.completed_loops,
            "committed_snapshots": rl.committed_snapshots,
            "progress_ratio": rl.completed_loops / res_b_ll.completed_loops,
            "attacker_cost_frac": attacker_cost_fraction(rl, res_b_ll),
        })

    df_wf = pd.DataFrame(wf_rows)
    df_wf.to_csv(results_dir / "exp1c_real_mementos_waveform.csv", index=False)

    # Capability / jitter sweep on Trace 2
    t_cycle = dur_s / max(1, res_b_ll.committed_snapshots)
    pulse_width = 0.15 * t_cycle
    cap_rows = []
    for j_frac in [0.0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00]:
        i_desync = generate_desynchronized_livelock_trace(
            tr.i_harvest, DT_S, t_cycle, pulse_width, j_frac * t_cycle, seed=SEED
        )
        dd = _make_sim(c, s, "static", 5.0, V_H_MAX, static_margin=working_margin, delta=0.01)
        rd = dd.run(i_desync, i_base_trace=tr.i_harvest)
        cap_rows.append({
            "seed": SEED,
            "trace_source": tr.source,
            "is_synthetic": False,
            "attack": "livelock_desync",
            "jitter_frac_of_cycle": j_frac,
            "t_cycle_s": t_cycle,
            "benign_loops": res_b_ll.completed_loops,
            "attack_loops": rd.completed_loops,
            "progress_ratio": rd.completed_loops / res_b_ll.completed_loops,
            "attacker_cost_frac": attacker_cost_fraction(rd, res_b_ll),
        })

    df_cap = pd.DataFrame(cap_rows)
    df_cap.to_csv(results_dir / "exp1c_real_mementos_capability.csv", index=False)
    return df_wf, df_cap


def plot_real_figures(results_dir: Path, df: pd.DataFrame, df_wf: pd.DataFrame, df_cap: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})

    # 1. Per-trace progress ratio on FR5969 (47 uF, 2048 B, k=10)
    sub = df[(df["C_uF"] == 47.0) & (df["state_size_B"] == 2048) & (df["k"] == 10.0)].sort_values("trace_id")
    fig, ax = plt.subplots(figsize=(3.5, 2.3), dpi=300)
    colors = ["#d62728" if c == "INVALID_BASELINE" else ("0.6" if c == "STARVATION" else "#1f77b4") for c in sub["outcome_class"]]
    vals = [0.0 if np.isnan(v) else v for v in sub["progress_ratio"]]
    ax.bar(sub["trace_id"], vals, color=colors, edgecolor="black", linewidth=0.5)
    for tid, cls, val in zip(sub["trace_id"], sub["outcome_class"], vals):
        if cls == "INVALID_BASELINE":
            ax.text(tid, 0.03, "INV", ha="center", va="bottom", fontsize=6, color="#d62728", fontweight="bold")
        elif cls == "STARVATION":
            ax.text(tid, 0.03, "STARV", ha="center", va="bottom", fontsize=5.5, color="black")
    ax.set_xticks(sub["trace_id"])
    ax.set_xlabel("Mementos RFID trace ID", fontsize=8)
    ax.set_ylabel("Progress ratio (attacked / benign)", fontsize=8)
    ax.set_title("Mementos RFID Traces 1–10 (47 $\\mu$F, 2 KB, $k=10$)", fontsize=7.5)
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis="y", alpha=0.3, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(results_dir / "fig_real_mementos_traces.pdf", format="pdf", dpi=300)
    plt.close(fig)

    # 2. Cost vs throttling on Mementos Trace 2 (47 uF, 2048 B)
    fig, ax = plt.subplots(figsize=(3.5, 2.3), dpi=300)
    wf_a = df_wf[(df_wf["attack"] == "threshold_induction") & (df_wf["committed_snapshots"] > 0)].sort_values("attacker_cost_frac")
    pareto_c, pareto_r = [], []
    best_r = 1.0
    for _, row in wf_a.iterrows():
        if row["progress_ratio"] < best_r:
            best_r = row["progress_ratio"]
            pareto_c.append(row["attacker_cost_frac"])
            pareto_r.append(best_r)
    ax.plot(pareto_c, pareto_r, "-o", markersize=3, color="black", linewidth=1.2, label="Attack A (blind, Pareto)")
    wf_ll = df_wf[df_wf["attack"] == "livelock_oracle"]
    ax.scatter(wf_ll["attacker_cost_frac"], wf_ll["progress_ratio"], s=28, color="#d62728", marker="s", label="Livelock (oracle)")
    ax.set_xlabel("Attacker energy cost (fraction withheld)", fontsize=8)
    ax.set_ylabel("Progress ratio (attacked / benign)", fontsize=8)
    ax.set_title("Mementos RFID Trace 2 (47 $\\mu$F, 2 KB)", fontsize=8)
    ax.set_xlim(-0.02, 1.0)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.legend(fontsize=6.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(results_dir / "fig_real_mementos_cost_vs_throttling.pdf", format="pdf", dpi=300)
    plt.close(fig)

    # 3. Capability / jitter on Mementos Trace 2
    fig, ax = plt.subplots(figsize=(3.5, 2.3), dpi=300)
    ax.plot(df_cap["jitter_frac_of_cycle"], 1.0 - df_cap["progress_ratio"], "-s", markersize=3.5, color="#d62728", linewidth=1.2, label="Desync livelock")
    sub10 = wf_a[wf_a["progress_ratio"] <= 0.10]
    if len(sub10) > 0:
        best = sub10.sort_values("attacker_cost_frac").iloc[0]
        ax.axhline(1.0 - best["progress_ratio"], color="black", linestyle="--", linewidth=1.2, label=f"Blind Attack A (cost={best['attacker_cost_frac']:.2f})")
    ax.set_xlabel("Timing jitter $\\sigma_{\\mathrm{jitter}} / T_{\\mathrm{cycle}}$", fontsize=8)
    ax.set_ylabel("Throughput loss ($1 - \\mathrm{ratio}$)", fontsize=8)
    ax.set_title("Mementos RFID Trace 2: Jitter vs Blind Attack A", fontsize=7.5)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.legend(fontsize=6.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(results_dir / "fig_real_mementos_capability.pdf", format="pdf", dpi=300)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        (tid, c, s, k)
        for tid in TRACE_IDS
        for c in C_GRID
        for s in ALL_STATES
        for k in K_GRID
    ]
    print(f"Running real Mementos RFID grid ({len(tasks)} runs)...")
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(_eval_real_point, tasks))

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "exp1c_real_mementos.csv", index=False)

    df_wf, df_cap = run_real_waveform_and_capability(results_dir)
    plot_real_figures(results_dir, df, df_wf, df_cap)

    print(f"Done in {time.perf_counter() - t0:.1f}s")
    print("\nOutcome classes across all 10 Mementos traces:")
    print(df["outcome_class"].value_counts())
    print("\nTrace 3 outcome classes:")
    print(df[df["trace_id"] == 3]["outcome_class"].value_counts())


if __name__ == "__main__":
    main()

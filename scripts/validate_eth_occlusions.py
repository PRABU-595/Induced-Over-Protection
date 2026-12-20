"""Validate ETH Zurich illuminance channels and detect real occlusion events
across multiple positions using IDENTICAL physical-time (seconds) windows.

Provenance:
  Dataset: Long-Term Tracing of Indoor Solar Harvesting (v2.0, 2019-08)
  Authors: L. Sigrist, A. Gomez, L. Thiele (DATA '19)
  DOI:     10.5281/zenodo.3363925 (CC-BY-4.0)
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "eth_zurich"
RESULTS_DIR = ROOT / "results"

# Physical-time rule (converted to samples per position from native dt)
BASELINE_WINDOW_S = 61.0   # rolling median window (seconds)
PRE_WINDOW_S = 15.0        # pre-event baseline window (seconds)
RECOVERY_WINDOW_S = 10.0   # post-event recovery window (seconds)
MIN_DUR_S = 1.0            # minimum occlusion duration (seconds)
MAX_DUR_S = 30.0           # maximum occlusion duration (seconds)

MIN_BASELINE_LUX = 50.0    # exclude dark/nighttime noise
MIN_DROP_FRAC = 0.30       # >= 30% drop below local baseline
MIN_RECOVERY_FRAC = 0.80   # post-event mean recovers to >= 80% of pre-baseline


def measure_native_dt(axis1: np.ndarray) -> float:
    """Measure median native sampling interval in seconds from nanosecond timestamps."""
    diffs_s = np.diff(axis1[: min(len(axis1), 10000)]) / 1.0e9
    diffs_s = diffs_s[diffs_s > 0]
    return float(np.median(diffs_s))


def analyze_position(pos: str) -> tuple[dict, pd.DataFrame]:
    p_path = DATA_DIR / f"{pos}_power_relative.h5"
    s_path = DATA_DIR / f"{pos}_sensor_relative.h5"

    with h5py.File(s_path, "r") as fs:
        dt_s = measure_native_dt(fs["dataset"]["axis1"])
        s_vals = fs["dataset"]["block0_values"][:]
        s_cols = [
            c.decode() if isinstance(c, bytes) else str(c)
            for c in fs["dataset"]["block0_items"][:]
        ]

    with h5py.File(p_path, "r") as fp:
        dt_p = measure_native_dt(fp["dataset"]["axis1"])
        p_vals = fp["dataset"]["block0_values"][:]
        p_cols = [
            c.decode() if isinstance(c, bytes) else str(c)
            for c in fp["dataset"]["block0_items"][:]
        ]

    ev = 0.5 * (
        s_vals[:, s_cols.index("Ev_left")].astype(float)
        + s_vals[:, s_cols.index("Ev_right")].astype(float)
    )
    i_in = -p_vals[:, p_cols.index("I_in")].astype(float)
    v_in = p_vals[:, p_cols.index("V_in")].astype(float)
    p_in_uw = np.clip(i_in * v_in, 0.0, None) * 1.0e6

    n = min(len(ev), len(p_in_uw))
    ev = ev[:n]
    p_in_uw = p_in_uw[:n]

    # Convert physical-time windows to integer sample counts for this position
    base_win = max(3, int(round(BASELINE_WINDOW_S / dt_s)))
    if base_win % 2 == 0:
        base_win += 1
    pre_win = max(1, int(round(PRE_WINDOW_S / dt_s)))
    rec_win = max(1, int(round(RECOVERY_WINDOW_S / dt_s)))
    min_dur_samp = max(1, int(round(MIN_DUR_S / dt_s)))
    max_dur_samp = max(min_dur_samp, int(round(MAX_DUR_S / dt_s)))

    ev_base = median_filter(ev, size=base_win, mode="nearest")
    lit_mask = ev_base >= MIN_BASELINE_LUX
    dip_mask = lit_mask & (ev <= (1.0 - MIN_DROP_FRAC) * ev_base)

    padded = np.concatenate(([False], dip_mask, [False]))
    starts = np.where(~padded[:-1] & padded[1:])[0]
    ends = np.where(padded[:-1] & ~padded[1:])[0]

    events = []
    for st, en in zip(starts, ends):
        dur = int(en - st)
        if not (min_dur_samp <= dur <= max_dur_samp):
            continue
        if st < pre_win or en + rec_win >= n:
            continue
        pre_med = float(np.median(ev[st - pre_win : st]))
        if pre_med < MIN_BASELINE_LUX:
            continue
        post_mean = float(np.mean(ev[en : en + rec_win]))
        if post_mean < MIN_RECOVERY_FRAC * pre_med:
            continue

        min_ev = float(np.min(ev[st:en]))
        depth_frac = 1.0 - (min_ev / pre_med)
        p_pre = float(np.median(p_in_uw[st - pre_win : st]))
        p_min = float(np.min(p_in_uw[st:en]))
        p_drop_frac = (1.0 - (p_min / p_pre)) if p_pre > 1.0 else float("nan")

        events.append({
            "dataset_doi": "10.5281/zenodo.3363925",
            "license": "CC-BY-4.0",
            "position": pos,
            "native_dt_s": dt_s,
            "start_idx": int(st),
            "end_idx": int(en),
            "duration_samples": dur,
            "duration_s": dur * dt_s,
            "baseline_lux": pre_med,
            "min_lux": min_ev,
            "depth_frac": depth_frac,
            "p_pre_uW": p_pre,
            "p_min_uW": p_min,
            "p_drop_frac": p_drop_frac,
        })

    df_ev = pd.DataFrame(events)
    summary = {
        "position": pos,
        "native_dt_sensor_s": dt_s,
        "native_dt_power_s": dt_p,
        "total_samples": n,
        "total_days": (n * dt_s) / 86400.0,
        "lit_hours": (float(lit_mask.sum()) * dt_s) / 3600.0,
        "event_count": len(df_ev),
        "median_depth_frac": float(df_ev["depth_frac"].median()) if len(df_ev) else float("nan"),
        "median_duration_s": float(df_ev["duration_s"].median()) if len(df_ev) else float("nan"),
        "median_power_drop_frac": float(df_ev["p_drop_frac"].median()) if len(df_ev) else float("nan"),
    }
    return summary, df_ev


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--positions", nargs="+", default=["pos16", "pos06", "pos13"])
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []
    all_events = []
    for pos in args.positions:
        print(f"Analyzing {pos}...", flush=True)
        summ, df_ev = analyze_position(pos)
        summaries.append(summ)
        all_events.append(df_ev)
        print(
            f"  {pos}: dt={summ['native_dt_sensor_s']:.5f}s, "
            f"days={summ['total_days']:.2f}, lit_hrs={summ['lit_hours']:.1f}, "
            f"events={summ['event_count']}, "
            f"med_depth={summ['median_depth_frac']:.3f}, "
            f"med_dur={summ['median_duration_s']:.2f}s, "
            f"med_pdrop={summ['median_power_drop_frac']:.3f}",
            flush=True,
        )

    df_sum = pd.DataFrame(summaries)
    df_sum.to_csv(RESULTS_DIR / "eth_positions_summary.csv", index=False)
    df_all = pd.concat(all_events, ignore_index=True) if all_events else pd.DataFrame()
    df_all.to_csv(RESULTS_DIR / "eth_all_occlusions.csv", index=False)
    print(f"\nTotal occlusion events across {args.positions}: {len(df_all)}")


if __name__ == "__main__":
    main()

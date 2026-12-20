"""Validate ETH Zurich pos16 illuminance channels and detect real occlusion events.

Provenance:
  Dataset: Long-Term Tracing of Indoor Solar Harvesting (v2.0, 2019-08)
  Authors: L. Sigrist, A. Gomez, L. Thiele (DATA '19)
  DOI:     10.5281/zenodo.3363925 (CC-BY-4.0)
  Position: pos16 (3,745,466 samples, native dt = 1.00352 s)
"""

from pathlib import Path
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "eth_zurich"
RESULTS_DIR = ROOT / "results"

NATIVE_DT_S = 1.00352
BASELINE_WINDOW_SAMPLES = 61   # ~61 s rolling median
MIN_BASELINE_LUX = 50.0        # Exclude dark/nighttime noise
MIN_DROP_FRAC = 0.30           # >= 30% drop below local baseline
MIN_DUR_SAMPLES = 1            # >= 1 s
MAX_DUR_SAMPLES = 30           # <= 30 s (transient occlusion, not sunset/switch-off)
MIN_RECOVERY_FRAC = 0.80       # Post-event 10 s mean recovers to >= 80% of pre-baseline


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    p_path = DATA_DIR / "pos16_power_relative.h5"
    s_path = DATA_DIR / "pos16_sensor_relative.h5"

    with h5py.File(s_path, "r") as fs:
        s_vals = fs["dataset"]["block0_values"][:]
        s_cols = [c.decode() if isinstance(c, bytes) else str(c) for c in fs["dataset"]["block0_items"][:]]
    with h5py.File(p_path, "r") as fp:
        p_vals = fp["dataset"]["block0_values"][:]
        p_cols = [c.decode() if isinstance(c, bytes) else str(c) for c in fp["dataset"]["block0_items"][:]]

    ev_l = s_vals[:, s_cols.index("Ev_left")].astype(float)
    ev_r = s_vals[:, s_cols.index("Ev_right")].astype(float)
    ev = 0.5 * (ev_l + ev_r)

    i_in = -p_vals[:, p_cols.index("I_in")].astype(float)
    v_in = p_vals[:, p_cols.index("V_in")].astype(float)
    p_in_uw = np.clip(i_in * v_in, 0.0, None) * 1e6

    # Local rolling median baseline
    ev_base = median_filter(ev, size=BASELINE_WINDOW_SAMPLES, mode="nearest")
    lit_mask = ev_base >= MIN_BASELINE_LUX
    dip_mask = lit_mask & (ev <= (1.0 - MIN_DROP_FRAC) * ev_base)

    # Find contiguous dip runs
    padded = np.concatenate(([False], dip_mask, [False]))
    starts = np.where(~padded[:-1] & padded[1:])[0]
    ends = np.where(padded[:-1] & ~padded[1:])[0]

    events = []
    n = len(ev)
    for st, en in zip(starts, ends):
        dur = int(en - st)
        if not (MIN_DUR_SAMPLES <= dur <= MAX_DUR_SAMPLES):
            continue
        if st < 10 or en + 10 >= n:
            continue
        pre_med = float(np.median(ev[max(0, st - 15) : st]))
        if pre_med < MIN_BASELINE_LUX:
            continue
        post_mean = float(np.mean(ev[en : min(n, en + 10)]))
        if post_mean < MIN_RECOVERY_FRAC * pre_med:
            continue

        min_ev = float(np.min(ev[st:en]))
        depth_frac = 1.0 - (min_ev / pre_med)

        p_pre = float(np.median(p_in_uw[max(0, st - 15) : st]))
        p_min = float(np.min(p_in_uw[st:en]))
        p_drop_frac = (1.0 - (p_min / p_pre)) if p_pre > 1.0 else float("nan")

        events.append({
            "dataset_doi": "10.5281/zenodo.3363925",
            "license": "CC-BY-4.0",
            "position": "pos16",
            "native_dt_s": NATIVE_DT_S,
            "start_idx": int(st),
            "end_idx": int(en),
            "duration_samples": dur,
            "duration_s": dur * NATIVE_DT_S,
            "baseline_lux": pre_med,
            "min_lux": min_ev,
            "depth_frac": depth_frac,
            "p_pre_uW": p_pre,
            "p_min_uW": p_min,
            "p_drop_frac": p_drop_frac,
        })

    df_ev = pd.DataFrame(events)
    csv_path = RESULTS_DIR / "eth_pos16_occlusions.csv"
    df_ev.to_csv(csv_path, index=False)

    print(f"Total samples: {n} ({n * NATIVE_DT_S / 86400:.2f} days), native dt = {NATIVE_DT_S} s")
    print(f"Lit samples (Ev_base >= {MIN_BASELINE_LUX} lux): {int(lit_mask.sum())} ({100*lit_mask.mean():.1f}%)")
    print(f"Detected transient occlusion events: {len(df_ev)}")
    if len(df_ev) > 0:
        print(f"Duration (s): median={df_ev['duration_s'].median():.2f}, IQR=[{df_ev['duration_s'].quantile(0.25):.2f}, {df_ev['duration_s'].quantile(0.75):.2f}], max={df_ev['duration_s'].max():.2f}")
        print(f"Depth (frac): median={df_ev['depth_frac'].median():.3f}, IQR=[{df_ev['depth_frac'].quantile(0.25):.3f}, {df_ev['depth_frac'].quantile(0.75):.3f}], max={df_ev['depth_frac'].max():.3f}")
        print(f"Power drop (frac): median={df_ev['p_drop_frac'].median():.3f}")

        # Plot 4 representative events (e.g. quartiles of depth or top clear events with p_pre > 5 uW)
        good = df_ev[df_ev["p_pre_uW"] > 5.0].sort_values("depth_frac")
        if len(good) < 4:
            good = df_ev.sort_values("depth_frac")
        picks = [good.iloc[int(len(good) * q)] for q in [0.25, 0.50, 0.75, 0.90]]

        plt.rcParams.update({"font.size": 8, "font.family": "serif"})
        fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.2), dpi=300)
        for ax, ev_row in zip(axes.flat, picks):
            st = int(ev_row["start_idx"])
            en = int(ev_row["end_idx"])
            w0 = max(0, st - 25)
            w1 = min(n, en + 25)
            t_rel = (np.arange(w0, w1) - st) * NATIVE_DT_S
            ax2 = ax.twinx()
            l1, = ax.plot(t_rel, ev[w0:w1], color="black", linewidth=1.1, label="Illuminance (lux)")
            l2, = ax2.plot(t_rel, p_in_uw[w0:w1], color="#1f77b4", linestyle="--", linewidth=1.1, label="Power ($\\mu$W)")
            ax.axvspan(0, (en - st) * NATIVE_DT_S, color="0.85", alpha=0.6)
            ax.set_title(
                f"idx={st}, dur={ev_row['duration_s']:.1f}s, depth={ev_row['depth_frac']*100:.0f}%",
                fontsize=7.5,
            )
            ax.set_xlabel("Time relative to drop (s)", fontsize=7)
            ax.set_ylabel("Ev (lux)", fontsize=7)
            ax2.set_ylabel("$P_{\\mathrm{in}}$ ($\\mu$W)", fontsize=7, color="#1f77b4")
            ax2.tick_params(axis="y", labelcolor="#1f77b4", labelsize=6.5)
            ax.tick_params(labelsize=6.5)
            ax.grid(True, alpha=0.3, linewidth=0.5)

        axes[0, 0].legend(
            [l1, l2], ["Illuminance (lux)", "Harvested power ($\\mu$W)"],
            fontsize=6.5, loc="lower left"
        )
        fig.suptitle(
            "ETH Zurich Indoor Solar (pos16, 1 Hz): Real Transient Occlusion Events",
            fontsize=9,
        )
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "fig_eth_occlusion_examples.pdf", format="pdf", dpi=300)
        plt.close(fig)
        print(f"Saved {RESULTS_DIR / 'fig_eth_occlusion_examples.pdf'}")


if __name__ == "__main__":
    main()

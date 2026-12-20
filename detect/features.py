"""Sliding-window feature extraction from on-device voltage and harvest current.

Extracts 52 summary features over a simulation window of (V(t), I_harvest(t)),
matching the ~52-feature sliding-window formulation of published binary
energy-attack detectors (REPRODUCED BASELINE; exact feature parity with the
original publication is not claimed).
"""

import numpy as np

FEATURE_NAMES: list[str] = []
for _sig in ("V", "I", "dV_dt", "dI_dt", "P"):
    for _stat in ("mean", "std", "min", "max", "median", "q25", "q75"):
        FEATURE_NAMES.append(f"{_sig}_{_stat}")
FEATURE_NAMES.extend([
    "I_cv",
    "V_cv",
    "P_cv",
    "I_duty_low",
    "V_below_half",
    "dV_neg_frac",
    "dI_jump_frac",
])
for _q in range(4):
    FEATURE_NAMES.append(f"I_q{_q}_mean")
for _q in range(4):
    FEATURE_NAMES.append(f"I_q{_q}_std")
for _h in range(2):
    FEATURE_NAMES.append(f"V_h{_h}_mean")

assert len(FEATURE_NAMES) == 52


def extract_52_features(
    v_trace: np.ndarray,
    i_trace: np.ndarray,
    dt: float,
    v_min: float = 1.8,
    v_r: float = 3.3,
) -> np.ndarray:
    """Compute 52 physical features from a (V, I) window."""
    v = np.asarray(v_trace, dtype=float)
    i = np.asarray(i_trace, dtype=float)
    n = min(len(v), len(i))
    v = v[:n]
    i = i[:n]

    dv_dt = np.diff(v, prepend=v[0]) / dt
    di_dt = np.diff(i, prepend=i[0]) / dt
    p = v * i

    feats: list[float] = []
    for arr in (v, i, dv_dt, di_dt, p):
        q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
        feats.extend([
            float(np.mean(arr)),
            float(np.std(arr)),
            float(np.min(arr)),
            float(np.max(arr)),
            float(med),
            float(q25),
            float(q75),
        ])

    eps = 1e-12
    i_mean = float(np.mean(i))
    v_mean = float(np.mean(v))
    p_mean = float(np.mean(p))

    feats.append(float(np.std(i)) / max(abs(i_mean), eps))
    feats.append(float(np.std(v)) / max(abs(v_mean), eps))
    feats.append(float(np.std(p)) / max(abs(p_mean), eps))
    feats.append(float(np.mean(i < 0.2 * max(i_mean, 1e-6))))
    feats.append(float(np.mean(v < 0.5 * (v_min + v_r))))
    feats.append(float(np.mean(dv_dt < 0.0)))
    di_abs = np.abs(np.diff(i, prepend=i[0]))
    feats.append(float(np.mean(di_abs > 0.3 * max(i_mean, 1e-6))))

    for q_arr in np.array_split(i, 4):
        feats.append(float(np.mean(q_arr)))
    for q_arr in np.array_split(i, 4):
        feats.append(float(np.std(q_arr)))
    for h_arr in np.array_split(v, 2):
        feats.append(float(np.mean(h_arr)))

    out = np.asarray(feats, dtype=float)
    assert out.shape == (52,), f"Expected 52 features, got {out.shape}"
    return out


ONDEVICE_FEATURE_NAMES: list[str] = [
    "boot_count",
    "inter_boot_mean_s",
    "inter_boot_std_s",
    "active_dur_mean_s",
    "active_dur_std_s",
    "vh_mean_V",
    "vh_std_V",
    "vh_max_V",
    "vh_delta_V",
    "committed_snaps_per_loop",
    "failed_snaps_per_boot",
    "loops_per_boot",
    "active_energy_frac",
    "asvm_binary_prob",
    "adequacy_detector_disagreement",
]


def extract_ondevice_features(
    res: object,
    dt: float,
    asvm_binary_prob: float,
) -> np.ndarray:
    """Extract 15 on-device computable features from a SimulationResult.

    Includes inter-boot intervals, active-period durations, V_h trajectory
    statistics, snapshot-commits-per-completed-loop, and the disagreement
    between measured energy adequacy (active_energy_frac) and the binary
    detector output (asvm_binary_prob).
    """
    modes = res.mode_trace or []
    n = len(modes)

    # Identify boot (restoring) start indices and active segment durations
    boot_starts: list[int] = []
    active_durs: list[float] = []
    in_active = False
    act_len = 0
    prev_mode = ""

    for idx, m in enumerate(modes):
        if m == "restoring" and prev_mode != "restoring":
            boot_starts.append(idx)
        if m == "active":
            if not in_active:
                in_active = True
                act_len = 1
            else:
                act_len += 1
        else:
            if in_active:
                active_durs.append(act_len * dt)
                in_active = False
                act_len = 0
        prev_mode = m
    if in_active:
        active_durs.append(act_len * dt)

    if len(boot_starts) >= 2:
        ibis = np.diff(boot_starts) * dt
        ibi_mean = float(np.mean(ibis))
        ibi_std = float(np.std(ibis))
    else:
        ibi_mean = n * dt
        ibi_std = 0.0

    if len(active_durs) >= 1:
        act_mean = float(np.mean(active_durs))
        act_std = float(np.std(active_durs))
    else:
        act_mean = 0.0
        act_std = 0.0

    vh_arr = res.v_h_trace if res.v_h_trace is not None else np.array([res.v_h_initial])
    vh_mean = float(np.mean(vh_arr))
    vh_std = float(np.std(vh_arr))
    vh_max = float(np.max(vh_arr))
    vh_delta = float(vh_max - np.min(vh_arr))

    boots = max(1, res.num_restores)
    loops = res.completed_loops
    snaps_per_loop = float(res.committed_snapshots) / max(1, loops)
    failed_per_boot = float(res.failed_snapshots) / boots
    loops_per_boot = float(loops) / boots

    e_cons = max(1e-12, res.e_consumed_total)
    active_energy_frac = float(res.e_active_total) / e_cons
    disagreement = float(asvm_binary_prob) * active_energy_frac

    vec = np.array([
        float(res.num_restores),
        ibi_mean,
        ibi_std,
        act_mean,
        act_std,
        vh_mean,
        vh_std,
        vh_max,
        vh_delta,
        snaps_per_loop,
        failed_per_boot,
        loops_per_boot,
        active_energy_frac,
        float(asvm_binary_prob),
        disagreement,
    ], dtype=float)
    assert vec.shape == (len(ONDEVICE_FEATURE_NAMES),)
    return vec

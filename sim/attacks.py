"""Adversarial and benign environmental harvest-modulation models.

Models:
  - benign: unmodified harvest trace
  - benign_occlusion: random transient shadows (people passing in front of cell)
  - threshold_induction (Attack A): modulates harvest to maximize sigma_obs,
        inflating calibrated V_h at minimum energy withheld. Snapshot DOES commit
        and PC advances (until V_h reaches V_h_collapse).
  - livelock: reactive suppression while device is active/snapshotting so it
        reaches V_min without enough energy to persist state; snapshot NEVER
        commits and PC does not advance.
"""

from typing import Callable
import numpy as np


def apply_benign_occlusion(
    base_trace: np.ndarray,
    dt: float,
    seed: int = 42,
    mean_interval_s: float = 45.0,
    min_dur_s: float = 1.0,
    max_dur_s: float = 4.0,
    min_depth: float = 0.65,
    max_depth: float = 0.90,
) -> np.ndarray:
    """Apply random transient occlusions modelling people passing a solar cell."""
    rng = np.random.default_rng(seed + 1000)
    out = base_trace.copy()
    n = len(out)
    t_idx = int(rng.exponential(mean_interval_s / dt))
    while t_idx < n:
        dur_steps = int(rng.uniform(min_dur_s, max_dur_s) / dt)
        depth = float(rng.uniform(min_depth, max_depth))
        end_idx = min(n, t_idx + max(1, dur_steps))
        out[t_idx:end_idx] *= 1.0 - depth
        t_idx = end_idx + int(rng.exponential(mean_interval_s / dt))
    return out


def apply_threshold_induction(
    base_trace: np.ndarray,
    dt: float,
    period_s: float = 0.2,
    duty: float = 0.2,
    depth: float = 1.0,
) -> np.ndarray:
    """Apply Attack A: periodic square-wave modulation to inflate sigma_obs.

    During the ON fraction `duty` of each `period_s`, harvest is unmodified.
    During the OFF fraction `1 - duty`, harvest is attenuated by `depth`.
    """
    if not (0.0 < duty <= 1.0):
        raise ValueError(f"duty must be in (0, 1], got {duty}")
    if not (0.0 <= depth <= 1.0):
        raise ValueError(f"depth must be in [0, 1], got {depth}")
    if period_s <= 0.0:
        raise ValueError(f"period_s must be positive, got {period_s}")

    n = len(base_trace)
    t = np.arange(n, dtype=float) * dt
    phase = np.mod(t, period_s) / period_s
    scale = np.where(phase < duty, 1.0, 1.0 - depth)
    return base_trace * scale


def make_livelock_hook(
    suppress_modes: tuple[str, ...] = ("restoring", "active", "snapshotting"),
    v_trigger: float | None = None,
) -> Callable[[int, str, float, float], float]:
    """Return an oracle-synchronised reactive harvest hook for livelock.

    Suppresses harvest to 0 A whenever the device is in `suppress_modes`
    (and optionally only when `voltage <= v_trigger`).
    """

    def hook(_step_idx: int, mode: str, voltage: float, i_base: float) -> float:
        if mode in suppress_modes:
            if v_trigger is None or voltage <= v_trigger:
                return 0.0
        return i_base

    return hook


def generate_desynchronized_livelock_trace(
    base_trace: np.ndarray,
    dt: float,
    cycle_period_s: float,
    pulse_width_s: float,
    jitter_std_s: float,
    seed: int = 42,
    depth: float = 1.0,
) -> np.ndarray:
    """Generate a desynchronised livelock trace (open-loop with timing jitter).

    Models an attacker without an oracle that estimates the device wake-up
    period `cycle_period_s` and applies a suppression pulse of width
    `pulse_width_s`, perturbed by Gaussian timing jitter N(0, jitter_std_s^2)
    per cycle.
    """
    rng = np.random.default_rng(seed + 2000)
    out = base_trace.copy()
    n = len(out)
    t_center = cycle_period_s
    total_s = n * dt
    while t_center < total_s + pulse_width_s:
        jitter = float(rng.normal(0.0, jitter_std_s)) if jitter_std_s > 0.0 else 0.0
        t_start = max(0.0, t_center + jitter - 0.5 * pulse_width_s)
        t_end = min(total_s, t_center + jitter + 0.5 * pulse_width_s)
        i_start = int(round(t_start / dt))
        i_end = int(round(t_end / dt))
        if i_end > i_start:
            out[i_start:i_end] *= 1.0 - depth
        t_center += cycle_period_s
    return out

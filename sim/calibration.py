"""Hibernate threshold (V_h) calibration laws.

Implements:
  (a) static:   V_h = V_min + fixed_margin
  (b) adaptive: MODEL of Hibernus++-style self-calibration (not an exact
                reimplementation of the published algorithm). Self-calibrates
                V_h from observed supply volatility sigma_obs over a sliding window:
                    required = E_snapshot * (1 + k * sigma_obs)
                    V_h = sqrt(V_min**2 + 2 * required / C)
                    V_h = clip(V_h, V_min + delta, V_h_max)
  (c) class_conditioned: reserved for Phase 3.
"""

from collections import deque
import math
import numpy as np


class CalibrationLaw:
    """Computes and updates the hibernate voltage threshold V_h."""

    def __init__(
        self,
        mode: str,
        capacitance: float,
        v_min: float,
        e_snapshot: float,
        delta: float = 0.05,
        static_margin: float = 0.15,
        k: float = 5.0,
        v_h_max: float = 3.1,
        window_steps: int = 1000,
    ) -> None:
        if mode not in ("static", "adaptive"):
            raise ValueError(
                f"Unsupported calibration mode '{mode}' in Phase 1 "
                "(use 'static' or 'adaptive')"
            )
        if capacitance <= 0.0:
            raise ValueError("capacitance must be positive")
        if window_steps < 1:
            raise ValueError("window_steps must be >= 1")

        self.mode = mode
        self.capacitance = capacitance
        self.v_min = v_min
        self.e_snapshot = e_snapshot
        self.delta = delta
        self.static_margin = static_margin
        self.k = k
        self.v_h_max = v_h_max
        self.window_steps = window_steps

        self._window: deque[float] = deque(maxlen=window_steps)
        self._sum: float = 0.0
        self._sum_sq: float = 0.0
        self._step_count: int = 0
        self.sigma_obs: float = 0.0
        self.v_h: float = self._compute_vh(0.0)

    def _compute_vh(self, sigma_obs: float) -> float:
        if self.mode == "static":
            return float(
                max(
                    self.v_min + self.delta,
                    min(self.v_h_max, self.v_min + self.static_margin),
                )
            )

        # MODEL of Hibernus++-style self-calibration (NOT an exact reimplementation
        # of the published Hibernus++ algorithm).
        required = self.e_snapshot * (1.0 + self.k * max(0.0, sigma_obs))
        v_raw = math.sqrt(self.v_min ** 2 + (2.0 * required) / self.capacitance)
        return float(max(self.v_min + self.delta, min(self.v_h_max, v_raw)))

    def observe(self, i_harvest: float) -> float:
        """Record one harvest current sample and return the updated V_h in O(1)."""
        if len(self._window) == self.window_steps:
            oldest = self._window.popleft()
            self._sum -= oldest
            self._sum_sq -= oldest * oldest
        self._window.append(i_harvest)
        self._sum += i_harvest
        self._sum_sq += i_harvest * i_harvest
        self._step_count += 1

        # Periodically recompute sums to prevent floating-point drift
        if self._step_count % 10000 == 0:
            self._sum = sum(self._window)
            self._sum_sq = sum(x * x for x in self._window)

        n = len(self._window)
        if self.mode == "static" or n < 2:
            self.sigma_obs = 0.0
            self.v_h = self._compute_vh(0.0)
            return self.v_h

        mean_val = self._sum / n
        var_val = (self._sum_sq / n) - (mean_val * mean_val)
        if var_val <= 1e-14 * (mean_val * mean_val):
            var_val = 0.0
        std_val = math.sqrt(var_val)
        eps = 1e-12
        self.sigma_obs = std_val / max(mean_val, eps)
        self.v_h = self._compute_vh(self.sigma_obs)
        return self.v_h


def analytical_vh_collapse_naive(
    v_r: float, e_snapshot: float, e_restore: float, capacitance: float
) -> float | None:
    """Naive (double-counted) V_h_collapse = sqrt(V_r^2 - 2*(E_snapshot + E_restore)/C).

    Kept as `predicted_collapse_naive` for comparison against the corrected model.
    """
    radicand = v_r ** 2 - (2.0 * (e_snapshot + e_restore)) / capacitance
    if radicand <= 0.0:
        return None
    return math.sqrt(radicand)


def analytical_vh_collapse_corrected(
    v_r: float, e_restore: float, capacitance: float
) -> float | None:
    """Corrected V_h_collapse = sqrt(V_r^2 - 2*E_restore/C).

    Snapshot energy E_snapshot is drawn from the reserve below V_h, not from
    the working band [V_h, V_r]. Useful work reaches zero when V_h >= V_h_collapse.
    """
    radicand = v_r ** 2 - (2.0 * e_restore) / capacitance
    if radicand <= 0.0:
        return None
    return math.sqrt(radicand)


# Backwards-compatible alias for existing tests
analytical_vh_collapse = analytical_vh_collapse_naive

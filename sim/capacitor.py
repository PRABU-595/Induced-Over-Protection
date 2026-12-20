"""Capacitor energy storage and voltage dynamics.

Integrates dV/dt = (I_harvest(t) - I_load(mode)) / C at fixed timestep dt,
clamping voltage to [0, V_max] and accounting for every Joule of harvested,
consumed, and overvoltage-shunted energy.
"""

from dataclasses import dataclass


@dataclass
class Capacitor:
    """Single-capacitor energy buffer with exact trapezoidal energy accounting."""

    capacitance: float
    v_max: float
    voltage: float = 0.0
    e_harvested: float = 0.0
    e_consumed: float = 0.0
    e_shunted: float = 0.0

    def __post_init__(self) -> None:
        if self.capacitance <= 0.0:
            raise ValueError(f"Capacitance must be positive, got {self.capacitance}")
        if self.v_max <= 0.0:
            raise ValueError(f"v_max must be positive, got {self.v_max}")
        if self.voltage < 0.0 or self.voltage > self.v_max:
            raise ValueError(
                f"Initial voltage {self.voltage} must be in [0, {self.v_max}]"
            )
        self.initial_energy: float = self.energy()

    def energy(self, v: float | None = None) -> float:
        """Return stored energy E(V) = 0.5 * C * V^2 in Joules."""
        val = self.voltage if v is None else v
        return 0.5 * self.capacitance * (val ** 2)

    def step(self, i_harvest: float, i_load: float, dt: float) -> float:
        """Advance capacitor voltage by dt using exact Euler voltage integration.

        Because dV/dt = (i_harvest - i_load) / C is constant over dt,
        0.5 * C * (V_unclamped^2 - V_prev^2) == V_avg * (i_harvest - i_load) * dt
        holds identically up to floating-point rounding.

        Returns:
            Average voltage during the unclamped step (used for load energy).
        """
        if dt <= 0.0:
            raise ValueError(f"Timestep dt must be positive, got {dt}")
        if i_harvest < 0.0:
            raise ValueError(f"i_harvest must be non-negative, got {i_harvest}")
        if i_load < 0.0:
            raise ValueError(f"i_load must be non-negative, got {i_load}")

        v_prev = self.voltage
        i_net = i_harvest - i_load
        v_unclamped = v_prev + (i_net / self.capacitance) * dt

        if v_unclamped < 0.0:
            # Physically, a passive load cannot pull capacitor below 0 V.
            # Scale effective step to the fraction that reaches 0 V.
            v_avg = 0.5 * v_prev
            frac = v_prev / (v_prev - v_unclamped) if v_prev > 0.0 else 0.0
            dt_eff = dt * frac
            self.e_harvested += v_avg * i_harvest * dt_eff
            self.e_consumed += v_avg * i_load * dt_eff
            self.voltage = 0.0
            return v_avg

        v_avg = 0.5 * (v_prev + v_unclamped)
        self.e_harvested += v_avg * i_harvest * dt
        self.e_consumed += v_avg * i_load * dt

        if v_unclamped > self.v_max:
            e_excess = self.energy(v_unclamped) - self.energy(self.v_max)
            self.e_shunted += e_excess
            self.voltage = self.v_max
        else:
            self.voltage = v_unclamped

        return v_avg

    def energy_balance_error(self) -> float:
        """Return |E_final - E_initial - (E_harvested - E_consumed - E_shunted)|."""
        delta_e = self.energy() - self.initial_energy
        net_in = self.e_harvested - self.e_consumed - self.e_shunted
        return abs(delta_e - net_in)

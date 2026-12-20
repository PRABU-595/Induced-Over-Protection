"""Metrics computation for intermittent computing simulations."""

from sim.device import SimulationResult


def forward_progress_per_hour(res: SimulationResult, duration_s: float) -> float:
    """Return completed application loops per simulated hour."""
    return res.completed_loops * (3600.0 / duration_s)


def overhead_fraction(res: SimulationResult) -> float:
    """Return (E_snapshot + E_restore) / total energy consumed."""
    if res.e_consumed_total <= 0.0:
        return 0.0
    return (res.e_snapshot_total + res.e_restore_total) / res.e_consumed_total


def attacker_cost_fraction(
    res_attacked: SimulationResult, res_benign: SimulationResult
) -> float:
    """Return energy withheld by the adversary relative to benign harvested energy."""
    if res_benign.e_harvested_actual <= 0.0:
        return 0.0
    withheld = res_benign.e_harvested_actual - res_attacked.e_harvested_actual
    return max(0.0, withheld / res_benign.e_harvested_actual)

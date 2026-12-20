"""Constructed baseline: instruction/loop-repetition livelock counter.

NOTICE (HONESTY / ATTRIBUTION):
  THIS IS A CONSTRUCTED BASELINE AUTHORED FOR THIS PAPER.
  It is NOT from prior work. All CSV columns, code comments, and figure
  legends must label it as `constructed_baseline_livelock_counter`.

Logic:
  Flags `livelock` (1) if the device experiences repeated boot/restore cycles
  with zero forward progress (completed_loops == 0 and failed_snapshots > 0).
  Otherwise predicts `benign` (0). Because state commits and loops advance
  under both Attack A (threshold_induction) and Attack B (mitigation_induction),
  this counter is expected to miss both induction attacks.
"""

from sim.device import SimulationResult


def predict_livelock_counter(res: SimulationResult) -> int:
    """Return 1 if livelock repetition is detected, else 0 (benign/other)."""
    if res.failed_snapshots > 0 and res.completed_loops == 0:
        return 1
    if res.num_restores >= 2 and res.completed_loops == 0:
        return 1
    return 0

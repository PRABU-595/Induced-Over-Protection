"""End-to-end reproduction script for Induced Over-Protection.

Runs unit tests and all experiments (Exp 1b, Exp 1c real RF, Exp 2a gate,
Exp 2 four-class detection, Exp 3 class-conditioned control & feasibility bound)
from a clean checkout (assuming data/mementos and data/eth_zurich are present;
use scripts/fetch_eth_positions.py to fetch ETH Zurich HDF5 files if needed).
"""

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run_step(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=ROOT, check=False)
    if res.returncode != 0:
        sys.exit(res.returncode)


def main() -> None:
    py = sys.executable
    run_step([py, "-m", "pytest", "-v"])
    run_step([py, "experiments/exp1b_revalidation.py"])
    run_step([py, "experiments/exp1c_real_traces.py"])
    run_step([py, "experiments/exp2a_gate.py"])
    run_step([py, "experiments/exp2_detection.py"])
    run_step([py, "experiments/exp3_control.py"])
    print("\nAll tests and experiments completed successfully.")


if __name__ == "__main__":
    main()

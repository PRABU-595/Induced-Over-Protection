"""Energy-harvesting trace loaders and documented synthetic fallback.

Supported real datasets:
  1. Mementos RFID traces (1..10):
     Source: spqr/mementos & ransford/mspsim (branch `mementos`, `traces/`),
             https://github.com/ransford/mspsim/tree/mementos/traces
     Native sampling: 1 kHz (dt = 1 ms), Intel DL WISP 4.1 analog front-end
     across a 30 kOhm load resistor. No upsampling required.
  2. ETH Zurich Long-Term Tracing of Indoor Solar Harvesting:
     Source: L. Sigrist, A. Gomez, L. Thiele (DATA '19),
             Zenodo DOI 10.5281/zenodo.3363925, CC-BY-4.0.
     Native sampling: ~1.0 s (1 Hz). Upsampled as a slow harvest envelope
     via zero-order hold to simulation dt = 1 ms (explicitly flagged).
  3. Synthetic indoor solar fallback:
     Explicitly flagged is_synthetic=True.
"""

from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class HarvestTrace:
    """Container for a time-series harvest current trace with provenance."""

    i_harvest: np.ndarray
    dt: float
    is_synthetic: bool
    source: str
    native_dt_s: float
    upsampled: bool
    v_raw_max: float | None = None
    occlusion_windows: int = 0


def load_mementos_rfid_trace(
    trace_id: int,
    data_dir: str | Path = "data/mementos",
    r_load_ohm: float = 30000.0,
    duration_s: float | None = None,
) -> HarvestTrace:
    """Load one of the 10 Mementos RFID 1-kHz voltage traces.

    Converts measured voltage across the 30 kOhm WISP front-end resistor into
    harvest current I_harvest(t) = max(0, V(t)) / R_load.
    Note: If V_raw_max < V_r (e.g., Trace 3 reaches only 3.238 V < 3.30 V),
    the trace cannot reach the board's operating threshold and must be
    classified as INVALID_BASELINE.
    """
    path = Path(data_dir) / f"{trace_id}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Mementos trace not found: {path}")

    data = np.loadtxt(path, dtype=float)
    v_meas = np.clip(data[:, 1], 0.0, None)
    if duration_s is not None:
        n_steps = int(round(duration_s / 1.0e-3))
        if len(v_meas) >= n_steps:
            v_meas = v_meas[:n_steps]

    i_harvest = v_meas / r_load_ohm
    return HarvestTrace(
        i_harvest=i_harvest,
        dt=1.0e-3,
        is_synthetic=False,
        source=f"Mementos RFID trace {trace_id} (1 kHz, WISP 4.1, 30 kOhm)",
        native_dt_s=1.0e-3,
        upsampled=False,
        v_raw_max=float(np.max(v_meas)),
    )


def load_eth_zurich_indoor_solar(
    pos: str = "pos16",
    data_dir: str | Path = "data/eth_zurich",
    sim_dt: float = 1.0e-3,
    start_sample: int = 0,
    duration_s: float = 300.0,
) -> HarvestTrace:
    """Load a window from ETH Zurich processed HDF5 indoor solar traces.

    Native sampling interval is ~1.0 s (1 Hz). Upsampled to `sim_dt` using
    zero-order hold as the slow harvest envelope (upsampled=True).
    Note: In the ETH Zurich RocketLogger convention, P_in = -1 * I_in * V_in,
    so harvested solar current is abs(I_in) (or -I_in clipped at 0).
    """
    import h5py

    p_path = Path(data_dir) / f"{pos}_power_relative.h5"
    if not p_path.exists():
        raise FileNotFoundError(f"ETH Zurich HDF5 not found: {p_path}")

    n_native = int(round(duration_s / 1.0))
    with h5py.File(p_path, "r") as f:
        # pandas HDF5 table/fixed format stores under 'dataset'
        grp = f["dataset"]
        if "block0_values" in grp:
            vals = grp["block0_values"][start_sample : start_sample + n_native]
            cols = [c.decode() if isinstance(c, bytes) else str(c) for c in grp["block0_items"][:]]
            i_idx = cols.index("I_in")
            i_in = vals[:, i_idx]
        else:
            table = grp["table"][start_sample : start_sample + n_native]
            i_in = table["I_in"]

    # RocketLogger convention: I_in is negative when harvesting
    i_native = np.clip(-np.asarray(i_in, dtype=float), 0.0, None)
    repeat_factor = max(1, int(round(1.0 / sim_dt)))
    i_upsampled = np.repeat(i_native, repeat_factor)

    return HarvestTrace(
        i_harvest=i_upsampled,
        dt=sim_dt,
        is_synthetic=False,
        source=f"ETH Zurich indoor solar ({pos}, 1 Hz envelope -> {sim_dt*1e3:g} ms ZOH)",
        native_dt_s=1.0,
        upsampled=True,
    )


def generate_synthetic_indoor_solar(
    duration: float,
    dt: float,
    i_nom: float = 200.0e-6,
    seed: int = 42,
) -> HarvestTrace:
    """Generate a synthetic indoor solar harvest trace (fallback only)."""
    rng = np.random.default_rng(seed)
    n_steps = int(round(duration / dt))
    t = np.arange(n_steps, dtype=float) * dt
    drift = 1.0 + 0.03 * np.sin(2.0 * np.pi * t / 120.0)
    noise = rng.normal(0.0, 0.01 * i_nom, size=n_steps)
    trace = np.clip(i_nom * drift + noise, 0.0, None)
    return HarvestTrace(
        i_harvest=trace,
        dt=dt,
        is_synthetic=True,
        source="synthetic:indoor_solar_v1",
        native_dt_s=dt,
        upsampled=False,
    )

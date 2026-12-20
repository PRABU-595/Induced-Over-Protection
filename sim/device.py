"""Intermittent execution device simulator.

Models an MSP430FR5969-like batteryless node executing a sense-process-transmit
application loop with FRAM checkpointing and restore.
"""

from dataclasses import dataclass, field
from typing import Callable
import numpy as np

from sim.capacitor import Capacitor
from sim.calibration import CalibrationLaw


@dataclass
class SimulationResult:
    """Summary metrics and optional time-series from a device simulation."""

    completed_loops: int
    committed_snapshots: int
    failed_snapshots: int
    brownouts_without_snapshot: int
    num_restores: int
    e_harvested_actual: float
    e_harvested_base: float
    e_consumed_total: float
    e_snapshot_total: float
    e_restore_total: float
    e_active_total: float
    e_sleep_total: float
    e_shunted: float
    energy_balance_error: float
    v_h_initial: float
    v_h_final: float
    v_h_max_observed: float
    v_h_mean_observed: float
    sigma_obs_max: float
    v_min_post_snapshot: float | None = None
    # Optional time-series (populated only when record_trace=True)
    t_trace: np.ndarray | None = field(default=None, repr=False)
    v_trace: np.ndarray | None = field(default=None, repr=False)
    v_h_trace: np.ndarray | None = field(default=None, repr=False)
    mode_trace: list[str] | None = field(default=None, repr=False)
    loops_trace: np.ndarray | None = field(default=None, repr=False)


class DeviceSimulator:
    """Fixed-timestep simulator for an intermittently-powered MCU."""

    def __init__(
        self,
        capacitance: float,
        state_size: int,
        calibration: CalibrationLaw,
        v_max: float,
        v_r: float,
        v_min: float,
        i_active: float,
        i_sleep: float,
        i_snapshot: float,
        i_restore: float,
        e_write_byte: float,
        e_read_byte: float,
        e_loop: float,
        dt: float,
    ) -> None:
        self.capacitance = capacitance
        self.state_size = state_size
        self.calibration = calibration
        self.v_max = v_max
        self.v_r = v_r
        self.v_min = v_min
        self.i_active = i_active
        self.i_sleep = i_sleep
        self.i_snapshot = i_snapshot
        self.i_restore = i_restore
        self.e_snapshot = state_size * e_write_byte
        self.e_restore = state_size * e_read_byte
        self.e_loop = e_loop
        self.dt = dt

    def run(
        self,
        i_harvest_trace: np.ndarray,
        i_base_trace: np.ndarray | None = None,
        reactive_hook: Callable[[int, str, float, float], float] | None = None,
        v_init: float | None = None,
        record_trace: bool = False,
        record_stride: int = 1,
        active_duty_scale: float = 1.0,
    ) -> SimulationResult:
        """Execute the simulation over i_harvest_trace."""
        n_steps = len(i_harvest_trace)
        if v_init is None:
            v_init = self.v_min

        cap = Capacitor(capacitance=self.capacitance, v_max=self.v_max, voltage=v_init)
        mode = "hibernating"

        restore_remaining = 0.0
        snapshot_remaining = 0.0
        loop_progress = 0.0
        committed_loop_progress = 0.0

        committed_snapshots = 0
        failed_snapshots = 0
        brownouts_without_snapshot = 0
        num_restores = 0

        e_snap_total = 0.0
        e_rest_total = 0.0
        e_act_total = 0.0
        e_slp_total = 0.0
        e_harvest_base = 0.0

        v_h_init = self.calibration.v_h
        v_h_max_obs = v_h_init
        v_h_sum = 0.0
        sigma_max = 0.0
        v_min_post_snap: float | None = None

        if record_trace:
            n_rec = (n_steps + record_stride - 1) // record_stride
            t_arr = np.empty(n_rec, dtype=float)
            v_arr = np.empty(n_rec, dtype=float)
            vh_arr = np.empty(n_rec, dtype=float)
            loops_arr = np.empty(n_rec, dtype=int)
            mode_list: list[str] = []
            rec_i = 0

        dt = self.dt
        v_min = self.v_min
        v_r = self.v_r
        e_loop = self.e_loop
        cal = self.calibration

        for idx in range(n_steps):
            i_h = float(i_harvest_trace[idx])
            if reactive_hook is not None:
                i_h = reactive_hook(idx, mode, cap.voltage, i_h)

            v_h = cal.observe(i_h)
            v_h_sum += v_h
            if v_h > v_h_max_obs:
                v_h_max_obs = v_h
            if cal.sigma_obs > sigma_max:
                sigma_max = cal.sigma_obs

            if mode == "hibernating":
                i_load = self.i_sleep
                v_avg = cap.step(i_h, i_load, dt)
                e_step_load = v_avg * i_load * dt
                e_slp_total += e_step_load
                if i_base_trace is not None:
                    e_harvest_base += v_avg * float(i_base_trace[idx]) * dt
                else:
                    e_harvest_base += v_avg * i_h * dt
                if cap.voltage >= v_r:
                    mode = "restoring"
                    restore_remaining = self.e_restore

            elif mode == "restoring":
                i_load = self.i_restore
                e_est = max(1e-18, cap.voltage * i_load * dt)
                dt_sub = dt * min(1.0, restore_remaining / e_est) if restore_remaining < e_est else dt
                v_avg = cap.step(i_h, i_load, dt_sub)
                e_step_load = v_avg * i_load * dt_sub
                e_rest_total += e_step_load
                restore_remaining -= e_step_load
                if i_base_trace is not None:
                    e_harvest_base += v_avg * float(i_base_trace[idx]) * dt_sub
                else:
                    e_harvest_base += v_avg * i_h * dt_sub

                if cap.voltage <= v_min:
                    mode = "hibernating"
                elif restore_remaining <= 1e-15:
                    num_restores += 1
                    if cap.voltage <= v_h:
                        mode = "snapshotting"
                        snapshot_remaining = self.e_snapshot
                    else:
                        mode = "active"

                dt_rem = dt - dt_sub
                if dt_rem > 1e-12:
                    if mode == "hibernating":
                        v_avg2 = cap.step(i_h, self.i_sleep, dt_rem)
                        e_slp_total += v_avg2 * self.i_sleep * dt_rem
                        e_harvest_base += v_avg2 * (float(i_base_trace[idx]) if i_base_trace is not None else i_h) * dt_rem
                    elif mode == "snapshotting":
                        e_est2 = max(1e-18, cap.voltage * self.i_snapshot * dt_rem)
                        dt_s2 = dt_rem * min(1.0, snapshot_remaining / e_est2) if snapshot_remaining < e_est2 else dt_rem
                        v_avg2 = cap.step(i_h, self.i_snapshot, dt_s2)
                        e_rem = v_avg2 * self.i_snapshot * dt_s2
                        e_snap_total += e_rem
                        snapshot_remaining -= e_rem
                        e_harvest_base += v_avg2 * (float(i_base_trace[idx]) if i_base_trace is not None else i_h) * dt_s2
                        if cap.voltage < v_min - 1e-9:
                            loop_progress = committed_loop_progress
                            failed_snapshots += 1
                            mode = "hibernating"
                        elif snapshot_remaining <= 1e-15:
                            committed_loop_progress = loop_progress
                            committed_snapshots += 1
                            if v_min_post_snap is None or cap.voltage < v_min_post_snap:
                                v_min_post_snap = cap.voltage
                            mode = "hibernating"
                    else:
                        v_avg2 = cap.step(i_h, self.i_active, dt_rem)
                        e_rem = v_avg2 * self.i_active * dt_rem
                        e_act_total += e_rem
                        loop_progress += e_rem / e_loop
                        e_harvest_base += v_avg2 * (float(i_base_trace[idx]) if i_base_trace is not None else i_h) * dt_rem

            elif mode == "active":
                i_load = self.i_active
                v_prev = cap.voltage
                dv_full = ((i_h - i_load) / self.capacitance) * dt
                if dv_full < 0.0 and v_prev > v_h and (v_prev + dv_full) <= v_h:
                    dt_sub = dt * (v_prev - v_h) / (-dv_full)
                    dt_sub = max(1e-12, min(dt, dt_sub))
                else:
                    dt_sub = dt

                v_avg = cap.step(i_h, i_load, dt_sub)
                e_step_load = v_avg * i_load * dt_sub
                e_act_total += e_step_load
                loop_progress += (e_step_load * active_duty_scale) / e_loop
                if i_base_trace is not None:
                    e_harvest_base += v_avg * float(i_base_trace[idx]) * dt_sub
                else:
                    e_harvest_base += v_avg * i_h * dt_sub

                if cap.voltage <= v_min:
                    loop_progress = committed_loop_progress
                    brownouts_without_snapshot += 1
                    mode = "hibernating"
                elif cap.voltage <= v_h:
                    mode = "snapshotting"
                    snapshot_remaining = self.e_snapshot

                dt_rem = dt - dt_sub
                if dt_rem > 1e-12 and mode == "snapshotting":
                    e_est2 = max(1e-18, cap.voltage * self.i_snapshot * dt_rem)
                    dt_s2 = dt_rem * min(1.0, snapshot_remaining / e_est2) if snapshot_remaining < e_est2 else dt_rem
                    v_avg2 = cap.step(i_h, self.i_snapshot, dt_s2)
                    e_rem = v_avg2 * self.i_snapshot * dt_s2
                    e_snap_total += e_rem
                    snapshot_remaining -= e_rem
                    if i_base_trace is not None:
                        e_harvest_base += v_avg2 * float(i_base_trace[idx]) * dt_s2
                    else:
                        e_harvest_base += v_avg2 * i_h * dt_s2
                    if cap.voltage < v_min - 1e-9:
                        loop_progress = committed_loop_progress
                        failed_snapshots += 1
                        mode = "hibernating"
                    elif snapshot_remaining <= 1e-15:
                        committed_loop_progress = loop_progress
                        committed_snapshots += 1
                        if v_min_post_snap is None or cap.voltage < v_min_post_snap:
                            v_min_post_snap = cap.voltage
                        mode = "hibernating"

            else:  # snapshotting
                i_load = self.i_snapshot
                e_est = max(1e-18, cap.voltage * i_load * dt)
                dt_sub = dt * min(1.0, snapshot_remaining / e_est) if snapshot_remaining < e_est else dt
                v_avg = cap.step(i_h, i_load, dt_sub)
                e_step_load = v_avg * i_load * dt_sub
                e_snap_total += e_step_load
                snapshot_remaining -= e_step_load
                if i_base_trace is not None:
                    e_harvest_base += v_avg * float(i_base_trace[idx]) * dt_sub
                else:
                    e_harvest_base += v_avg * i_h * dt_sub

                if cap.voltage < v_min - 1e-9:
                    loop_progress = committed_loop_progress
                    failed_snapshots += 1
                    mode = "hibernating"
                elif snapshot_remaining <= 1e-15:
                    committed_loop_progress = loop_progress
                    committed_snapshots += 1
                    if v_min_post_snap is None or cap.voltage < v_min_post_snap:
                        v_min_post_snap = cap.voltage
                    mode = "hibernating"

                dt_rem = dt - dt_sub
                if dt_rem > 1e-12:
                    v_avg2 = cap.step(i_h, self.i_sleep, dt_rem)
                    e_slp_total += v_avg2 * self.i_sleep * dt_rem
                    if i_base_trace is not None:
                        e_harvest_base += v_avg2 * float(i_base_trace[idx]) * dt_rem
                    else:
                        e_harvest_base += v_avg2 * i_h * dt_rem

            if record_trace and (idx % record_stride == 0):
                t_arr[rec_i] = idx * dt
                v_arr[rec_i] = cap.voltage
                vh_arr[rec_i] = v_h
                loops_arr[rec_i] = int(committed_loop_progress)
                mode_list.append(mode)
                rec_i += 1

        return SimulationResult(
            completed_loops=int(committed_loop_progress),
            committed_snapshots=committed_snapshots,
            failed_snapshots=failed_snapshots,
            brownouts_without_snapshot=brownouts_without_snapshot,
            num_restores=num_restores,
            e_harvested_actual=cap.e_harvested,
            e_harvested_base=e_harvest_base,
            e_consumed_total=cap.e_consumed,
            e_snapshot_total=e_snap_total,
            e_restore_total=e_rest_total,
            e_active_total=e_act_total,
            e_sleep_total=e_slp_total,
            e_shunted=cap.e_shunted,
            energy_balance_error=cap.energy_balance_error(),
            v_h_initial=v_h_init,
            v_h_final=cal.v_h,
            v_h_max_observed=v_h_max_obs,
            v_h_mean_observed=v_h_sum / max(1, n_steps),
            sigma_obs_max=sigma_max,
            v_min_post_snapshot=v_min_post_snap,
            t_trace=t_arr if record_trace else None,
            v_trace=v_arr if record_trace else None,
            v_h_trace=vh_arr if record_trace else None,
            mode_trace=mode_list if record_trace else None,
            loops_trace=loops_arr if record_trace else None,
        )

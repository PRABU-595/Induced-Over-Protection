"""Unit tests for device execution, livelock vs threshold induction distinction."""

import params
from sim.calibration import CalibrationLaw
from sim.device import DeviceSimulator
from sim.traces import generate_synthetic_indoor_solar
from sim.attacks import apply_threshold_induction, make_livelock_hook


def test_benign_execution_makes_forward_progress() -> None:
    trace = generate_synthetic_indoor_solar(duration=20.0, dt=params.DEFAULT_DT, seed=42)
    c = 100e-6
    state_size = 4096
    e_snap = state_size * params.E_WRITE_BYTE
    cal = CalibrationLaw(
        mode="adaptive",
        capacitance=c,
        v_min=params.V_MIN,
        e_snapshot=e_snap,
        k=5.0,
        v_h_max=3.1,
        window_steps=1000,
    )
    dev = DeviceSimulator(
        capacitance=c,
        state_size=state_size,
        calibration=cal,
        v_max=params.V_MAX,
        v_r=params.V_R,
        v_min=params.V_MIN,
        i_active=params.I_ACTIVE,
        i_sleep=params.I_SLEEP,
        i_snapshot=params.I_SNAPSHOT,
        i_restore=params.I_RESTORE,
        e_write_byte=params.E_WRITE_BYTE,
        e_read_byte=params.E_READ_BYTE,
        e_loop=params.E_LOOP,
        dt=params.DEFAULT_DT,
    )
    res = dev.run(trace.i_harvest)
    assert res.completed_loops > 0
    assert res.committed_snapshots > 0
    assert res.failed_snapshots == 0
    assert res.energy_balance_error < 1e-11


def test_livelock_blocks_snapshot_and_zero_progress() -> None:
    trace = generate_synthetic_indoor_solar(duration=15.0, dt=params.DEFAULT_DT, seed=42)
    c = 100e-6
    state_size = 4096
    e_snap = state_size * params.E_WRITE_BYTE
    # Static V_h too close to V_min (under-provisioned) so livelock causes brownout
    cal = CalibrationLaw(
        mode="static",
        capacitance=c,
        v_min=params.V_MIN,
        e_snapshot=e_snap,
        delta=0.02,
        static_margin=0.03,
        v_h_max=3.1,
    )
    dev = DeviceSimulator(
        capacitance=c,
        state_size=state_size,
        calibration=cal,
        v_max=params.V_MAX,
        v_r=params.V_R,
        v_min=params.V_MIN,
        i_active=params.I_ACTIVE,
        i_sleep=params.I_SLEEP,
        i_snapshot=params.I_SNAPSHOT,
        i_restore=params.I_RESTORE,
        e_write_byte=params.E_WRITE_BYTE,
        e_read_byte=params.E_READ_BYTE,
        e_loop=params.E_LOOP,
        dt=params.DEFAULT_DT,
    )
    res = dev.run(trace.i_harvest, reactive_hook=make_livelock_hook())
    assert res.completed_loops == 0
    assert res.committed_snapshots == 0
    assert res.failed_snapshots > 0


def test_threshold_induction_commits_snapshots_while_throttling() -> None:
    trace = generate_synthetic_indoor_solar(duration=20.0, dt=params.DEFAULT_DT, seed=42)
    attacked = apply_threshold_induction(trace.i_harvest, dt=params.DEFAULT_DT, period_s=0.2, duty=0.2, depth=1.0)
    c = 100e-6
    state_size = 4096
    e_snap = state_size * params.E_WRITE_BYTE
    cal = CalibrationLaw(
        mode="adaptive",
        capacitance=c,
        v_min=params.V_MIN,
        e_snapshot=e_snap,
        k=10.0,
        v_h_max=3.1,
        window_steps=1000,
    )
    dev = DeviceSimulator(
        capacitance=c,
        state_size=state_size,
        calibration=cal,
        v_max=params.V_MAX,
        v_r=params.V_R,
        v_min=params.V_MIN,
        i_active=params.I_ACTIVE,
        i_sleep=params.I_SLEEP,
        i_snapshot=params.I_SNAPSHOT,
        i_restore=params.I_RESTORE,
        e_write_byte=params.E_WRITE_BYTE,
        e_read_byte=params.E_READ_BYTE,
        e_loop=params.E_LOOP,
        dt=params.DEFAULT_DT,
    )
    res = dev.run(attacked)
    assert res.v_h_max_observed > res.v_h_initial
    assert res.committed_snapshots > 0
    assert res.failed_snapshots == 0

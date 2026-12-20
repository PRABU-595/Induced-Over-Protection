"""Unit tests for capacitor energy conservation and calibration laws."""

import math
import pytest

from sim.capacitor import Capacitor
from sim.calibration import CalibrationLaw, analytical_vh_collapse


def test_capacitor_energy_conservation_charging_and_discharging() -> None:
    cap = Capacitor(capacitance=100e-6, v_max=3.6, voltage=1.8)
    dt = 1e-3
    # Charge for 500 ms, then discharge for 300 ms
    for _ in range(500):
        cap.step(i_harvest=300e-6, i_load=1e-6, dt=dt)
    for _ in range(300):
        cap.step(i_harvest=50e-6, i_load=1.0e-3, dt=dt)

    assert cap.energy_balance_error() < 1e-12


def test_capacitor_energy_conservation_with_overvoltage_clamp() -> None:
    cap = Capacitor(capacitance=10e-6, v_max=3.6, voltage=3.5)
    dt = 1e-3
    for _ in range(200):
        cap.step(i_harvest=1.0e-3, i_load=1e-6, dt=dt)

    assert cap.voltage == pytest.approx(3.6)
    assert cap.e_shunted > 0.0
    assert cap.energy_balance_error() < 1e-12


def test_capacitor_energy_conservation_zero_clamp() -> None:
    cap = Capacitor(capacitance=10e-6, v_max=3.6, voltage=0.05)
    dt = 1e-3
    for _ in range(50):
        cap.step(i_harvest=0.0, i_load=1.0e-3, dt=dt)

    assert cap.voltage == 0.0
    assert cap.energy_balance_error() < 1e-12


def test_calibration_static_law() -> None:
    cal = CalibrationLaw(
        mode="static",
        capacitance=100e-6,
        v_min=1.8,
        e_snapshot=40e-6,
        delta=0.05,
        static_margin=0.2,
        v_h_max=3.1,
    )
    for val in [100e-6, 0.0, 200e-6, 0.0]:
        vh = cal.observe(val)
        assert vh == pytest.approx(2.0)


def test_calibration_adaptive_constant_harvest_has_zero_sigma() -> None:
    c = 100e-6
    v_min = 1.8
    e_snap = 40e-6
    cal = CalibrationLaw(
        mode="adaptive",
        capacitance=c,
        v_min=v_min,
        e_snapshot=e_snap,
        delta=0.05,
        k=5.0,
        v_h_max=3.1,
        window_steps=50,
    )
    for _ in range(50):
        vh = cal.observe(200e-6)

    expected = math.sqrt(v_min ** 2 + 2.0 * e_snap / c)
    assert cal.sigma_obs == pytest.approx(0.0, abs=1e-9)
    assert vh == pytest.approx(expected, rel=1e-6)


def test_calibration_adaptive_volatile_harvest_inflates_and_clips() -> None:
    c = 100e-6
    v_min = 1.8
    e_snap = 40e-6
    v_h_max = 3.1
    cal = CalibrationLaw(
        mode="adaptive",
        capacitance=c,
        v_min=v_min,
        e_snapshot=e_snap,
        delta=0.05,
        k=10.0,
        v_h_max=v_h_max,
        window_steps=100,
    )
    # 10% duty cycle square wave -> sigma_obs = sqrt((1-0.1)/0.1) = 3.0
    for i in range(100):
        i_h = 200e-6 if i % 10 == 0 else 0.0
        vh = cal.observe(i_h)

    assert cal.sigma_obs == pytest.approx(3.0, rel=1e-6)
    assert vh == pytest.approx(v_h_max)


def test_analytical_vh_collapse() -> None:
    vh_c = analytical_vh_collapse(v_r=3.3, e_snapshot=40e-6, e_restore=20e-6, capacitance=100e-6)
    expected = math.sqrt(3.3 ** 2 - 2.0 * 60e-6 / 100e-6)
    assert vh_c == pytest.approx(expected)
    assert analytical_vh_collapse(v_r=3.3, e_snapshot=1e-3, e_restore=1e-3, capacitance=10e-6) is None

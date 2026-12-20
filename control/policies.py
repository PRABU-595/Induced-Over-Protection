"""Control policies for Phase 3: static, adaptive, binary-driven, class-conditioned.

Policies:
  - static: fixed V_h = V_min + static_margin
  - adaptive: Hibernus++-style adaptive V_h (Attack A's target)
  - binary_driven: reproduced binary ASVM flag triggers EAM-style task-rate
        throttling (active_duty_scale = 0.5) on any detected "attack"
  - class_conditioned: uses the 4-class label (Ours_Linear) + genuine scarcity
        check to select the appropriate response, including SUPPRESSING
        mitigation under mitigation_induction (Attack B)
"""

from dataclasses import dataclass
import math


@dataclass
class PolicyAction:
    cal_mode: str
    static_margin: float
    v_h_max: float
    active_duty_scale: float
    action_name: str


def select_policy_action(
    policy: str,
    capacitance: float,
    state_size: int,
    e_write_byte: float,
    v_min: float,
    asvm_pred: int = 0,
    class4_pred: str = "benign",
    is_genuine_scarcity: bool = False,
    default_static_margin: float = 0.204,
    default_v_h_max: float = 3.1,
) -> PolicyAction:
    """Return the device configuration dictated by `policy`."""
    e_snap = state_size * e_write_byte
    v_safe = math.sqrt(v_min ** 2 + 2.0 * e_snap / capacitance) + 0.05
    safe_margin = v_safe - v_min

    if policy == "static":
        return PolicyAction(
            cal_mode="static",
            static_margin=default_static_margin,
            v_h_max=default_v_h_max,
            active_duty_scale=1.0,
            action_name="static_fixed",
        )

    if policy == "adaptive":
        return PolicyAction(
            cal_mode="adaptive",
            static_margin=default_static_margin,
            v_h_max=default_v_h_max,
            active_duty_scale=1.0,
            action_name="adaptive_hibernus_model",
        )

    if policy == "binary_driven":
        # EAM-style response: if binary ASVM fires, throttle task rate to 50%
        if asvm_pred == 1:
            return PolicyAction(
                cal_mode="adaptive",
                static_margin=default_static_margin,
                v_h_max=default_v_h_max,
                active_duty_scale=0.5,
                action_name="binary_throttle_50pct",
            )
        return PolicyAction(
            cal_mode="adaptive",
            static_margin=default_static_margin,
            v_h_max=default_v_h_max,
            active_duty_scale=1.0,
            action_name="binary_nominal",
        )

    if policy == "class_conditioned":
        if class4_pred == "threshold_induction":
            # Resist band collapse: cap V_h adaptation to safe nominal reserve
            return PolicyAction(
                cal_mode="adaptive",
                static_margin=safe_margin,
                v_h_max=min(default_v_h_max, v_safe),
                active_duty_scale=1.0,
                action_name="resist_band_collapse",
            )
        if class4_pred == "mitigation_induction":
            # SUPPRESS mitigation: device is healthy, override binary alarm
            return PolicyAction(
                cal_mode="adaptive",
                static_margin=safe_margin,
                v_h_max=default_v_h_max,
                active_duty_scale=1.0,
                action_name="suppress_mitigation",
            )
        if class4_pred == "livelock":
            # Raise V_h above zero-harvest snapshot threshold so state commits
            return PolicyAction(
                cal_mode="static",
                static_margin=safe_margin,
                v_h_max=default_v_h_max,
                active_duty_scale=1.0,
                action_name="raise_vh_livelock",
            )
        if is_genuine_scarcity:
            # Data-driven decision (exp3b): adaptive already achieves 0 brownouts
            # under scarcity; throttling halves throughput and worsens deadlines/staleness
            # with zero safety benefit. Match adaptive.
            return PolicyAction(
                cal_mode="adaptive",
                static_margin=safe_margin,
                v_h_max=default_v_h_max,
                active_duty_scale=1.0,
                action_name="adaptive_nominal_scarcity",
            )
        return PolicyAction(
            cal_mode="adaptive",
            static_margin=safe_margin,
            v_h_max=default_v_h_max,
            active_duty_scale=1.0,
            action_name="benign_nominal",
        )

    raise ValueError(f"Unknown policy: {policy}")

"""Physical and simulation parameters for the Induced Over-Protection study.

Every physical parameter is either sourced from the TI MSP430FR5969 datasheet
(SLAS704) or explicitly marked [ASSUMED] so it can be audited and swept.
"""

# =============================================================================
# MCU & Capacitor Parameters (MSP430FR5969-like batteryless node)
# =============================================================================

# Voltage thresholds (Volts)
V_MAX = 3.6          # TI MSP430FR5969 absolute/recommended max VCC (SLAS704)
V_R = 3.3            # Restore / activation threshold (nominal 3.3 V rail)
V_MIN = 1.8          # TI MSP430FR5969 minimum operating / brownout voltage (SLAS704)

# Current draws (Amperes)
# TI MSP430FR5969 active current is ~100 uA/MHz at 3.0 V from FRAM (SLAS704).
# At 8 MHz + typical sensor/radio peripheral average:
I_ACTIVE = 1.0e-3    # [ASSUMED] 1.0 mA active-mode current draw
# TI MSP430FR5969 LPM3.5 is ~0.25 uA, LPM4.5 is ~0.02 uA (SLAS704).
# Including external voltage supervisor & capacitor leakage:
I_SLEEP = 1.0e-6     # [ASSUMED] 1.0 uA hibernating current draw
I_SNAPSHOT = 1.5e-3  # [ASSUMED] 1.5 mA current draw during FRAM checkpoint write
I_RESTORE = 1.0e-3   # [ASSUMED] 1.0 mA current draw during FRAM checkpoint restore

# FRAM energy per byte (Joules / byte)
E_WRITE_BYTE = 10.0e-9  # [ASSUMED] 10 nJ/byte FRAM write energy
E_READ_BYTE = 5.0e-9    # [ASSUMED] 5 nJ/byte FRAM read energy

# Application loop energy (sense-process-transmit)
E_LOOP = 50.0e-6        # [ASSUMED] 50 uJ per completed application loop

# Default nominal device configuration
DEFAULT_C = 100.0e-6          # [ASSUMED] 100 uF storage capacitor
DEFAULT_STATE_SIZE = 4096     # [ASSUMED] 4 KiB volatile state to snapshot

# =============================================================================
# Calibration Law Parameters (Hibernus++-style model)
# =============================================================================

DEFAULT_DELTA_VH = 0.05       # [ASSUMED] minimum margin above V_MIN (V)
DEFAULT_STATIC_MARGIN = 0.15  # [ASSUMED] static V_h = V_MIN + margin (V)
DEFAULT_K = 5.0               # [ASSUMED] adaptive safety coefficient k
DEFAULT_VH_MAX = 3.1          # [ASSUMED] calibration clamp V_h_max (V)
DEFAULT_SIGMA_WINDOW_S = 1.0  # [ASSUMED] sliding window duration for sigma_obs (s)

# =============================================================================
# Simulation & Trace Parameters
# =============================================================================

DEFAULT_DT = 1.0e-3           # 1 ms fixed integration timestep (s)
DEFAULT_SIM_DURATION = 600.0  # 600 s (10 min) default simulation horizon
DEFAULT_SEED = 42             # Fixed global random seed

# Nominal indoor solar harvest current (Amperes)
# Typical indoor PV (e.g., AM-5412 at ~200-500 lux) delivers ~50-300 uA.
DEFAULT_I_HARVEST_NOM = 200.0e-6  # [ASSUMED] 200 uA nominal indoor solar harvest

# =============================================================================
# Experiment 1 Sweep Grids
# =============================================================================

# Capacitance sweep spanning 3 orders of magnitude: 10 uF to 10 mF
EXP1_C_GRID = [10.0e-6, 47.0e-6, 100.0e-6, 470.0e-6, 1.0e-3, 4.7e-3, 10.0e-3]

# Volatile state size sweep spanning >2 orders of magnitude: 256 B to 64 KiB
EXP1_STATE_SIZE_GRID = [256, 1024, 4096, 16384, 32768, 65536]

# Safety coefficient k sweep
EXP1_K_GRID = [2.0, 5.0, 10.0]

# Calibration clamp V_h_max sweep (note: values >= 3.2 V approach V_R=3.3 V)
EXP1_VH_MAX_GRID = [2.6, 2.9, 3.1, 3.25]

# Threshold induction (Attack A) default parameters
DEFAULT_ATTACK_A_PERIOD = 0.2     # [ASSUMED] 200 ms modulation period (s)
DEFAULT_ATTACK_A_DUTY = 0.2       # [ASSUMED] 20% ON duty cycle
DEFAULT_ATTACK_A_DEPTH = 1.0      # [ASSUMED] 100% suppression during OFF phase

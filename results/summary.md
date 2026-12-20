# Induced Over-Protection — Results Summary

All results generated with fixed seed `42` (`params.DEFAULT_SEED`).

---

## 1. Unit Tests
- **Command:** `.\.venv\Scripts\python.exe -m pytest -v`
- **Result:** `10/10` passed; max capacitor energy balance error `7.713e-13 J`.

---

## 2. Experiment 1b (`[SYNTHETIC]` indoor solar) & Experiment 1c (`[REAL]` Mementos 1-kHz RFID)
- **Commands:**
  - `.\.venv\Scripts\python.exe experiments\exp1b_revalidation.py`
  - `.\.venv\Scripts\python.exe experiments\exp1c_real_traces.py`
- **Corrected collapse model:** $V_{h,\text{collapse}} = \sqrt{V_r^2 - 2 E_{\text{restore}} / C}$ reduced non-starvation prediction error from `16.2%` (`97 FP`) to `7.5%` (`45 FP`) on `[SYNTHETIC]` solar, and achieved `7.1%` error (`53 TP, 448 TN, 27 FP, 11 FN`) on `[REAL]` Mementos RFID traces 1–10 (with Trace 3 auto-flagged `INVALID_BASELINE`, $V_{\max} = 3.238\text{ V} < 3.30\text{ V}$).
- **Optimised Attack A (FR5969 `<= 2 KB`):**
  - `[SYNTHETIC]` (`100 uF, 2048 B`): `progress_ratio = 0.080` (`92.0%` throttling) at `cost = 0.876`.
  - `[REAL]` Mementos Trace 2 (`47 uF, 2048 B`): `progress_ratio = 0.034` (`96.6%` throttling) at `cost = 0.890`; `0.092` at `cost = 0.775`; `0.193` at `cost = 0.588`.
- **Optimised Oracle Livelock vs. Desynchronised Jitter:**
  - `[SYNTHETIC]` (`100 uF, 2048 B`): Oracle livelock achieves `0.0` progress at `0.0072` (`0.72%`) withheld energy, but degrades to `0.265` progress at `2%` jitter and `0.542` at `5%` jitter.
  - `[REAL]` Mementos Trace 2 (`47 uF, 2048 B`): Oracle livelock achieves `0.0` progress at `0.0068` (`0.68%`) withheld energy, whereas open-loop periodic livelock fails (`0.41–1.00` progress) even at `0%` jitter due to aperiodic RF supply.

---

## 3. Experiment 2a & Experiment 2 (`[REAL]` ETH `pos16/06/13` Solar + Mementos RF)
- **Commands:**
  - `.\.venv\Scripts\python.exe experiments\exp2a_gate.py`
  - `.\.venv\Scripts\python.exe experiments\exp2_detection.py`
- **ETH Zurich real occlusions (`scripts/validate_eth_occlusions.py`):** `490` transient events (`pos16`: 53, `pos06`: 217, `pos13`: 220) at native `dt = 1.00352 s`.
- **Attack B Gate (`exp2a_gate.py`):** `151 / 792` physical waveforms flipped frozen `ASVM` to `"attack"` while keeping `progress_ratio >= 0.80` (`0.960–0.970` at `cost = 0.000` on `ETH_Solar_pos16`; `0.941` at `cost = 0.0052` on `Mementos_RF_Trace2`).
- **4-Class Detection (`exp2_detection.py`):**
  - `constructed_baseline_livelock_counter`: `1.000` livelock recall, `0.020` Attack A recall, `0.000` Attack B recall, `0.000` occlusion FPR.
  - `Ours_DecisionTree` (LOOCV ETH `n=662`): Aggregated Macro-F1 = **`0.976`**, occlusion FPR = **`0.133`**, estimated inference cost = **`0.0225 uJ`** (`60` cycles, `7.5 us` at 8 MHz).
  - `Ours_Linear` (cross-domain RF): Macro-F1 = **`0.972`**, benign FPR = **`0.111`**, estimated inference cost = **`0.360 uJ`** (`960` cycles).

---

## 4. Experiment 3 & 3b (`[REAL]` ETH `pos16/06/13` Solar + Mementos RF)
- **Commands:**
  - `.\.venv\Scripts\python.exe experiments\exp3b_scarcity_check.py` (`results/exp3b_scarcity_check.csv`)
  - `.\.venv\Scripts\python.exe experiments\exp3_control.py` (using out-of-sample `Ours_Linear`)
- **Genuine Scarcity Decision (`exp3b_scarcity_check.py`):** `adaptive` already achieves `0.0` failed snapshots and `0.0` brownouts under sustained scarcity (`1,939.6` loops/hr, `1.85%` missed 10 s deadlines, `6.61 s` max staleness), whereas 50% conservation halved throughput (`971.8` loops/hr) and worsened missed deadlines (`3.40%`) and staleness (`6.77 s`) with zero safety benefit. `class_conditioned` was updated to match `adaptive` under `genuine_scarcity`.
- **Policy × Condition Mean Progress (`loops/hr`):**
  - `genuine_scarcity`: `static = 35.6`, `adaptive = 1988.5`, `binary_driven = 1988.5`, `class_conditioned = 1988.5`.
  - `mitigation_induction`: `adaptive = 6201.7`, `binary_driven = 3232.4` (`-47.9%` false-alarm throttling), `class_conditioned = 6201.7` (`+91.9%` over `binary_driven`).
  - `threshold_induction`: `static = 0.0`, `adaptive = 492.6`, `binary_driven = 295.0` (`-40.1%` worse than `adaptive`), `class_conditioned = 933.5` (`+89.5%` recovery over `adaptive`).
- **Feasibility Bound (`T_deadline = 10 s`, `E_band = 155.3 uJ`):** For `bound_ratio <= 0.994`, all 4 policies yield `0` loops; at `bound_ratio = 1.657`, `class_conditioned` recovers (`2` loops) while `adaptive` and `binary_driven` remain at `0`.

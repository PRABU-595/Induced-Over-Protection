# Induced Over-Protection

Experimental apparatus and simulator for studying energy attacks against
batteryless (energy-harvesting, intermittently-powered) IoT devices.

## Clean-Checkout Reproduction

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt

# Fetch ETH Zurich pos06, pos13, pos16 (if not already in data/eth_zurich/)
.\.venv\Scripts\python.exe scripts\fetch_eth_positions.py --positions pos16 pos06 pos13
.\.venv\Scripts\python.exe scripts\validate_eth_occlusions.py --positions pos16 pos06 pos13

# Run full end-to-end suite (unit tests + Exp 1b, 1c, 2a, 2, 3)
.\.venv\Scripts\python.exe run_all.py
```

Fixed random seed: `42` (`params.DEFAULT_SEED`), logged in all output CSVs.

## Harvest Traces & Provenance

1. **Mementos RFID Traces 1–10 (`[REAL]`, 1 kHz native):**
   - **Source:** `spqr/mementos` / `ransford/mspsim` (`mementos` branch, `traces/1.txt`–`10.txt`)
   - **URL:** `https://github.com/ransford/mspsim/tree/mementos/traces`
   - **Sampling:** 1 kHz (`dt = 1 ms`, zero upsampling), Intel DL WISP 4.1 analog front-end across a 30 kOhm load resistor. Trace 3 (`V_raw_max = 3.238 V < 3.30 V`) is flagged `INVALID_BASELINE`.
2. **ETH Zurich Indoor Solar (`[REAL]`, `pos16`, `pos06`, `pos13`):**
   - **Source:** L. Sigrist, A. Gomez, L. Thiele, *"Dataset: Tracing Indoor Solar Harvesting,"* Proc. 2nd Workshop on Data Acquisition To Analysis (DATA '19), 2019. Zenodo DOI `10.5281/zenodo.3363925` (`https://zenodo.org/records/3363925`), v2.0 (`2019_08_processed.tar`), Licence: CC-BY-4.0.
   - **Native sampling:** `1.00352 s` (~1.0 Hz). Upsampled to `1 ms` via zero-order hold as the slow indoor solar envelope (physically justified since indoor solar varies on second-to-minute timescales).
   - **Occlusion rule:** `61 s` rolling median `>= 50.0 lux`, `>= 30%` drop, `1–30 s` duration, `>= 80%` recovery within `10 s` (`490` events total: `pos16`: 53, `pos06`: 217, `pos13`: 220).
3. **Attack Traces:** Derived by modulating the real benign traces.
4. **Synthetic Indoor Solar Fallback (`[SYNTHETIC]`):** Used only in `exp1b_revalidation.py` (`sim/traces.py:generate_synthetic_indoor_solar`), explicitly labelled `[SYNTHETIC]` in all CSVs and figures.

## Physical Parameters

Defined in `params.py`. MSP430FR5969 voltage limits (`V_max = 3.6 V`, `V_min = 1.8 V`, 2 KB SRAM) and active/sleep current scales are sourced from TI SLAS704; unverified parameters are marked `[ASSUMED]`.

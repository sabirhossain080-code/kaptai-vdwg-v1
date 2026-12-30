# `kaptai-vdwg` — Advisory Virtual Dual-Wing Gauge & Slope Decision-Support System

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](requirements.txt)

> **Advisory Scope & Datum-Safety Notice:** `kaptai-vdwg` is an **advisory-only** decision-support system designed to supplement—never replace—physical upstream gauge telemetry or bathymetry-calibrated hydrodynamic flood-routing models during extreme flash floods or spillway emergencies. All stage outputs for Kaptai Lake are expressed in native operational units (`ft PWD`) as **relative excess head above normal flat-lake conditions** without claiming an unverified absolute PWD–EGM2008 geodetic tie.
>
> **Hosted Demo Note:** The hosted Streamlit Community Cloud demo is offline unless currently running; users can run the Streamlit app locally (`streamlit run app/streamlit_app.py`) or open the self-contained offline HTML edition (`kaptai_vdwg_app.html`) directly in any modern browser.

---

## Overview

Single-gauge mountainous reservoirs connected across narrow internal constrictions frequently experience unmeasured upstream ponding during seasonal drawdown. **`kaptai-vdwg`** ingests a strictly causal **15- or 30-day rolling window** of the downstream dam-site water level and daily watershed-scale rainfall (ERA5-Land / CHIRPS / NWP weather forecasts / local catchment rain gauges), coupled with episodic **SWOT Version D** and **NASA ICESat-2 ATL13 v007** satellite altimetry passes via an exponentially damped scalar Kalman bias filter, to estimate for any operating day:

1. **Upstream Wing 2 Advisory Water Level** (`ft PWD` relative excess) with calibrated **90% and 95% two-regime step-scale conformal prediction intervals**;
2. **Dynamic Longitudinal Water-Surface Slopes** across the 4.5 km Subalong narrows (`cm/km`, `ft/km`), 10–55 km reservoir corridor, and a reconstructed **0–50 km longitudinal profile**;
3. **Drawdown-Decoupling Alert Status** (`Normal`, `Watch ≥ 1.0 ft`, `Advisory ≥ 2.0 ft`); and
4. **Dual-Wing Live-Storage Adjustment (`Mm³`)** propagated through audited Sentinel-1 VV and Sentinel-2 MNDWI hypsometry.

---

## Out-of-Sample Validation Summary (2020–2026)

Evaluated strictly out-of-sample under Leave-One-Year-Out (`LOYO`, *n* = 66 across 2020–2026; expanded sensitivity *n* = 68) and chronological Rolling-Forward CV (`2024–2026`, *n* = 47):

| Model Tier | LOYO RMSE (m / ft) | LOYO *R*² | LOYO 90% / 95% Cov. | Rolling RMSE (m / ft) | Rolling *R*² | Drawdown Storage MAE Red. (LOYO / Rolling) |
|---|---:|---:|---:|---:|---:|---:|
| **B0: Flat Lake (Status Quo)** | 0.388 / 1.27 | −0.335 | — | 0.376 / 1.23 | −0.420 | 0.0% / 0.0% |
| **M1: Seasonal Harmonic (DOY)** | 0.244 / 0.80 | 0.471 | 90.9% / 92.4% | 0.263 / 0.86 | 0.306 | 50.1% / 45.5% |
| **M1b: Dam Stage Only (No Rain)** | 0.210 / 0.69 | 0.608 | 90.9% / 95.5% | 0.183 / 0.60 | 0.662 | 50.6% / 54.5% |
| **M2a: Dam Gauge + Dam Rain (30d)** | 0.196 / 0.64 | 0.660 | 90.9% / 97.0% | 0.177 / 0.58 | 0.687 | 52.6% / 55.1% |
| **M2b: Dam Gauge + ERA5 Catch. (30d)** | 0.176 / 0.58 | 0.725 | 89.4% / 95.5% | 0.182 / 0.60 | 0.667 | 58.2% / 56.4% |
| **M2d: Catchment Ensemble (30d)** | 0.164 / 0.54 | 0.763 | 87.9% / 95.5% | 0.166 / 0.55 | 0.723 | 60.4% / 60.1% |
| **M3: Stage Only + SWOT/ATL13 Kalman** | 0.185 / 0.61 | 0.698 | 89.4% / 97.0% | 0.144 / 0.47 | 0.793 | 62.4% / 70.3% |
| **M3a: ERA5 (30d) + SWOT/ATL13 Kalman** | **0.157 / 0.52** | **0.781** | **92.4% / 95.5%** | **0.150 / 0.49** | **0.773** | **66.5% / 68.1%** |
| **M3b: Catch. Ens. (30d) + Kalman** | **0.152 / 0.50** | **0.796** | **92.4% / 93.9%** | **0.144 / 0.47** | **0.791** | **66.0% / 68.3%** |

- **Skill Decomposition (LOYO vs. Rolling-Forward Side by Side):** Dam stage alone (`M1b_StageOnly`, zero rainfall) delivers most of the total RMSE reduction over the flat-lake baseline (`75.2%` LOYO: `0.388 → 0.210 m` vs. `M3b 0.152 m`; `83.1%` Rolling: `0.376 → 0.183 m` vs. `M3b 0.144 m`). Paired year-block bootstrap and Wilcoxon tests (`scripts/06_latency_and_persistence_audit.py` for LOYO `n = 66`, 6 year blocks; `scripts/rolling_significance.py` for Rolling-Forward `n = 47`, only **3 calendar-year blocks** `2024–2026`, low-power) show that **in the main catchment-rain model (`M1b → M2d`, `M2d → M3b`), neither rainfall nor satellite assimilation gain is statistically significant in both tests**:
  - Adding 30-day catchment rainfall (`M1b → M2d`): **LOYO** `ΔRMSE = +0.0466 m`, 95% CI `[+0.0257, +0.0715] m`, `p = 0.0068` (significant); **Rolling** `ΔRMSE = +0.0173 m`, 95% CI `[−0.0178, +0.0600] m`, `p = 0.9707` (not significant).
  - Adding SWOT/ATL13 Kalman updates on top of catchment rainfall (`M2d → M3b`): **LOYO** `ΔRMSE = +0.0120 m`, 95% CI `[−0.0056, +0.0277] m`, `p = 0.0547` (not significant; Advisory `8/11` for both, `FP = 2` vs. `1`); **Rolling** `ΔRMSE = +0.0218 m`, 95% CI `[+0.0087, +0.0386] m`, `p = 0.0330` (significant, 3 year blocks; Advisory `5/8` for both, differing on `2024-04-16` and `2024-06-03`).
  - Adding Kalman updates to stage alone (`M1b → M3`) in **Rolling**: `ΔRMSE = +0.0400 m`, 95% CI `[+0.0102, +0.0745] m`, `p = 0.0279`; adding rainfall on top of stage+Kalman (`M3 → M3b`) in **Rolling**: `ΔRMSE = −0.0009 m`, 95% CI `[−0.0537, +0.0333] m`, `p = 0.2279` (no gain).
  - **Exploratory combined-model contrast (`M2e → M3c`, `scripts/rolling_significance.py`):** In the combined dam+catchment model, Kalman updates yield **LOYO** `ΔRMSE = +0.0234 m`, 95% CI `[+0.0010, +0.0432] m`, `p = 0.0452` and **Rolling** `ΔRMSE = +0.0342 m`, 95% CI `[+0.0253, +0.0507] m`, `p = 0.0257`. This exploratory model was not the pre-chosen primary model and *p*-values are not corrected for multiple comparisons.
  - As a LOYO sensitivity check excluding the single quality-passing `2022-05-31` ATL13 pass (all its Wing 1 points lie north of `22.73° N`, outside the companion paper's Wing 1 limits; `n = 65`, `results/sensitivity_without_20220531/`), `M2d → M3b` is `ΔRMSE = +0.0253 m` (95% CI `[+0.0064, +0.0436] m`, `p = 0.0171`; `0.1621 → 0.1368 m` at 0/0 d and `0.1493 m` at 3/45 d; Advisory recall `7/10` for `M2d` [`FP = 1`] and `M3b (0/0 d)` [`FP = 0`], `6/10` for `M3b (3/45 d)` [`FP = 0`]).
- **ICESat-2 ATL13 Extraction (`scripts/reproduce_atl13_wing_diff.py`):** The companion paper used latitude/longitude limits (`Wing 1: lat < 22.73° N`; `Wing 2: lat > 22.76° N, lon > 92.15° E`) with no MAD filter, yielding 28 robust passes and an April–June step of `+0.579 m`. This paper uses the SWOT PLD lake polygons (`4510009103`, `4510007803`) plus a per-granule, per-zone MAD filter to match the SWOT wing definitions, yielding 24 robust passes and a step of `+0.651 m`. The spatial boundary explains essentially all of the difference; applying the companion rules to the same 46 HDF5 files reproduces all 28 passes. Ninety-eight ATL13 v007 granules were found in NASA CMR; the 46 with points inside the companion limits were re-extracted, while the other 52 were not screened with the polygons (the companion limits cover `99.6%` of the Wing 2 polygon, so a missed dual-wing pass is unlikely).
- **Window Length (15d vs. 30d):** Under LOYO (`n = 66`), 30-day windows slightly outperform 15-day windows across all rainfall sources (`DamRain`: `0.1991 → 0.1960 m`; `CatchmentEns`: `0.1653 → 0.1636 m`; `Combined`: `0.1701 → 0.1700 m`; Kalman `M3d 0.1513 → M3c 0.1467 m`). Under chronological Rolling-Forward CV (`n = 47`), 30-day beats 15-day for `DamRain` (`0.1896 → 0.1767 m`) and `Combined` (`0.1651 → 0.1596 m`; Kalman `M3d 0.1256` vs. `M3c 0.1255 m`), whereas 15-day outperforms 30-day for `CatchmentEns` (`0.1533` vs. `0.1662 m`).
- **Uncertainty Scale Design & Privacy:** Uses a strict two-regime step function ($s_{\text{lo}}$ for $H_{\text{dam}} < 93.5\text{ ft PWD}$, $s_{\text{hi}}$ for $H_{\text{dam}} \ge 93.5\text{ ft PWD}$, fitted strictly on inner-LOYO training residuals inside each fold) across all training, ablation, Python, and HTML modules. Auditing confirms `sd_pred` (`≤ 2` unique values per fold), prediction-interval widths, `kalman_gain`, and `innovation` disclose only the binary drawdown regime, whereas published predictions (`y_prior`/`y_pred`) combined with public rainfall and `trained_operational_model.json` still allow partial, approximate recovery of low-water stage (`M2d` below `93.5 ft`: `MAE 1.89 ft`, median `1.27 ft`; at `≥ 93.5 ft`: `MAE 9.10 ft`, median `9.02 ft`).
- **Dynamic Slopes (40 dual-tile SWOT dates):** Subalong constriction gradient *R*² = **0.761** LOYO (RMSE `3.537 cm/km`) and **0.789** Rolling (`3.561 cm/km`); 10–55 km corridor slope *R*² = **0.715** LOYO (`M3c`, RMSE `0.773 cm/km`) and **0.692** Rolling (`M3b`, `0.812 cm/km`).
- **Alert Skill (`M3b`):** **100.0% Watch (`≥1.0 ft`) hit rate** (CSI = `0.789` LOYO, `0.769` Rolling) and **72.7% LOYO Advisory (`≥2.0 ft`) hit rate** (`8/11`, FAR = `11.1%`; Rolling Advisory hit rate `62.5%`, FAR = `0.0%`).
- **Multi-Sensor Stress Test:** Optical/SAR area inversion (RMSE `1.389–1.735 m`) cannot substitute for direct SWOT/ATL13 altimetry and must be restricted to hypsometric storage accounting, whereas calibrated Kalman fusion tolerates 50% SWOT outages (42-day gaps; `S5/S6` RMSE `0.505–0.510 ft`, *R*² = `0.762–0.786` across LOYO and Rolling).
- **Open-Meteo Historical Forecast Proxy (Retrospective, NOT Live Validated):** `scripts/07_retrain_operational_ablation.py` audits `historical-forecast-api.open-meteo.com/v1/forecast` across all 5 configured basin points (`best_match`/`ecmwf_ifs` 2019–2026 `n = 66`, `gfs_seamless` 2021-03-24–2026-07-31 `n = 61`, `ecmwf_ifs025` 2024-02-04–2026-07-31 `n = 43`) under both **live-mode domain-shift transfer** (shipped ERA5-Land/CHIRPS-trained weights fed Open-Meteo inputs: `0.1452 m` LOYO / `0.1305 m` Rolling under 3/45-day satellite delay on `IFS` 5-pt Combined, with 90%/95% PI coverage `90.9%/95.5%` LOYO and `89.4%/95.7%` Rolling) and **native Open-Meteo retraining** (`0.1489 m` LOYO / `0.1321 m` Rolling). On shorter-archive `GFS` (`n = 61` LOYO / `47` Rolling) and `IFS025` (`n = 43` LOYO / `31` Rolling) streams, shipped weights show no material RMSE degradation relative to native retraining (`0.1486` vs. `0.1665 m` LOYO on `GFS` 5-pt 3/45 d; `0.1458` vs. `0.1737 m` LOYO on `IFS025` 5-pt 3/45 d), though 90% PI coverage dips below nominal on the smaller `IFS025` and 4-pt `GFS` subsets (`76.7%–88.5%`). This retrospective Day-0 proxy does **not** reproduce multi-day operational forecast lead-time errors.

---

## Quick Start

### 1. Install Dependencies
```bash
git clone https://github.com/sabirhossain080-code/kaptai-vdwg-v1.git
cd kaptai-vdwg-v1
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Launch the Operational Advisory Dashboard
```bash
streamlit run app/streamlit_app.py
```

The 4-tab Streamlit interface (and standalone browser bundle `kaptai_vdwg_app.html`) runs immediately with **zero restricted data** across four modes:
1. **Open-Data Demo Mode:** Public SWOT/ATL13 passes + ERA5-Land/CHIRPS catchment rainfall (`data/processed/public_satellite_demo_bundle.csv`) paired with a **synthetic, display-only demo stage series** (not BPDB data; illustrative conversion is a display-only placeholder, not a verified PWD–EGM2008 tie).
2. **Local Utility CSV Upload (Session-Only):** Upload a local 15-/30-day CSV (`date`, `dam_stage_ft`, `catchment_rain_mm`) processed strictly in-memory with zero disk persistence.
3. **Interactive 30-Day Scenario Simulator:** Stress-test drawdown trajectories, pre-monsoon storm pulses, and episodic SWOT/ATL13 updates.
4. **Recent Weather (Open-Meteo) + Manual Stage:** Pull recent 5-point catchment rainfall over the configured coordinate grid (`api.open-meteo.com/v1/forecast`) using **completed days only, up to yesterday (`Asia/Dhaka`)** — no forecast rainfall is used.

### 3. Reproduce Public Tables 7–9 & Run Automated Parity + Privacy Audit
```bash
python3 -m py_compile app/*.py scripts/*.py tests/*.py
python3 scripts/04_verify_and_privacy_audit.py
python3 scripts/06_latency_and_persistence_audit.py
python3 scripts/rolling_significance.py
```
- `scripts/04_verify_and_privacy_audit.py` runs declarative JSON basin config/hypsometry parity checks, inference engine regression tests, **Python (`app/vdwg_engine.py`) vs. HTML (`kaptai_vdwg_app.html`) prediction parity via Node.js**, **README/manuscript markdown table vs. CSV parity checks**, headless Streamlit `AppTest` checks, and the automated privacy audit.
- `scripts/06_latency_and_persistence_audit.py` reproduces **Tables 7, 8, and 9** (stratified LOYO diagnostics & coverage, year-block bootstrap CIs & Wilcoxon tests, latency-aware causal replay vs. persistence, and post-hoc fixed-$\tau_b$ sensitivity) **directly from the public repository files** (`results/oof_loyo_wing2_head.csv` and `results/trained_operational_model.json`) with zero private BPDB dependency.
- `scripts/rolling_significance.py` runs the matching paired year-block bootstrap (`B = 10,000`, `SEED = 42`) and Wilcoxon signed-rank tests on `results/oof_rolling_wing2_head.csv` (`n = 47`, 3 calendar-year blocks `2024–2026`).

#### Browser App & Python-vs-Browser Parity Tests (`tests/`)
Both tests in `tests/` drive `kaptai_vdwg_app.html` in headless Chromium and require Playwright and Chromium:
```bash
pip install playwright
playwright install chromium
python3 tests/test_paper_app.py kaptai_vdwg_app.html
python3 tests/test_parity.py
```
- `tests/test_paper_app.py` verifies offline loading, CSV/live validation rules, notices, and UI behavior of `kaptai_vdwg_app.html` (optionally accepts original HTML and `chart.umd.js` arguments for regression comparison; writes a local `paper_app.png` screenshot).
- `tests/test_parity.py` runs identical synthetic inputs (30-/15-day windows, with/without dam rain, with/without satellite passes, all 4 demos, all rejected cases, simulator and simulated live Open-Meteo modes, plus headless Streamlit `AppTest`) through Python and the browser app and checks agreement.

---

## Repository Layout

```text
kaptai-vdwg-v1/
├── app/
│   ├── basin_config.py        # Declarative JSON basin schema loader & validator
│   ├── vdwg_engine.py         # Zero-private-data inference, Kalman filter & Open-Meteo engine
│   └── streamlit_app.py       # 4-tab advisory Streamlit web application
├── configs/
│   ├── kaptai_lake.json       # Kaptai Lake operational basin configuration (ft PWD, 5 rain pts)
│   ├── template_new_reservoir.json  # Generic metric template for new constricted reservoirs
│   └── TRANSFERABILITY_GUIDE.md     # 5-step deployment guide for other reservoirs
├── data/processed/
│   ├── public_satellite_demo_bundle.csv
│   ├── public_reconstructed_manifest.csv
│   └── s1_s2_hypsometry_params.json
├── results/
│   ├── trained_operational_model.json  # Exported Ridge weights, two-regime step UQ & Kalman params
│   ├── table_*.csv                     # Out-of-sample benchmark & stress-test summary tables
│   ├── oof_*.csv                       # Out-of-fold validation series (two-regime step scale; zero raw BPDB stage)
│   ├── retrain_v1_6/                   # Operational retraining, lag & Open-Meteo historical-forecast proxy ablation
│   └── figures/                        # 300-DPI Okabe-Ito validation figures (Figs. 1–5)
├── scripts/
│   ├── 01_ingest_and_features.py
│   ├── 02_models_and_validation.py
│   ├── 03_generate_figures.py
│   ├── 04_verify_and_privacy_audit.py            # Config, engine, Python-HTML & table-CSV parity, Streamlit & privacy tests
│   ├── 05_s1s2_assimilation_and_transferability.py
│   ├── 06_latency_and_persistence_audit.py       # Reproduces Tables 7–9 directly from public repo files
│   ├── 07_retrain_operational_ablation.py        # Reconciled retraining, lag & Open-Meteo historical-forecast ablation
│   └── rolling_significance.py                   # Rolling-Forward paired bootstrap & Wilcoxon significance tests
├── tests/
│   ├── test_paper_app.py      # Headless Chromium (Playwright) browser app validation & regression test
│   └── test_parity.py         # Python vs. browser app parity suite (Playwright + Streamlit AppTest)
├── .github/workflows/ci.yml
├── .zenodo.json
├── CITATION.cff
├── LICENSE
├── kaptai_vdwg_app.html
└── requirements.txt
```

---

## Transferring `kaptai-vdwg` to Another Reservoir

Site-specific geometry, units (`"ft"` or `"m"`), datum-tie verification flags, constriction reach lengths, low-stage thresholds, catchment rainfall coordinates, and upstream-arm hypsometry are completely decoupled into `configs/*.json`. Follow [`configs/TRANSFERABILITY_GUIDE.md`](configs/TRANSFERABILITY_GUIDE.md) and start from [`configs/template_new_reservoir.json`](configs/template_new_reservoir.json).

---

## Data Privacy, Reproducibility Scope & Governance

- **Restricted vs. Public Table Reproducibility:**
  - **Tables 2–5** (and the operational retraining/ablation pipeline in `scripts/01_ingest_and_features.py`, `02_models_and_validation.py`, `05_s1s2_assimilation_and_transferability.py`, and `07_retrain_operational_ablation.py`) require institutional **BPDB daily dam-stage data**. The Bangladesh Power Development Board (BPDB) gave permission to use these data for this study, while raw BPDB readings remain private and cannot be publicly redistributed.
  - **Tables 7–9** reproduce **directly and fully from the public repository files** (`results/oof_loyo_wing2_head.csv` and `results/trained_operational_model.json`) by running `python3 scripts/06_latency_and_persistence_audit.py`.
- **Zero Raw BPDB Files Bundled:** This public software repository bundles **zero restricted BPDB spreadsheets or raw daily BPDB stage records**. All operational dashboard modes, interactive demonstrations, public audit tables (Tables 7–9), and automated verification suites run end-to-end on the open datasets included here.

---

## Citation & License

Released under the [MIT License](LICENSE). See [`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json) for machine-readable citation metadata.

**Software Citation (`kaptai-vdwg`):**
> Hossain, M. S. (2026). *kaptai-vdwg: Advisory Virtual Dual-Wing Gauge and Slope Decision-Support System* (Version 1.0.2, released 2026-12-30) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25791866 (source repository: https://github.com/sabirhossain080-code/kaptai-vdwg-v1; supersedes v1.0.0 at https://doi.org/10.5281/zenodo.25662027).

**Companion Diagnostic Study (Paper 1 — 3-Author):**
> Hossain, M. S., Hossain, M. S., & Haque, M. N. (submitted). *Journal of Hydrology*. Companion open diagnostic archive: https://doi.org/10.5281/zenodo.25653008

**Sole Author & Developer:** Md. Sabir Hossain (`sabirhossain080@gmail.com`), Department of Civil Engineering, Rajshahi University of Engineering & Technology (RUET), Rajshahi-6204, Bangladesh.

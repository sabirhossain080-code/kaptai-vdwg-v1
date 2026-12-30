# Basin Transferability Guide (`kaptai-vdwg` Framework)

The **Virtual Dual-Wing Gauge (`kaptai-vdwg`)** software architecture is decoupled from Kaptai Lake's site-specific parameters via declarative JSON basin configuration files in `configs/`. Any single-gauge mountainous, dendritic, or gorge-constricted reservoir exhibiting low-stage upstream hydraulic decoupling can adopt this workflow in five reproducible steps:

## Step 1: Screen Eligibility (Paper 1 Diagnostic Gate)
Before calibrating a predictive virtual gauge, verify that the candidate reservoir satisfies three physical criteria:
1. **Multi-basin or constricted morphology:** Upstream inflow arm(s) separated from the dam-site gauge by a narrow gorge, submerged sill, or channel bottleneck (identifiable in the SWOT Prior Lake Database, PLD).
2. **Altimetric evidence of stage-dependent decoupling:** At least 20–30 paired satellite overpasses (SWOT Version D `L2_HR_Raster` + historical NASA ICESat-2 `ATL13.007` `ht_ortho` EGM2008) confirming that upstream-minus-downstream head ($\Delta h = W_{\text{up}} - W_{\text{down}}$) increases systematically during low-stage drawdown relative to high water.
3. **Optical/SAR hypsometry check:** If SWOT stage–area $R^2 < 0.50$ or `LakeSP` polygons overflow fixed basin masks, calibrate upstream arm linear stage–area curves using Sentinel-1 IW GRD and Sentinel-2 SR (`≥95%` valid coverage).

## Step 2: Author a Basin Configuration JSON
Copy [`template_new_reservoir.json`](template_new_reservoir.json) to `configs/<your_reservoir>.json` and populate:
- **`datum_and_units`:** Set `native_stage_unit` (`"m"` or `"ft"`), `datum_name` (e.g., `"PWD"`, `"m MSL"`, `"NGVD29"`), and `datum_tie_verified` (`false` unless a surveyed GNSS tie to EGM2008 exists — keeping `false` automatically enforces relative-excess framing across all dashboard views and bulletins).
- **`geometry`:** Enter SWOT PLD IDs for the downstream arm, upstream arm, and constriction reach, constriction length (km), and 3–5 representative upstream catchment coordinates for open weather-model rainfall queries (Open-Meteo / ERA5-Land / CHIRPS / GPM IMERG).
- **`hydraulic_regime`:** Set `low_stage_threshold_native` (stage below which throat conveyance restricts drainage, identified via uncoupled Spearman / breakpoint inspection against the dam gauge) and `rolling_window_days_default` (`30` days recommended; test `15` vs. `30` days via ablation).
- **`advisory_thresholds`:** Define `Watch` and `Advisory` relative head-excess thresholds in native units (e.g., `0.30 m` / `0.60 m` or `1.0 ft` / `2.0 ft`).
- **`hypsometry_upstream_arm`:** Enter Sentinel-2 MNDWI and Sentinel-1 VV linear slopes ($\text{km}^2/\text{m}$) and intercepts for dual-wing live-storage error propagation.

## Step 3: Validate the Config Schema
Run `python3 app/basin_config.py configs/<your_reservoir>.json` to verify schema compliance, unit-conversion integrity, and datum-safety guardrails.

## Step 4: Calibrate & Validate Out-of-Sample (Zero Leakage)
Run `scripts/01_ingest_and_features.py` and `scripts/02_models_and_validation.py` on your reservoir's daily dam-gauge + catchment rainfall + SWOT/ATL13 archive:
- Verify monotonic improvement from **Baseline 0 (Flat Lake)** → **Model 1 (Harmonic)** → **Model 2 (Bounded Low-Stage × 30-Day Catchment Rainfall)** → **Model 3 (+ Causal Scalar Kalman Satellite Assimilation)** under both **LOYO** and **Rolling-Forward CV**.
- Confirm empirical **90%/95% conformal PI coverage** and positive **Advisory-tier hit rate** before operational deployment.
- Keep `r_s1s2_proxy_enabled_by_default = false` unless your reservoir's S1/S2 area-inversion RMSE is strictly `< 0.30 m` (on steep mountainous reservoirs like Kaptai Lake, S1/S2 area inversion exhibits `~0.9–1.4 m` SD and should be restricted to hypsometric storage accounting rather than head assimilation).

## Step 5: Deploy the Advisory Dashboard (Zero Private Data Exposure)
Load the exported parameter bundle (`trained_operational_model.json`, containing learned weights only—never raw institutional gauge rows) and your basin JSON in `app/streamlit_app.py`. Operators supply their rolling 15- or 30-day dam stage and local/NWP catchment rainfall in session memory only.

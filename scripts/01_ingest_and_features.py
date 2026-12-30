#!/usr/bin/env python3
"""
Step 01: Data Ingestion, Causal 15-/30-Day Feature Engineering, and Target Alignment
Kaptai Lake Paper 2 — Virtual Dual-Wing Gauge & Operational Decision-Support System

Strict Guardrails Enforced:
- Never modifies files in data/raw/ (read-only).
- Never claims or applies an absolute PWD-EGM2008 geodetic datum tie.
- All rolling features are strictly causal (past-only, ending on day t; forward-fill only).
- Strictly separates restricted BPDB-matched files (private_bpdb_*, gitignored) from
  100% open public outputs (public_*, safe for GitHub/Zenodo and Streamlit Demo Mode).
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

FT_TO_M = 0.3048
INCH_TO_MM = 25.4
WING1_GEE_KM2 = 161.48
WING2_GEE_KM2 = 170.55
SUBALONG_REACH_KM = 4.50


def load_bpdb_clean() -> pd.DataFrame:
    """Load audited BPDB Analysis_Ready sheet and apply Paper 1 v8.0 spike screening."""
    df = pd.read_excel(RAW / "BPDB_QC_Final_Dataset.xlsx", sheet_name="Analysis_Ready")
    df["date"] = pd.to_datetime(df["_parsed_date"], errors="coerce")
    df = df[(df["date"] >= "2010-01-01") & (df["date"] <= "2026-07-31")].copy()
    df = df.sort_values("date").drop_duplicates("date")

    # Reindex to continuous daily calendar (2010-01-01 to 2026-07-31 = 6,056 days)
    cal = pd.date_range("2010-01-01", "2026-07-31", freq="D")
    df = df.set_index("date").reindex(cal)
    df.index.name = "date"

    wl12_raw = pd.to_numeric(df["Water Level(12AM)"], errors="coerce")
    head_raw = pd.to_numeric(df["Water Level(Head)"], errors="coerce")
    rain_in = pd.to_numeric(df["Rain-Fall(inch)"], errors="coerce")
    inflow_cfs = pd.to_numeric(df["Inflow(CFS)"], errors="coerce")
    spill_cfs = pd.to_numeric(df["Spillway Discharge(CFS)"], errors="coerce")
    ph_cfs = pd.to_numeric(df["Power House Discharge(CFS)"], errors="coerce")

    # Apply primary QC flag filter on WL12AM
    wl12 = wl12_raw.where(df["WL12AM_QC_Flag"] == "PASS")

    # Screen single-day reversing transcription spikes (>3.5 ft opposite-sign jumps)
    prev_diff = wl12 - wl12.shift(1)
    next_diff = wl12.shift(-1) - wl12
    is_spike = (
        (prev_diff.abs() > 3.5)
        & (next_diff.abs() > 3.5)
        & (np.sign(prev_diff) == -np.sign(next_diff))
    )
    wl12_clean = wl12.mask(is_spike)

    out = pd.DataFrame(index=cal)
    out.index.name = "date"
    out["bpdb_wl12_ft"] = wl12_clean
    out["bpdb_head_ft"] = head_raw.where(df["Head_QC_Flag"] == "PASS")
    # Causal operational stage: use clean 12AM, fallback to clean Head if 12AM absent,
    # then causal forward-fill up to 3 days (never backward-fill!)
    stage_op = out["bpdb_wl12_ft"].combine_first(out["bpdb_head_ft"])
    out["stage_ft"] = stage_op.ffill(limit=3)
    out["stage_is_observed"] = out["bpdb_wl12_ft"].notna().astype(int)

    # Dam-site rainfall (mm/day); clip negative artifacts if any; treat missing as 0 only after recording flag
    out["bpdb_rain_observed"] = rain_in.notna().astype(int)
    out["bpdb_rain_mm"] = (rain_in.clip(lower=0.0) * INCH_TO_MM).fillna(0.0)

    # Operational discharges (sensitivity diagnostics only; Inflow is stage-derived)
    out["bpdb_inflow_cfs"] = inflow_cfs
    out["bpdb_spillway_cfs"] = spill_cfs.fillna(0.0).clip(lower=0.0)
    out["bpdb_ph_cfs"] = ph_cfs.clip(lower=0.0)
    out["is_spillway_active"] = (out["bpdb_spillway_cfs"] > 0).astype(int)

    print(
        f"[BPDB] Calendar days={len(out)} | Clean WL12AM={out['bpdb_wl12_ft'].notna().sum()} "
        f"(reversing spikes screened={int(is_spike.sum())}) | "
        f"Stage range={out['bpdb_wl12_ft'].min():.2f}-{out['bpdb_wl12_ft'].max():.2f} ft PWD"
    )
    return out.reset_index()


def load_catchment_rainfall() -> pd.DataFrame:
    """Load audited 100%-complete ERA5-Land and CHIRPS daily catchment rainfall (2009-12-02..2026-07-31)."""
    era5 = pd.read_csv(RAW / "era5land_daily_2009_2026.csv")
    chirps = pd.read_csv(RAW / "chirps_daily_2009_2026.csv")

    era5["date"] = pd.to_datetime(era5["date"])
    chirps["date"] = pd.to_datetime(chirps["date"])

    e = era5[["date", "basin_mean_mm", "point_pixel_mm"]].rename(
        columns={"basin_mean_mm": "era5_basin_mm", "point_pixel_mm": "era5_dam_mm"}
    )
    c = chirps[["date", "basin_mean_mm", "point_pixel_mm"]].rename(
        columns={"basin_mean_mm": "chirps_basin_mm", "point_pixel_mm": "chirps_dam_mm"}
    )
    rain = e.merge(c, on="date", how="outer").sort_values("date").reset_index(drop=True)
    rain["catchment_ens_mm"] = 0.5 * (rain["era5_basin_mm"] + rain["chirps_basin_mm"])
    rain["era5_up_minus_dam_mm"] = rain["era5_basin_mm"] - rain["era5_dam_mm"]
    rain["chirps_up_minus_dam_mm"] = rain["chirps_basin_mm"] - rain["chirps_dam_mm"]

    print(
        f"[Catchment Rain] Rows={len(rain)} | Range={rain['date'].min().date()}..{rain['date'].max().date()} | "
        f"Missing ERA5={rain['era5_basin_mm'].isna().sum()}, CHIRPS={rain['chirps_basin_mm'].isna().sum()}"
    )
    return rain


def compute_api(series: pd.Series, decay: float, window: int) -> pd.Series:
    """Strictly causal exponentially decayed Antecedent Precipitation Index over past `window` days."""
    weights = np.array([decay**k for k in range(window)], dtype=float)
    # Reverse weights because rolling passes [t-window+1, ..., t]
    w_rev = weights[::-1]
    return series.rolling(window=window, min_periods=1).apply(
        lambda x: float(np.dot(x, w_rev[-len(x):])), raw=True
    )


def add_causal_rolling_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal 15-day and 30-day rolling operational features (zero future leakage)."""
    df = daily.sort_values("date").reset_index(drop=True).copy()

    # Calendar / DOY harmonics
    doy = df["date"].dt.day_of_year.astype(float)
    df["doy"] = doy
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["sin1"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["cos1"] = np.cos(2.0 * np.pi * doy / 365.25)
    df["sin2"] = np.sin(4.0 * np.pi * doy / 365.25)
    df["cos2"] = np.cos(4.0 * np.pi * doy / 365.25)

    # Dam stage state & physical low-stage hinges (native ft PWD)
    s = df["stage_ft"]
    df["hinge_95"] = np.maximum(0.0, 95.0 - s)
    df["hinge_93_5"] = np.maximum(0.0, 93.5 - s)
    df["hinge_90"] = np.maximum(0.0, 90.0 - s)
    df["hinge_86"] = np.maximum(0.0, 86.0 - s)
    # Physically bounded / concave low-stage activation (prevents linear blow-up during extreme droughts like 2023)
    df["log_hinge_93_5"] = np.log1p(df["hinge_93_5"])
    df["low_stage_sig"] = 1.0 / (1.0 + np.exp((s - 91.5) / 2.5))
    df["inv_depth_proxy"] = 1.0 / np.maximum(s - 75.0, 2.5)

    # Rolling 15-day & 30-day stage dynamics
    df["dH_3d_ft"] = s - s.shift(3)
    df["dH_7d_ft"] = s - s.shift(7)
    df["dH_15d_ft"] = s - s.shift(15)
    df["dH_30d_ft"] = s - s.shift(30)
    df["stage_min_15d_ft"] = s.rolling(15, min_periods=1).min()
    df["stage_min_30d_ft"] = s.rolling(30, min_periods=1).min()
    df["stage_mean_15d_ft"] = s.rolling(15, min_periods=1).mean()
    df["stage_mean_30d_ft"] = s.rolling(30, min_periods=1).mean()
    df["dd_days_15d"] = (s < 93.5).astype(float).rolling(15, min_periods=1).sum()
    df["dd_days_30d"] = (s < 93.5).astype(float).rolling(30, min_periods=1).sum()
    df["refill_7d_pos_ft"] = np.maximum(0.0, df["dH_7d_ft"])
    df["drawdown_15d_rate_ft"] = np.maximum(0.0, -df["dH_15d_ft"])

    # Rolling rainfall features for each rainfall source
    rain_sources = {
        "dam": "bpdb_rain_mm",
        "era5": "era5_basin_mm",
        "chirps": "chirps_basin_mm",
        "ens": "catchment_ens_mm",
    }
    for prefix, col in rain_sources.items():
        r = df[col].fillna(0.0)
        df[f"{prefix}_rain_3d"] = r.rolling(3, min_periods=1).sum()
        df[f"{prefix}_rain_7d"] = r.rolling(7, min_periods=1).sum()
        df[f"{prefix}_rain_15d"] = r.rolling(15, min_periods=1).sum()
        df[f"{prefix}_rain_30d"] = r.rolling(30, min_periods=1).sum()
        df[f"{prefix}_api_15d"] = compute_api(r, decay=0.85, window=15)
        df[f"{prefix}_api_30d"] = compute_api(r, decay=0.90, window=30)
        df[f"{prefix}_log_api_15d"] = np.log1p(df[f"{prefix}_api_15d"])
        df[f"{prefix}_log_api_30d"] = np.log1p(df[f"{prefix}_api_30d"])
        df[f"{prefix}_max3d_15d"] = df[f"{prefix}_rain_3d"].rolling(15, min_periods=1).max()
        df[f"{prefix}_max3d_30d"] = df[f"{prefix}_rain_3d"].rolling(30, min_periods=1).max()

        # Physically motivated bounded hydraulic interaction: shallow throat x antecedent rain pulse
        df[f"{prefix}_hinge935_x_logr7"] = df["hinge_93_5"] * np.log1p(df[f"{prefix}_rain_7d"])
        df[f"{prefix}_hinge935_x_logr15"] = df["hinge_93_5"] * np.log1p(df[f"{prefix}_rain_15d"])
        df[f"{prefix}_hinge935_x_logr30"] = df["hinge_93_5"] * np.log1p(df[f"{prefix}_rain_30d"])
        df[f"{prefix}_hinge935_x_logapi15"] = df["hinge_93_5"] * df[f"{prefix}_log_api_15d"]
        df[f"{prefix}_hinge935_x_logapi30"] = df["hinge_93_5"] * df[f"{prefix}_log_api_30d"]
        df[f"{prefix}_loghinge_x_logapi15"] = df["log_hinge_93_5"] * df[f"{prefix}_log_api_15d"]
        df[f"{prefix}_loghinge_x_logapi30"] = df["log_hinge_93_5"] * df[f"{prefix}_log_api_30d"]
        df[f"{prefix}_sig_x_logapi15"] = df["low_stage_sig"] * df[f"{prefix}_log_api_15d"]
        df[f"{prefix}_sig_x_logapi30"] = df["low_stage_sig"] * df[f"{prefix}_log_api_30d"]
        df[f"{prefix}_invdepth_x_logapi30"] = df["inv_depth_proxy"] * df[f"{prefix}_log_api_30d"]

    # Spatial rainfall contrast (upstream catchment minus dam point) over 15d and 30d
    df["era5_spatial_diff_15d"] = df["era5_up_minus_dam_mm"].fillna(0.0).rolling(15, min_periods=1).sum()
    df["era5_spatial_diff_30d"] = df["era5_up_minus_dam_mm"].fillna(0.0).rolling(30, min_periods=1).sum()
    df["chirps_spatial_diff_15d"] = df["chirps_up_minus_dam_mm"].fillna(0.0).rolling(15, min_periods=1).sum()
    df["chirps_spatial_diff_30d"] = df["chirps_up_minus_dam_mm"].fillna(0.0).rolling(30, min_periods=1).sum()

    # Diagnostic sensitivity feature (back-calculated BPDB inflow — NEVER used in primary model)
    df["bpdb_inflow_7d_mean"] = df["bpdb_inflow_cfs"].rolling(7, min_periods=1).mean()
    df["bpdb_inflow_15d_mean"] = df["bpdb_inflow_cfs"].rolling(15, min_periods=1).mean()
    return df


def compute_longitudinal_slope_targets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract raw longitudinal slopes per SWOT dual-tile date from Test1_Longitudinal_1km_Bins.csv
    and constriction step from Test1_Constriction_Steps.csv.

    Note: Baseline static-profile subtraction is performed strictly inside training folds
    during CV to prevent data leakage; here we export raw per-date slopes and 1 km profiles.
    """
    bins = pd.read_csv(RAW / "Test1_Longitudinal_1km_Bins.csv")
    steps = pd.read_csv(RAW / "Test1_Constriction_Steps.csv")
    bins["date"] = pd.to_datetime(bins["date"])
    steps["date"] = pd.to_datetime(steps["date"])

    def ols_slope_cm_per_km(sub: pd.DataFrame, col: str = "dwse") -> float:
        valid = sub[["km", col]].dropna()
        if len(valid) < 5:
            return np.nan
        x = valid["km"].to_numpy(dtype=float)
        y = valid[col].to_numpy(dtype=float)
        xm, ym = x.mean(), y.mean()
        den = np.sum((x - xm) ** 2)
        if den <= 0:
            return np.nan
        return float(np.sum((x - xm) * (y - ym)) / den * 100.0)  # cm/km

    rows = []
    for dt, grp in bins.groupby("date"):
        rows.append(
            {
                "date": dt,
                "is_dd_cal": bool(grp["is_dd"].iloc[0]),
                "slope_corridor_raw_cm_km": ols_slope_cm_per_km(grp[(grp["km"] >= 10) & (grp["km"] <= 55)]),
                "slope_w1_raw_cm_km": ols_slope_cm_per_km(grp[(grp["km"] >= 5) & (grp["km"] <= 24)]),
                "slope_w2_raw_cm_km": ols_slope_cm_per_km(grp[(grp["km"] >= 30) & (grp["km"] <= 55)]),
                "n_bins_corridor": int(grp[(grp["km"] >= 10) & (grp["km"] <= 55)]["dwse"].notna().sum()),
            }
        )
    slope_df = pd.DataFrame(rows).merge(
        steps[["date", "step_all", "step_clean"]], on="date", how="outer"
    )
    slope_df["subalong_grad_raw_cm_km"] = slope_df["step_clean"] / SUBALONG_REACH_KM * 100.0
    slope_df["subalong_grad_all_cm_km"] = slope_df["step_all"] / SUBALONG_REACH_KM * 100.0
    return slope_df.sort_values("date").reset_index(drop=True), bins


def load_satellite_targets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assemble unified SWOT + ICESat-2 ATL13 v007 target table and reconstructed public manifest."""
    # 1. SWOT 100 m Raster QC-valid 47 dates
    r47 = pd.read_excel(RAW / "Track2_50Date_Audit_Summary.xlsx", sheet_name="4_Master_47ValidDates")
    r47["date"] = pd.to_datetime(r47["acq_date"])
    r47["w2_minus_w1_m"] = -pd.to_numeric(r47["diff_median_qc"], errors="coerce")  # W2 - W1
    swot_r = pd.DataFrame(
        {
            "date": r47["date"],
            "sensor": "SWOT_Raster",
            "crid": r47["crid"].astype(str),
            "cycle": pd.to_numeric(r47["cycle"], errors="coerce"),
            "w1_wse_m": pd.to_numeric(r47["qc_wse_median_m_w1"], errors="coerce"),
            "w2_wse_m": pd.to_numeric(r47["qc_wse_median_m_w2"], errors="coerce"),
            "w2_minus_w1_m": r47["w2_minus_w1_m"],
            "n_seg_min": np.nan,
            "is_primary": True,
            "source_product": "SWOT_L2_HR_Raster_100m_D0",
        }
    )

    # 2. SWOT LakeSP Cycle 33 (2025-05-24, absent from downloaded 100m raster archive -> sensitivity)
    lakesp = pd.read_csv(RAW / "Step7_2_LakeSP_Paired_46_Enriched.csv")
    lakesp["date"] = pd.to_datetime(lakesp["date"])
    c33 = lakesp[lakesp["date"] == "2025-05-24"].copy()
    swot_c33 = pd.DataFrame(
        {
            "date": c33["date"],
            "sensor": "SWOT_LakeSP",
            "crid": c33["w1_crid"].astype(str),
            "cycle": pd.to_numeric(c33["cycle"], errors="coerce"),
            "w1_wse_m": pd.to_numeric(c33["w1_wse_m"], errors="coerce"),
            "w2_wse_m": pd.to_numeric(c33["w2_wse_m"], errors="coerce"),
            "w2_minus_w1_m": pd.to_numeric(c33["w2_wse_m"], errors="coerce")
            - pd.to_numeric(c33["w1_wse_m"], errors="coerce"),
            "n_seg_min": np.nan,
            "is_primary": False,
            "source_product": "SWOT_L2_HR_LakeSP_D0_Cycle33",
        }
    )

    # 3. ICESat-2 ATL13 v007 same-day passes (primary robust threshold: >=10 seg/wing)
    atl = pd.read_csv(RAW / "Test2_ICESat2_ATL13.csv")
    atl["date"] = pd.to_datetime(atl["date"])
    atl_sd = atl.dropna(subset=["W1", "W2", "W2_minus_W1"]).copy()
    atl_sd["n_seg_min"] = np.minimum(atl_sd["n1"].astype(float), atl_sd["n2"].astype(float))
    atl_df = pd.DataFrame(
        {
            "date": atl_sd["date"],
            "sensor": "ATL13_v007",
            "crid": "ATL13.007",
            "cycle": np.nan,
            "w1_wse_m": atl_sd["W1"].astype(float),
            "w2_wse_m": atl_sd["W2"].astype(float),
            "w2_minus_w1_m": atl_sd["W2_minus_W1"].astype(float),
            "n_seg_min": atl_sd["n_seg_min"],
            "is_primary": atl_sd["n_seg_min"] >= 10.0,
            "source_product": "ICESat2_ATL13_v007",
        }
    )

    targets = pd.concat([swot_r, swot_c33, atl_df], ignore_index=True)
    targets = targets.sort_values(["date", "sensor"]).reset_index(drop=True)

    # Merge longitudinal slopes onto SWOT dates
    slope_df, _ = compute_longitudinal_slope_targets()
    targets = targets.merge(
        slope_df[
            [
                "date",
                "step_all",
                "step_clean",
                "subalong_grad_raw_cm_km",
                "slope_corridor_raw_cm_km",
                "slope_w1_raw_cm_km",
                "slope_w2_raw_cm_km",
            ]
        ],
        on="date",
        how="left",
    )

    # Build reconstructed public SWOT + ATL13 manifest (100% open, zero BPDB)
    r_man = pd.read_csv(RAW / "Phase5_Canonical_Raster_Manifest.csv")
    r_man["date"] = pd.to_datetime(r_man["acq_date"])
    r_sum = (
        r_man.groupby("date", as_index=False)
        .agg(
            raster_cycle=("cycle", "first"),
            raster_pass=("pass_id", "first"),
            raster_crid=("crid", "first"),
            raster_tiles=("scene_tile", lambda x: ",".join(sorted(set(x.astype(str))))),
            raster_start_utc=("start_time_utc", "min"),
        )
    )
    pub_manifest = targets[
        [
            "date",
            "sensor",
            "crid",
            "cycle",
            "is_primary",
            "w1_wse_m",
            "w2_wse_m",
            "w2_minus_w1_m",
            "n_seg_min",
            "step_clean",
            "subalong_grad_raw_cm_km",
            "slope_w2_raw_cm_km",
            "slope_corridor_raw_cm_km",
            "source_product",
        ]
    ].merge(r_sum, on="date", how="left")

    print(
        f"[Satellite Targets] Total rows={len(targets)} | Primary={int(targets['is_primary'].sum())} "
        f"(SWOT={int((targets['sensor']=='SWOT_Raster').sum())}, ATL13_rob={int(((targets['sensor']=='ATL13_v007')&targets['is_primary']).sum())}) | "
        f"Slope rows={targets['slope_w2_raw_cm_km'].notna().sum()}"
    )
    return targets, pub_manifest


def calibrate_s1_s2_hypsometry() -> dict:
    """Calibrate Wing 1 & Wing 2 linear stage-area hypsometry from S1 VV and S2 MNDWI (>=95% coverage)."""
    wsa = pd.read_csv(RAW / "Kaptai_Track2_S1_S2_WSA_46dates_clean.csv")
    wsa["date"] = pd.to_datetime(wsa["swot_date"])
    lakesp = pd.read_csv(RAW / "Step7_2_LakeSP_Paired_46_Enriched.csv")
    lakesp["date"] = pd.to_datetime(lakesp["date"])

    w1 = wsa[wsa["wing_name"] == "Wing1_West_Dam"].merge(
        lakesp[["date", "w1_wse_m"]], on="date", how="inner"
    )
    w2 = wsa[wsa["wing_name"] == "Wing2_East_Main"].merge(
        lakesp[["date", "w2_wse_m"]], on="date", how="inner"
    )

    def fit_line(df: pd.DataFrame, h_col: str, a_col: str, cov_col: str, poly_km2: float) -> dict:
        sub = df[df[cov_col] >= 0.95 * poly_km2][[h_col, a_col]].dropna()
        x = sub[h_col].to_numpy(dtype=float)
        y = sub[a_col].to_numpy(dtype=float)
        slope, intercept = np.polyfit(x, y, 1)
        yhat = slope * x + intercept
        ss_res = np.sum((y - yhat) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = float(1.0 - ss_res / ss_tot)
        # Standard error of fitted mean at h = 24.5 m
        n = len(x)
        s_err = np.sqrt(ss_res / max(n - 2, 1))
        se_24_5 = float(s_err * np.sqrt(1.0 / n + (24.5 - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2)))
        return {
            "n": int(n),
            "slope_km2_per_m": float(slope),
            "intercept_km2": float(intercept),
            "r2": r2,
            "area_at_24_5m_km2": float(slope * 24.5 + intercept),
            "se_at_24_5m_km2": se_24_5,
            "live_swing_24_33m_Mm3": float(9.0 * (slope * 28.5 + intercept)),
        }

    params = {
        "wing1_s2_mndwi": fit_line(w1, "w1_wse_m", "s2_wsa_mndwi_km2", "s2_clear_km2", WING1_GEE_KM2),
        "wing1_s1_vv": fit_line(w1, "w1_wse_m", "s1_wsa_vv_km2", "s1_valid_km2", WING1_GEE_KM2),
        "wing2_s2_mndwi": fit_line(w2, "w2_wse_m", "s2_wsa_mndwi_km2", "s2_clear_km2", WING2_GEE_KM2),
        "wing2_s1_vv": fit_line(w2, "w2_wse_m", "s1_wsa_vv_km2", "s1_valid_km2", WING2_GEE_KM2),
        "observed_low_stage_2024_04_23_w2_s2_km2": 75.47,
        "observed_low_stage_2024_04_23_w2_s1_km2": 81.64,
    }
    print(
        f"[Hypsometry] W2 S2 slope={params['wing2_s2_mndwi']['slope_km2_per_m']:.2f} km2/m (R2={params['wing2_s2_mndwi']['r2']:.3f}, A@24.5={params['wing2_s2_mndwi']['area_at_24_5m_km2']:.2f}) | "
        f"W2 S1 slope={params['wing2_s1_vv']['slope_km2_per_m']:.2f} km2/m (R2={params['wing2_s1_vv']['r2']:.3f}, A@24.5={params['wing2_s1_vv']['area_at_24_5m_km2']:.2f})"
    )
    return params


def main() -> None:
    bpdb = load_bpdb_clean()
    rain = load_catchment_rainfall()

    # Merge daily BPDB + open catchment rainfall (2010-01-01..2026-07-31)
    daily = bpdb.merge(rain, on="date", how="left")
    daily_feat = add_causal_rolling_features(daily)

    targets, pub_manifest = load_satellite_targets()
    hyps = calibrate_s1_s2_hypsometry()

    # Join targets with causal daily features (BPDB-matched <= 2026-07-31)
    overpass = targets.merge(daily_feat, on="date", how="inner")
    overpass["bpdb_matched"] = overpass["stage_ft"].notna()

    # Save PRIVATE BPDB-linked tables (strictly gitignored!)
    daily_feat.to_csv(PROC / "private_bpdb_daily_features.csv", index=False)
    overpass.to_csv(PROC / "private_bpdb_overpass_targets.csv", index=False)

    # Save PUBLIC 100% open outputs (ZERO BPDB values!)
    pub_manifest.to_csv(PROC / "public_reconstructed_manifest.csv", index=False)
    # Public demo bundle: 2020-01-01..2026-07-31 open ERA5-Land + CHIRPS + satellite W1/W2 (no BPDB)
    pub_daily = rain[rain["date"] >= "2020-01-01"].copy()
    pub_sat = pub_manifest[
        ["date", "sensor", "crid", "is_primary", "w1_wse_m", "w2_wse_m", "w2_minus_w1_m", "step_clean", "subalong_grad_raw_cm_km", "slope_w2_raw_cm_km", "slope_corridor_raw_cm_km"]
    ].drop_duplicates("date")
    pub_demo = pub_daily.merge(pub_sat, on="date", how="left")
    pub_demo.to_csv(PROC / "public_satellite_demo_bundle.csv", index=False)

    with open(PROC / "s1_s2_hypsometry_params.json", "w", encoding="utf-8") as f:
        json.dump(hyps, f, indent=2)

    prim = overpass[overpass["is_primary"] & overpass["bpdb_matched"]]
    sens = overpass[overpass["bpdb_matched"]]
    slopes_bpdb = overpass[overpass["slope_w2_raw_cm_km"].notna() & overpass["bpdb_matched"]]
    n_swot_prim = int((prim["sensor"] == "SWOT_Raster").sum())
    n_atl_prim = int((prim["sensor"] == "ATL13_v007").sum())
    n_extra_sens = int(len(sens) - len(prim))
    print("\n=== INGESTION SUMMARY ===")
    print(f"Primary BPDB-matched targets (SWOT={n_swot_prim} + ATL13_rob={n_atl_prim}): n={len(prim)}")
    print("  By year:", prim["year"].value_counts().sort_index().to_dict())
    print(f"Sensitivity BPDB-matched targets (primary + {n_extra_sens} extra passes): n={len(sens)}")
    print(f"BPDB-matched SWOT longitudinal slope targets: n={len(slopes_bpdb)}")
    print("  By year:", slopes_bpdb["year"].value_counts().sort_index().to_dict())
    print(f"Saved private tables & public open bundles in {PROC}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Operational Retraining, Lag Replay, and Open-Meteo Historical Forecast Proxy Audit
for Kaptai Lake Paper 2 (v1.6)
==================================================================================
Reconciled 1-to-1 with scripts/02_models_and_validation.py, configs/kaptai_lake.json,
and app/vdwg_engine.py:
  - Identical non-drawdown baseline y0 (training-fold median for H_dam >= 93.5 ft PWD).
  - Identical nested inner-LOYO Ridge alpha selection (ALPHA_GRID, SEED=42, m_fit>=5).
  - Identical strict two-regime step uncertainty scale s(H) = s_lo if H < 93.5 else s_hi,
    estimated strictly from training-fold inner-LOYO out-of-fold residuals (s_hi>=0.03,
    s_lo>=s_hi, min count 4).
  - Identical canonical Kalman memory grid TAU_GRID_ORIG = [7, 10, 14, 21, 30, 45] d
    (plus extended TAU_GRID_EXT up to 120 d), tuned on chronological training-fold
    inner-LOYO residuals.
  - Identical Rolling-Forward Kalman chronological warm-start from training observations.
  - Identical ATL13 segment-count variance scaling (fallback n_seg_min = 10.0) and
    Sentinel-1/2 midpoint Wing 2 hypsometry from configs/kaptai_lake.json (clipped
    to [70.0, 170.55] km^2).
  - Reads all 5 configured rainfall points (4 upstream + Kaptai_Dam) directly from
    configs/kaptai_lake.json and tests BOTH 4-point catchment-only (9 features) and
    5-point combined upstream+dam (11 features, matching app Live Weather mode) using
    historical-forecast-api.open-meteo.com (closest archived NWP proxy; NOT "live validated").

Outputs (safe to share -- zero raw BPDB stage values exported):
  - <out_dir>/retrain_v1_6_tables.csv
  - <out_dir>/retrain_v1_6_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

SEED = 42
FT_TO_M = 0.3048
M_TO_FT = 1.0 / FT_TO_M

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "kaptai_lake.json"

ALPHA_GRID = [0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
TAU_GRID_ORIG = [7.0, 10.0, 14.0, 21.0, 30.0, 45.0]
TAU_GRID_EXT = [7.0, 10.0, 14.0, 21.0, 30.0, 45.0, 60.0, 90.0, 120.0]


def load_basin_constants(cfg_path: Path = CONFIG_PATH) -> dict:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    pts = cfg["geometry"]["catchment_rainfall_points"]
    hr = cfg["hydraulic_regime"]
    sat = cfg["satellite_assimilation"]
    hy = cfg["hypsometry_upstream_arm"]
    return {
        "thr_low_ft": float(hr["low_stage_threshold_native"]),
        "sig_ctr_ft": float(hr["low_stage_sigmoid_center_native"]),
        "sig_wid_ft": float(hr["low_stage_sigmoid_width_native"]),
        "api_decay_30d": float(hr["api_decay_30d"]),
        "api_decay_15d": float(hr["api_decay_15d"]),
        "r_swot": float(sat["r_swot_sd_m"]) ** 2,
        "r_atl13_base": float(sat["r_atl13_base_sd_m"]) ** 2,
        "s2_slope": float(hy["optical_slope_km2_per_m"]),
        "s2_intercept": float(hy["optical_intercept_km2"]),
        "s1_slope": float(hy["sar_slope_km2_per_m"]),
        "s1_intercept": float(hy["sar_intercept_km2"]),
        "area_min_km2": float(hy["valid_area_min_km2"]),
        "area_max_km2": float(hy["valid_area_max_km2"]),
        "timezone": str(cfg.get("timezone", "Asia/Dhaka")),
        "rainfall_points": pts,
    }


def pick_col(df: pd.DataFrame, candidates: List[str], required: bool = True, label: str = "") -> Optional[str]:
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    if required:
        raise ValueError(
            f"Could not find column for '{label}'. Tried {candidates}. "
            f"Available columns: {list(df.columns)}"
        )
    return None


def compute_api(values: np.ndarray, decay: float, window: int) -> np.ndarray:
    n = len(values)
    out = np.zeros(n, dtype=float)
    w = np.array([decay ** k for k in range(window)], dtype=float)[::-1]
    for i in range(n):
        start = max(0, i - window + 1)
        seg = values[start : i + 1]
        out[i] = float(np.dot(seg, w[-len(seg) :]))
    return out


# ---------------------------------------------------------------------------
# Fetch Open-Meteo Historical Forecast API (closest archived NWP proxy)
# for ALL 5 configured Kaptai points (4 upstream + Kaptai_Dam)
# ---------------------------------------------------------------------------
def _fetch_json_with_retry(url: str, max_retries: int = 4) -> dict | list:
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "kaptai-vdwg-validation/1.6"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            if attempt == max_retries - 1:
                raise
            wait_s = 3.0 * (attempt + 1)
            print(f"  [Open-Meteo retry {attempt + 1}/{max_retries}] {exc}; sleeping {wait_s:.0f}s...")
            time.sleep(wait_s)
    raise RuntimeError("Unreachable retry loop")


def fetch_openmeteo_historical_forecast(
    start_date: str,
    end_date: str,
    const: dict,
    models: Tuple[str, ...] = ("best_match", "gfs_seamless", "ecmwf_ifs025"),
    cache_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, dict]:
    """Query historical-forecast-api.open-meteo.com/v1/forecast across all configured points
    (4 upstream + 1 dam point from configs/kaptai_lake.json).

    NOTE: This is an archived short-range (Day-0) NWP forecast proxy, NOT a live validation
    of real-time api.open-meteo.com/v1/forecast multi-day lead forecasts or outages.
    """
    pts = const["rainfall_points"]
    up_names = [p["name"] for p in pts if p.get("role") == "upstream"]
    dam_names = [p["name"] for p in pts if p.get("role") == "dam"]
    if not up_names:
        up_names = [p["name"] for p in pts[:-1]] if len(pts) > 1 else [pts[0]["name"]]
    if not dam_names:
        dam_names = [pts[-1]["name"]]

    lats = ",".join(str(p["lat"]) for p in pts)
    lons = ",".join(str(p["lon"]) for p in pts)
    tz = const["timezone"].replace("/", "%2F")
    models_param = ",".join(models)

    print(
        f"[Open-Meteo Historical Forecast Proxy] Querying historical-forecast-api.open-meteo.com "
        f"({start_date}..{end_date}) for {len(pts)} points ({len(up_names)} upstream + {len(dam_names)} dam), "
        f"models={models_param}..."
    )

    cache_file = cache_dir / f"openmeteo_hist_fcst_{start_date}_{end_date}.json" if cache_dir else None
    if cache_file and cache_file.exists():
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        print(f"  Loaded cached Open-Meteo historical-forecast response from {cache_file}")
    else:
        url = (
            f"https://historical-forecast-api.open-meteo.com/v1/forecast?"
            f"latitude={lats}&longitude={lons}&start_date={start_date}&end_date={end_date}"
            f"&daily=precipitation_sum&models={models_param}&timezone={tz}"
        )
        payload = _fetch_json_with_retry(url)
        if cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(payload), encoding="utf-8")

    # Multi-coordinate Open-Meteo responses return a list of dicts aligned with pts
    records = payload if isinstance(payload, list) else [payload]
    assert len(records) == len(pts), f"Expected {len(pts)} locations, got {len(records)}"

    out_df = pd.DataFrame({"date": pd.to_datetime(records[0]["daily"]["time"]).normalize()})
    coverage_meta: dict = {
        "endpoint": "https://historical-forecast-api.open-meteo.com/v1/forecast",
        "points_queried": [p["name"] for p in pts],
        "upstream_points": up_names,
        "dam_points": dam_names,
        "models": {},
        "limitations": [
            "Archived Day-0 (0-24 h) short-range stitched NWP segments rather than multi-day (+1 to +7 d) operational forecast lead times.",
            "Open-Meteo best_match retroactively resolves to ecmwf_ifs (9 km) across 2019-2026 rather than replaying historical NWP version switches.",
            "Explicit open-data NWP archives start mid-record (gfs_seamless: 2021-03-24; icon_seamless: 2022-11-17; ecmwf_ifs025: 2024-02-04).",
            "Does not test real-time API latency, HTTP 429 rate limits, outages, or live BPDB stage reporting delays; NOT live validated.",
        ],
    }

    for mdl in models:
        key = f"precipitation_sum_{mdl}"
        pt_series = {}
        for p, rec in zip(pts, records):
            daily_d = rec["daily"]
            col_k = key if key in daily_d else "precipitation_sum"
            pt_series[p["name"]] = pd.to_numeric(daily_d[col_k], errors="coerce")
        df_m = pd.DataFrame(pt_series, index=out_df["date"])
        # Require all upstream points non-null so we NEVER silently backfill missing archive years with zeros
        up_valid = df_m[up_names].notna().all(axis=1)
        dam_valid = df_m[dam_names].notna().all(axis=1)
        cat_ser = df_m[up_names].mean(axis=1).where(up_valid).clip(lower=0.0)
        dam_ser = df_m[dam_names].mean(axis=1).where(dam_valid).clip(lower=0.0)

        out_df[f"omhf_{mdl}_cat_mm"] = cat_ser.to_numpy(dtype=float)
        out_df[f"omhf_{mdl}_dam_mm"] = dam_ser.to_numpy(dtype=float)

        valid_dates = cat_ser.dropna().index
        coverage_meta["models"][mdl] = {
            "n_total_days": int(len(cat_ser)),
            "n_valid_days": int(len(valid_dates)),
            "first_valid_date": str(valid_dates.min().date()) if len(valid_dates) else None,
            "last_valid_date": str(valid_dates.max().date()) if len(valid_dates) else None,
            "years_covered": sorted(int(y) for y in valid_dates.year.unique()) if len(valid_dates) else [],
            "nulls_after_first_valid": int(cat_ser.loc[valid_dates.min():].isna().sum()) if len(valid_dates) else int(len(cat_ser)),
        }

    return out_df, coverage_meta


# ---------------------------------------------------------------------------
# Feature engineering (strictly causal, matching 01/02/vdwg_engine)
# ---------------------------------------------------------------------------
def build_features(
    daily_df: pd.DataFrame,
    const: dict,
    rain_col: Optional[str],
    rain_lag_days: int = 0,
    prefix: str = "r",
    dam_rain_col: Optional[str] = None,
) -> pd.DataFrame:
    df = daily_df.copy().sort_values("date").reset_index(drop=True)
    thr_low = const["thr_low_ft"]
    sig_ctr = const["sig_ctr_ft"]
    sig_wid = const["sig_wid_ft"]
    dec15 = const["api_decay_15d"]
    dec30 = const["api_decay_30d"]

    s = pd.to_numeric(df["stage_ft"], errors="coerce")
    if s.isna().any():
        s = s.ffill(limit=3)
    df["stage_ft"] = s

    doy = df["date"].dt.day_of_year.astype(float)
    df["sin1"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["cos1"] = np.cos(2.0 * np.pi * doy / 365.25)

    hinge = np.maximum(0.0, thr_low - s)
    df["hinge_93_5"] = hinge
    df["log_hinge_93_5"] = np.log1p(hinge)
    df["low_stage_sig"] = 1.0 / (1.0 + np.exp((s - sig_ctr) / sig_wid))
    df["dH_15d_ft"] = (s - s.shift(15)).fillna(s - s.iloc[0])
    df["dd_days_15d"] = (s < thr_low).astype(float).rolling(15, min_periods=1).sum()
    df["dd_days_30d"] = (s < thr_low).astype(float).rolling(30, min_periods=1).sum()

    def _add_rain_block(col_name: str, pfx: str, lag_d: int) -> None:
        r_num = pd.to_numeric(df[col_name], errors="coerce")
        # Track strict 30-day non-null availability BEFORE filling nulls so pre-archive dates are excluded cleanly
        r_valid = r_num.notna().astype(float)
        if lag_d > 0:
            r_valid = r_valid.shift(lag_d).fillna(0.0)
        df[f"{pfx}_valid_30d"] = (r_valid.rolling(30, min_periods=30).sum() == 30.0)

        r_raw = r_num.fillna(0.0).clip(lower=0.0)
        r_ser = r_raw.shift(lag_d).fillna(0.0) if lag_d > 0 else r_raw
        arr = r_ser.to_numpy(dtype=float)
        api15 = compute_api(arr, dec15, 15)
        api30 = compute_api(arr, dec30, 30)
        df[f"{pfx}_log_api_15d"] = np.log1p(api15)
        df[f"{pfx}_log_api_30d"] = np.log1p(api30)
        df[f"{pfx}_loghinge_x_logapi30"] = df["log_hinge_93_5"] * df[f"{pfx}_log_api_30d"]
        df[f"{pfx}_sig_x_logapi30"] = df["low_stage_sig"] * df[f"{pfx}_log_api_30d"]
        df[f"{pfx}_hinge_x_logapi30"] = df["hinge_93_5"] * df[f"{pfx}_log_api_30d"]
        df[f"{pfx}_loghinge_x_logapi15"] = df["log_hinge_93_5"] * df[f"{pfx}_log_api_15d"]
        df[f"{pfx}_sig_x_logapi15"] = df["low_stage_sig"] * df[f"{pfx}_log_api_15d"]

    if rain_col is not None and rain_col in df.columns:
        _add_rain_block(rain_col, prefix, rain_lag_days)
    if dam_rain_col is not None and dam_rain_col in df.columns:
        _add_rain_block(dam_rain_col, "dam", rain_lag_days)

    return df


# ---------------------------------------------------------------------------
# Nested Ridge + Strict Two-Regime Step Scale + Causal Delay-Aware Kalman
# (Matches scripts/02_models_and_validation.py identically)
# ---------------------------------------------------------------------------
def select_ridge_alpha_inner_loyo(X_tr: np.ndarray, y_tr: np.ndarray, yrs_tr: np.ndarray) -> float:
    uniq_yrs = np.unique(yrs_tr)
    if len(uniq_yrs) < 2:
        return 10.0
    best_alpha, best_mse = ALPHA_GRID[0], float("inf")
    for alpha in ALPHA_GRID:
        errs = []
        for vy in uniq_yrs:
            m_va = yrs_tr == vy
            m_tr = ~m_va
            if m_tr.sum() < 5:
                continue
            sc = StandardScaler().fit(X_tr[m_tr])
            mdl = Ridge(alpha=alpha, random_state=SEED).fit(sc.transform(X_tr[m_tr]), y_tr[m_tr])
            pred = mdl.predict(sc.transform(X_tr[m_va]))
            errs.extend((y_tr[m_va] - pred) ** 2)
        mse = float(np.mean(errs)) if errs else float("inf")
        if mse < best_mse:
            best_mse = mse
            best_alpha = alpha
    return best_alpha


def fit_ridge_with_inner_oof(
    X_tr: np.ndarray, y_tr: np.ndarray, yrs_tr: np.ndarray
) -> Tuple[StandardScaler, Ridge, float, np.ndarray]:
    best_alpha = select_ridge_alpha_inner_loyo(X_tr, y_tr, yrs_tr)
    sc_full = StandardScaler().fit(X_tr)
    mdl_full = Ridge(alpha=best_alpha, random_state=SEED).fit(sc_full.transform(X_tr), y_tr)

    uniq_yrs = np.unique(yrs_tr)
    inner_oof = np.full_like(y_tr, np.nan, dtype=float)
    for vy in uniq_yrs:
        m_va = yrs_tr == vy
        m_tr = ~m_va
        if m_tr.sum() >= 5:
            sc_i = StandardScaler().fit(X_tr[m_tr])
            mdl_i = Ridge(alpha=best_alpha, random_state=SEED).fit(sc_i.transform(X_tr[m_tr]), y_tr[m_tr])
            inner_oof[m_va] = mdl_i.predict(sc_i.transform(X_tr[m_va]))
    if np.isnan(inner_oof).any():
        in_sample = mdl_full.predict(sc_full.transform(X_tr))
        inner_oof = np.where(np.isnan(inner_oof), in_sample, inner_oof)
    return sc_full, mdl_full, best_alpha, inner_oof


def estimate_sigma_prior_step(
    y_tr: np.ndarray, inner_oof: np.ndarray, stage_tr: np.ndarray, thr_low_ft: float
) -> Tuple[float, float]:
    """Strict two-regime step uncertainty scale estimated from inner-LOYO OOF residuals (matches 02)."""
    hi = stage_tr >= thr_low_ft
    lo = ~hi
    s_hi = float(np.sqrt(np.mean((y_tr[hi] - inner_oof[hi]) ** 2))) if hi.sum() >= 4 else float(np.std(y_tr - inner_oof))
    s_lo = float(np.sqrt(np.mean((y_tr[lo] - inner_oof[lo]) ** 2))) if lo.sum() >= 4 else s_hi
    s_hi = max(s_hi, 0.03)
    s_lo = max(s_lo, s_hi)
    return s_hi, s_lo


def eval_sigma_prior_step(stage_ft: np.ndarray, s_hi: float, s_lo: float, thr_low_ft: float) -> np.ndarray:
    return np.where(stage_ft < thr_low_ft, s_lo, s_hi)


def sensor_obs_var(sensor: str, n_seg_min: float, const: dict) -> float:
    if "SWOT" in str(sensor).upper():
        return const["r_swot"]
    nseg = float(n_seg_min) if pd.notna(n_seg_min) else 10.0
    return const["r_atl13_base"] * max(1.0, 30.0 / max(nseg, 5.0))


def run_kalman_chronological(
    df_ord: pd.DataFrame,
    y_prior: np.ndarray,
    sig_prior: np.ndarray,
    tau_b: float,
    const: dict,
    d_swot: int = 0,
    d_atl13: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly causal chronological Kalman replay with sensor-specific delivery latency.
    At d_swot=0, d_atl13=0, matches scripts/02_models_and_validation.py identically.
    """
    n = len(df_ord)
    y_post = np.zeros(n, dtype=float)
    sd_post = np.zeros(n, dtype=float)
    obs_hist = []

    for i in range(n):
        row = df_ord.iloc[i]
        dt = pd.Timestamp(row["date"])
        avail = [o for o in obs_hist if o["avail_dt"] <= dt]

        b, P, prev_dt = 0.0, None, None
        for o in avail:
            odt, q_v = o["obs_dt"], o["q_var"]
            if prev_dt is None:
                b_p, P_p = 0.0, q_v
            else:
                phi = math.exp(-max(0.0, float((odt - prev_dt).days)) / tau_b)
                b_p = phi * b
                P_p = (phi ** 2) * P + q_v * (1.0 - phi ** 2)
            K = P_p / (P_p + o["R_s"])
            b = b_p + K * (o["y_true"] - (o["y_prior"] + b_p))
            P = (1.0 - K) * P_p
            prev_dt = odt

        q_now = float(sig_prior[i] ** 2)
        if prev_dt is None:
            b_now = 0.0
            P_now = q_now
        else:
            phi = math.exp(-max(0.0, float((dt - prev_dt).days)) / tau_b)
            b_now = phi * b
            P_now = (phi ** 2) * P + q_now * (1.0 - phi ** 2)

        y_post[i] = float(y_prior[i]) + b_now
        sd_post[i] = math.sqrt(max(1e-6, P_now))

        is_swot = "SWOT" in str(row["sensor"]).upper()
        nseg = row["n_seg_min"] if "n_seg_min" in df_ord.columns else np.nan
        obs_hist.append(
            {
                "obs_dt": dt,
                "avail_dt": dt + pd.Timedelta(days=d_swot if is_swot else d_atl13),
                "y_true": float(row["y_true"]),
                "y_prior": float(y_prior[i]),
                "R_s": sensor_obs_var(row["sensor"], nseg, const),
                "q_var": q_now,
            }
        )

    return y_post, sd_post


def select_nested_tau_chronological(
    df_tr: pd.DataFrame,
    inner_oof: np.ndarray,
    s_hi: float,
    s_lo: float,
    tau_grid: List[float],
    const: dict,
    d_swot: int = 0,
    d_atl13: int = 0,
) -> float:
    """Tune tau_b strictly on chronological training-fold inner-LOYO OOF series (matches 02)."""
    ord_idx = np.argsort(df_tr["date"].to_numpy())
    sub = df_tr.iloc[ord_idx].reset_index(drop=True)
    pr = inner_oof[ord_idx]
    sig_vec = eval_sigma_prior_step(sub["stage_ft"].to_numpy(dtype=float), s_hi, s_lo, const["thr_low_ft"])
    y_obs = sub["y_true"].to_numpy(dtype=float)

    best_tau, best_rmse = 14.0, float("inf")
    for tb in tau_grid:
        yp, _ = run_kalman_chronological(sub, pr, sig_vec, tb, const, d_swot=d_swot, d_atl13=d_atl13)
        rmse = float(np.sqrt(np.mean((y_obs - yp) ** 2)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_tau = tb
    return best_tau


# ---------------------------------------------------------------------------
# Metrics: RMSE, R2, Drawdown RMSE, Watch/Advisory Skill, S1/S2 Storage MAE
# ---------------------------------------------------------------------------
def compute_metrics(
    df_eval: pd.DataFrame,
    y_pred: np.ndarray,
    y0_fold: np.ndarray,
    label: str,
    cv_mode: str,
    const: dict,
) -> dict:
    y_true = df_eval["y_true"].to_numpy(dtype=float)
    stage_ft = df_eval["stage_ft"].to_numpy(dtype=float)
    lo = stage_ft < const["thr_low_ft"]

    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    rmse_dd = float(np.sqrt(np.mean(err[lo] ** 2))) if lo.any() else float("nan")

    obs_exc_ft = (y_true - y0_fold) * M_TO_FT
    pred_exc_ft = (y_pred - y0_fold) * M_TO_FT

    def tier_stats(thr_ft: float) -> Tuple[int, int, int, float, float]:
        pos = obs_exc_ft >= thr_ft
        pred_pos = pred_exc_ft >= thr_ft
        tp = int((pos & pred_pos).sum())
        fp = int((~pos & pred_pos).sum())
        n_pos = int(pos.sum())
        pod = tp / n_pos if n_pos > 0 else float("nan")
        far = fp / (tp + fp) if (tp + fp) > 0 else 0.0
        return tp, n_pos, fp, pod, far

    w_tp, w_n, w_fp, w_pod, w_far = tier_stats(1.0)
    a_tp, a_n, a_fp, a_pod, a_far = tier_stats(2.0)

    # Audited Sentinel-1/2 midpoint Wing 2 hypsometry (matches 02_models_and_validation.py)
    if "w2_wse_m" in df_eval.columns and df_eval["w2_wse_m"].notna().all():
        h_w2 = df_eval["w2_wse_m"].to_numpy(dtype=float)
        a_s2 = np.clip(const["s2_slope"] * h_w2 + const["s2_intercept"], const["area_min_km2"], const["area_max_km2"])
        a_s1 = np.clip(const["s1_slope"] * h_w2 + const["s1_intercept"], const["area_min_km2"], const["area_max_km2"])
        area_km2 = 0.5 * (a_s2 + a_s1)
    elif "w2_area_km2" in df_eval.columns and df_eval["w2_area_km2"].notna().any():
        area_km2 = df_eval["w2_area_km2"].fillna(115.0).to_numpy(dtype=float)
    else:
        area_km2 = np.full(len(df_eval), 115.0, dtype=float)

    stor_err_mcm = np.abs(err) * area_km2
    stor_mae_dd = float(np.mean(stor_err_mcm[lo])) if lo.any() else float("nan")

    return {
        "model": label,
        "cv_mode": cv_mode,
        "n": int(len(df_eval)),
        "rmse_m": round(rmse, 4),
        "rmse_ft": round(rmse * M_TO_FT, 3),
        "mae_m": round(mae, 4),
        "bias_m": round(bias, 4),
        "r2": round(r2, 4),
        "rmse_dd_m": round(rmse_dd, 4),
        "rmse_dd_ft": round(rmse_dd * M_TO_FT, 3),
        "watch_hits": f"{w_tp}/{w_n}",
        "watch_fp": w_fp,
        "watch_far_pct": round(100.0 * w_far, 1),
        "adv_hits": f"{a_tp}/{a_n}",
        "adv_fp": a_fp,
        "adv_far_pct": round(100.0 * a_far, 1),
        "stor_mae_dd_mcm": round(stor_mae_dd, 2),
    }


# ---------------------------------------------------------------------------
# Cross-Validation Driver (LOYO & Rolling-Forward, matching 02 identically)
# ---------------------------------------------------------------------------
def evaluate_spec(
    obs_feat: pd.DataFrame,
    feat_cols: List[str],
    label: str,
    const: dict,
    cv_mode: str = "loyo",
    run_kalman: bool = False,
    tau_grid: Optional[List[float]] = None,
    d_swot: int = 0,
    d_atl13: int = 0,
    rolling_test_years: Tuple[int, ...] = (2024, 2025, 2026),
) -> Tuple[dict, Dict[int, float]]:
    df = obs_feat.sort_values("date").reset_index(drop=True)
    years = sorted(df["year"].unique())
    if cv_mode == "loyo":
        test_years = years
    elif cv_mode == "rolling":
        test_years = [y for y in rolling_test_years if (df["year"] == y).sum() > 0]
    else:
        raise ValueError(f"Unknown cv_mode: {cv_mode}")

    eval_rows = []
    preds = []
    y0s = []
    selected_taus: Dict[int, float] = {}

    for ty in test_years:
        tr = df[df["year"] != ty].reset_index(drop=True) if cv_mode == "loyo" else df[df["year"] < ty].reset_index(drop=True)
        te = df[df["year"] == ty].reset_index(drop=True)
        if len(te) == 0 or len(tr) < 5:
            continue

        st_tr = tr["stage_ft"].to_numpy(dtype=float)
        st_te = te["stage_ft"].to_numpy(dtype=float)
        y_tr = tr["y_true"].to_numpy(dtype=float)

        # Fold-wise non-drawdown median baseline y0 (matches 02 line 534)
        hi_tr = st_tr >= const["thr_low_ft"]
        y0 = float(np.median(y_tr[hi_tr])) if hi_tr.sum() >= 3 else float(np.median(y_tr))

        X_tr = tr[feat_cols].to_numpy(dtype=float)
        X_te = te[feat_cols].to_numpy(dtype=float)

        sc, mdl, _, inner_oof = fit_ridge_with_inner_oof(X_tr, y_tr, tr["year"].to_numpy())
        y_prior_te = mdl.predict(sc.transform(X_te))

        if run_kalman:
            s_hi, s_lo = estimate_sigma_prior_step(y_tr, inner_oof, st_tr, const["thr_low_ft"])
            grid = tau_grid or TAU_GRID_ORIG
            tb = select_nested_tau_chronological(tr, inner_oof, s_hi, s_lo, grid, const, d_swot=d_swot, d_atl13=d_atl13)
            selected_taus[int(ty)] = float(tb)

            if cv_mode == "rolling":
                tr_ord = tr.sort_values("date").reset_index(drop=True)
                te_ord = te.sort_values("date").reset_index(drop=True)
                comb = pd.concat([tr_ord, te_ord], ignore_index=True)
                pr_tr = inner_oof[np.argsort(tr["date"].to_numpy())]
                pr_all = np.concatenate([pr_tr, y_prior_te])
                sig_all = eval_sigma_prior_step(comb["stage_ft"].to_numpy(dtype=float), s_hi, s_lo, const["thr_low_ft"])
                yp_all, _ = run_kalman_chronological(comb, pr_all, sig_all, tb, const, d_swot=d_swot, d_atl13=d_atl13)
                y_pred_te = yp_all[-len(te_ord) :]
            else:
                sig_te = eval_sigma_prior_step(st_te, s_hi, s_lo, const["thr_low_ft"])
                y_pred_te, _ = run_kalman_chronological(te, y_prior_te, sig_te, tb, const, d_swot=d_swot, d_atl13=d_atl13)
        else:
            y_pred_te = y_prior_te

        eval_rows.append(te)
        preds.append(y_pred_te)
        y0s.append(np.full(len(te), y0, dtype=float))

    df_eval = pd.concat(eval_rows, ignore_index=True)
    y_pred_all = np.concatenate(preds)
    y0_all = np.concatenate(y0s)
    metrics = compute_metrics(df_eval, y_pred_all, y0_all, label, cv_mode, const)
    return metrics, selected_taus


def evaluate_transfer_spec(
    obs_train: pd.DataFrame,
    feat_tr: List[str],
    obs_test: pd.DataFrame,
    feat_te: List[str],
    label: str,
    const: dict,
    cv_mode: str = "loyo",
    run_kalman: bool = False,
    tau_grid: Optional[List[float]] = None,
    d_swot: int = 0,
    d_atl13: int = 0,
    rolling_test_years: Tuple[int, ...] = (2024, 2025, 2026),
) -> Tuple[dict, Dict[int, float]]:
    """Domain-shift transfer test reproducing exact live app behavior:
    fit fold-wise Ridge weights, scaler, step uncertainty scale, conformal quantiles,
    and nested Kalman tau_b on training rainfall (e.g., ERA5-Land/CHIRPS + BPDB dam),
    then predict on test rainfall (e.g., Open-Meteo historical-forecast-api) at the app's points.
    """
    df_tr_all = obs_train.sort_values("date").reset_index(drop=True)
    df_te_all = obs_test.sort_values("date").reset_index(drop=True)
    years = sorted(df_te_all["year"].unique())
    if cv_mode == "loyo":
        test_years = years
    elif cv_mode == "rolling":
        test_years = [y for y in rolling_test_years if (df_te_all["year"] == y).sum() > 0]
    else:
        raise ValueError(f"Unknown cv_mode: {cv_mode}")

    eval_rows, preds, sds, y0s, q90s, q95s = [], [], [], [], [], []
    selected_taus: Dict[int, float] = {}

    for ty in test_years:
        tr = df_tr_all[df_tr_all["year"] != ty].reset_index(drop=True) if cv_mode == "loyo" else df_tr_all[df_tr_all["year"] < ty].reset_index(drop=True)
        te = df_te_all[df_te_all["year"] == ty].reset_index(drop=True)
        if len(te) == 0 or len(tr) < 5:
            continue

        st_tr = tr["stage_ft"].to_numpy(dtype=float)
        st_te = te["stage_ft"].to_numpy(dtype=float)
        y_tr = tr["y_true"].to_numpy(dtype=float)
        hi_tr = st_tr >= const["thr_low_ft"]
        y0 = float(np.median(y_tr[hi_tr])) if hi_tr.sum() >= 3 else float(np.median(y_tr))

        X_tr = tr[feat_tr].to_numpy(dtype=float)
        X_te = te[feat_te].to_numpy(dtype=float)
        sc, mdl, _, inner_oof = fit_ridge_with_inner_oof(X_tr, y_tr, tr["year"].to_numpy())
        y_prior_te = mdl.predict(sc.transform(X_te))

        s_hi, s_lo = estimate_sigma_prior_step(y_tr, inner_oof, st_tr, const["thr_low_ft"])
        sig_tr = eval_sigma_prior_step(st_tr, s_hi, s_lo, const["thr_low_ft"])
        sig_te = eval_sigma_prior_step(st_te, s_hi, s_lo, const["thr_low_ft"])

        if run_kalman:
            grid = tau_grid or TAU_GRID_ORIG
            tb = select_nested_tau_chronological(tr, inner_oof, s_hi, s_lo, grid, const, d_swot=d_swot, d_atl13=d_atl13)
            selected_taus[int(ty)] = float(tb)
            yk_tr, sdk_tr = run_kalman_chronological(tr, inner_oof, sig_tr, tb, const, d_swot=d_swot, d_atl13=d_atl13)
            scores_tr = np.abs(y_tr - yk_tr) / np.maximum(sdk_tr, 1e-6)
            q90 = float(np.quantile(scores_tr, 0.90))
            q95 = float(np.quantile(scores_tr, 0.95))

            if cv_mode == "rolling":
                comb = pd.concat([tr[["date", "sensor", "y_true", "n_seg_min", "stage_ft"]], te[["date", "sensor", "y_true", "n_seg_min", "stage_ft"]]], ignore_index=True)
                pr_all = np.concatenate([inner_oof, y_prior_te])
                sig_all = np.concatenate([sig_tr, sig_te])
                yp_all, sd_all = run_kalman_chronological(comb, pr_all, sig_all, tb, const, d_swot=d_swot, d_atl13=d_atl13)
                y_pred_te = yp_all[-len(te) :]
                sd_pred_te = sd_all[-len(te) :]
            else:
                y_pred_te, sd_pred_te = run_kalman_chronological(te, y_prior_te, sig_te, tb, const, d_swot=d_swot, d_atl13=d_atl13)
        else:
            scores_tr = np.abs(y_tr - inner_oof) / np.maximum(sig_tr, 1e-6)
            q90 = float(np.quantile(scores_tr, 0.90))
            q95 = float(np.quantile(scores_tr, 0.95))
            y_pred_te = y_prior_te
            sd_pred_te = sig_te

        eval_rows.append(te)
        preds.append(y_pred_te)
        sds.append(sd_pred_te)
        y0s.append(np.full(len(te), y0, dtype=float))
        q90s.append(np.full(len(te), q90, dtype=float))
        q95s.append(np.full(len(te), q95, dtype=float))

    df_eval = pd.concat(eval_rows, ignore_index=True)
    y_pred_all = np.concatenate(preds)
    sd_all = np.concatenate(sds)
    y0_all = np.concatenate(y0s)
    q90_all = np.concatenate(q90s)
    q95_all = np.concatenate(q95s)
    metrics = compute_metrics(df_eval, y_pred_all, y0_all, label, cv_mode, const)
    y_t = df_eval["y_true"].to_numpy(dtype=float)
    metrics["cov90_pct"] = round(float(np.mean(np.abs(y_t - y_pred_all) <= q90_all * sd_all)) * 100.0, 1)
    metrics["cov95_pct"] = round(float(np.mean(np.abs(y_t - y_pred_all) <= q95_all * sd_all)) * 100.0, 1)
    metrics["width90_ft"] = round(float(np.mean(2.0 * q90_all * sd_all)) * M_TO_FT, 2)
    return metrics, selected_taus


def main() -> None:
    ap = argparse.ArgumentParser(description="Kaptai Paper 2 v1.6 Operational Retraining & Ablation")
    ap.add_argument("--daily-csv", required=True, help="Daily BPDB stage + rainfall CSV (2010-2026 or 2019-2026)")
    ap.add_argument("--obs-csv", required=True, help="Primary SWOT/ATL13 Wing 2 minus Wing 1 observation CSV")
    ap.add_argument("--out-dir", default="results/retrain_v1_6", help="Output directory for summary tables")
    ap.add_argument(
        "--fetch-openmeteo",
        action="store_true",
        help="Query historical-forecast-api.open-meteo.com across all 5 configured Kaptai points as archived NWP proxy",
    )
    ap.add_argument("--openmeteo-cache-dir", default=None, help="Optional cache directory for Open-Meteo JSON payloads")
    args = ap.parse_args()

    const = load_basin_constants(CONFIG_PATH)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    daily = pd.read_csv(args.daily_csv)
    obs = pd.read_csv(args.obs_csv)

    # Filter primary BPDB-matched subset if full all-pass file is passed
    if "is_primary" in obs.columns:
        obs = obs[obs["is_primary"].astype(bool)].copy()
    if "bpdb_matched" in obs.columns:
        obs = obs[obs["bpdb_matched"].astype(bool)].copy()

    d_date = pick_col(daily, ["date", "Date", "datetime", "day"], label="daily date")
    d_stage = pick_col(daily, ["stage_ft", "dam_stage_ft", "bpdb_stage_ft", "wl_ft", "level_ft", "stage"], label="daily stage_ft")
    d_era5 = pick_col(daily, ["era5_rain_mm", "era5_basin_mm", "era5_catchment_mm", "catchment_era5_mm", "era5_mm", "catchment_rain_mm"], label="daily ERA5 catchment rain")
    d_ens = pick_col(daily, ["ens_rain_mm", "catchment_ens_mm", "ens_mm"], required=False, label="daily ensemble rain")
    d_chirps = pick_col(daily, ["chirps_rain_mm", "chirps_basin_mm", "chirps_catchment_mm", "chirps_mm"], required=False, label="daily CHIRPS rain")
    d_bpdb_rain = pick_col(daily, ["bpdb_rain_mm", "dam_rain_mm"], required=False, label="daily BPDB dam rain")

    o_date = pick_col(obs, ["date", "Date", "pass_date"], label="obs date")
    o_y = pick_col(obs, ["y_true", "w2_minus_w1_m", "head_m", "dh_m", "delta_h_m"], label="obs Wing2-Wing1 head (m)")
    o_sens = pick_col(obs, ["sensor", "mission", "source"], label="obs sensor")

    daily = daily.rename(columns={d_date: "date", d_stage: "stage_ft", d_era5: "era5_rain_mm"})
    daily["date"] = pd.to_datetime(daily["date"]).dt.normalize()
    daily_keep = ["date", "stage_ft", "era5_rain_mm"]
    if d_ens:
        daily = daily.rename(columns={d_ens: "ens_rain_mm"})
        daily_keep.append("ens_rain_mm")
    elif d_chirps:
        daily["ens_rain_mm"] = 0.5 * (
            pd.to_numeric(daily["era5_rain_mm"], errors="coerce").fillna(0.0)
            + pd.to_numeric(daily[d_chirps], errors="coerce").fillna(0.0)
        )
        daily_keep.append("ens_rain_mm")
    if d_bpdb_rain:
        daily = daily.rename(columns={d_bpdb_rain: "bpdb_rain_mm"})
        daily_keep.append("bpdb_rain_mm")
    daily = daily[daily_keep].copy()

    obs = obs.rename(columns={o_date: "date", o_y: "y_true", o_sens: "sensor"})
    obs["date"] = pd.to_datetime(obs["date"]).dt.normalize()
    obs["year"] = obs["date"].dt.year
    obs_keep = ["date", "y_true", "sensor", "year"]
    for opt_c in ("n_seg_min", "w2_wse_m", "w2_area_km2"):
        if opt_c in obs.columns:
            obs_keep.append(opt_c)
    obs = obs[obs_keep].sort_values("date").reset_index(drop=True)

    openmeteo_meta: Optional[dict] = None
    if args.fetch_openmeteo:
        s_dt = max(daily["date"].min(), pd.Timestamp("2019-01-01")).strftime("%Y-%m-%d")
        e_dt = daily["date"].max().strftime("%Y-%m-%d")
        c_dir = Path(args.openmeteo_cache_dir) if args.openmeteo_cache_dir else None
        df_om, openmeteo_meta = fetch_openmeteo_historical_forecast(s_dt, e_dt, const, cache_dir=c_dir)
        daily = daily.merge(df_om, on="date", how="left")

    results: List[dict] = []
    tau_logs: Dict[str, Dict[int, float]] = {}

    def run_experiment(
        name: str,
        rain_col: Optional[str],
        rain_lag: int,
        feat_cols: List[str],
        kalman_configs: List[Tuple[str, List[float], int, int]],
        dam_rain_col: Optional[str] = None,
        require_valid_30d: bool = False,
        cv_modes: Tuple[str, ...] = ("loyo", "rolling"),
        rolling_years: Tuple[int, ...] = (2024, 2025, 2026),
    ) -> None:
        feat_daily = build_features(
            daily, const, rain_col=rain_col, rain_lag_days=rain_lag, prefix="r", dam_rain_col=dam_rain_col
        )
        obs_m = obs.merge(feat_daily, on="date", how="inner")
        if require_valid_30d and rain_col is not None:
            mask = obs_m["r_valid_30d"].astype(bool)
            if dam_rain_col is not None:
                mask = mask & obs_m["dam_valid_30d"].astype(bool)
            obs_m = obs_m[mask].reset_index(drop=True)

        for cv in cv_modes:
            m_prior, _ = evaluate_spec(
                obs_m, feat_cols, name, const, cv_mode=cv, run_kalman=False, rolling_test_years=rolling_years
            )
            results.append(m_prior)
            for k_tag, t_grid, d_sw, d_at in kalman_configs:
                k_name = f"{name}_{k_tag}"
                m_k, taus = evaluate_spec(
                    obs_m,
                    feat_cols,
                    k_name,
                    const,
                    cv_mode=cv,
                    run_kalman=True,
                    tau_grid=t_grid,
                    d_swot=d_sw,
                    d_atl13=d_at,
                    rolling_test_years=rolling_years,
                )
                results.append(m_k)
                tau_logs[f"{k_name}__{cv}"] = taus

    # 1. Stage-Only Ablation (zero rainfall)
    stage_only_feats = ["log_hinge_93_5", "low_stage_sig", "dd_days_30d", "dH_15d_ft", "sin1", "cos1"]
    run_experiment(
        "M1b_StageOnly",
        rain_col=None,
        rain_lag=0,
        feat_cols=stage_only_feats,
        kalman_configs=[
            ("Kalman_0_0d", TAU_GRID_ORIG, 0, 0),
            ("Kalman_3_45d", TAU_GRID_ORIG, 3, 45),
        ],
    )

    # 2. Operational ERA5-Land (0d, 6d official CDS lag, 10d conservative lag)
    rain_30d_feats = [
        "log_hinge_93_5", "low_stage_sig", "dd_days_30d", "dH_15d_ft",
        "r_log_api_30d", "r_loghinge_x_logapi30", "r_sig_x_logapi30",
        "sin1", "cos1",
    ]
    combined_5pt_30d_feats = [
        "log_hinge_93_5", "low_stage_sig", "dd_days_30d", "dH_15d_ft",
        "dam_log_api_30d", "r_log_api_30d",
        "dam_loghinge_x_logapi30", "r_loghinge_x_logapi30", "r_sig_x_logapi30",
        "sin1", "cos1",
    ]

    for rlag in [0, 6, 10]:
        k_cfgs = [
            ("Kalman_orig_0_0d", TAU_GRID_ORIG, 0, 0),
            ("Kalman_orig_3_45d", TAU_GRID_ORIG, 3, 45),
            ("Kalman_orig_10_45d", TAU_GRID_ORIG, 10, 45),
            ("Kalman_extTau_0_0d", TAU_GRID_EXT, 0, 0),
            ("Kalman_extTau_3_45d", TAU_GRID_EXT, 3, 45),
        ]
        run_experiment(f"M2b_ERA5_30d_rlag{rlag}d", "era5_rain_mm", rlag, rain_30d_feats, k_cfgs)

    # 3. Linear vs. Concave Stage-Hinge Ablation
    linear_30d_feats = [
        "hinge_93_5", "dd_days_30d", "dH_15d_ft",
        "r_log_api_30d", "r_hinge_x_logapi30",
        "sin1", "cos1",
    ]
    run_experiment("M2b_ERA5_30d_LinearHinge", "era5_rain_mm", 0, linear_30d_feats, [])

    if "ens_rain_mm" in daily.columns:
        run_experiment("M2d_Ens_30d_LinearHinge", "ens_rain_mm", 0, linear_30d_feats, [])
        run_experiment(
            "M2d_Ens_30d_Concave",
            "ens_rain_mm",
            0,
            rain_30d_feats,
            [
                ("Kalman_orig_0_0d", TAU_GRID_ORIG, 0, 0),
                ("Kalman_orig_3_45d", TAU_GRID_ORIG, 3, 45),
                ("Kalman_extTau_0_0d", TAU_GRID_EXT, 0, 0),
                ("Kalman_extTau_3_45d", TAU_GRID_EXT, 3, 45),
            ],
        )

    # 4. Archived NWP Forecast Proxy Audit via historical-forecast-api.open-meteo.com
    #    (ALL 5 configured points: 4 upstream + Kaptai_Dam; NOT "live validated")
    if "omhf_best_match_cat_mm" in daily.columns:
        # 4a. best_match (ecmwf_ifs 9 km, 2019-2026 full coverage) — 4-pt catchment & 5-pt combined
        run_experiment(
            "M2_OpenMeteoHistFcst_IFS_4ptCatch_30d",
            "omhf_best_match_cat_mm",
            0,
            rain_30d_feats,
            [
                ("Kalman_orig_0_0d", TAU_GRID_ORIG, 0, 0),
                ("Kalman_orig_3_45d", TAU_GRID_ORIG, 3, 45),
                ("Kalman_extTau_0_0d", TAU_GRID_EXT, 0, 0),
                ("Kalman_extTau_3_45d", TAU_GRID_EXT, 3, 45),
            ],
            require_valid_30d=True,
        )
        run_experiment(
            "M2e_OpenMeteoHistFcst_IFS_5ptCombined_30d",
            "omhf_best_match_cat_mm",
            0,
            combined_5pt_30d_feats,
            [
                ("Kalman_orig_0_0d", TAU_GRID_ORIG, 0, 0),
                ("Kalman_orig_3_45d", TAU_GRID_ORIG, 3, 45),
            ],
            dam_rain_col="omhf_best_match_dam_mm",
            require_valid_30d=True,
        )

        # 4b. gfs_seamless (archived NOAA GFS forecasts, 2021-03-24..2026-07-31 -> 2022-2026 LOYO, 2024-2026 Rolling)
        run_experiment(
            "M2_OpenMeteoHistFcst_GFS_4ptCatch_30d_2022_2026",
            "omhf_gfs_seamless_cat_mm",
            0,
            rain_30d_feats,
            [
                ("Kalman_orig_0_0d", TAU_GRID_ORIG, 0, 0),
                ("Kalman_orig_3_45d", TAU_GRID_ORIG, 3, 45),
            ],
            require_valid_30d=True,
        )
        run_experiment(
            "M2e_OpenMeteoHistFcst_GFS_5ptCombined_30d_2022_2026",
            "omhf_gfs_seamless_cat_mm",
            0,
            combined_5pt_30d_feats,
            [
                ("Kalman_orig_0_0d", TAU_GRID_ORIG, 0, 0),
                ("Kalman_orig_3_45d", TAU_GRID_ORIG, 3, 45),
            ],
            dam_rain_col="omhf_gfs_seamless_dam_mm",
            require_valid_30d=True,
        )

        # 4c. Matched-date ERA5-Land benchmark strictly on the 2022-2026 GFS-covered subset for apples-to-apples comparison
        obs_gfs_mask_daily = build_features(daily, const, rain_col="omhf_gfs_seamless_cat_mm", rain_lag_days=0, prefix="gfs")
        gfs_dates = set(obs_gfs_mask_daily.loc[obs_gfs_mask_daily["gfs_valid_30d"].astype(bool), "date"])
        obs_sub64 = obs[obs["date"].isin(gfs_dates)].reset_index(drop=True)
        feat_era5 = build_features(daily, const, rain_col="era5_rain_mm", rain_lag_days=0, prefix="r")
        obs_era5_64 = obs_sub64.merge(feat_era5, on="date", how="inner")
        for cv in ("loyo", "rolling"):
            m_e, _ = evaluate_spec(obs_era5_64, rain_30d_feats, "M2b_ERA5_30d_MatchedGFS_2022_2026", const, cv_mode=cv, run_kalman=False)
            results.append(m_e)
            m_ek, t_ek = evaluate_spec(
                obs_era5_64, rain_30d_feats, "M2b_ERA5_30d_MatchedGFS_2022_2026_Kalman_orig_0_0d", const,
                cv_mode=cv, run_kalman=True, tau_grid=TAU_GRID_ORIG, d_swot=0, d_atl13=0,
            )
            results.append(m_ek)
            tau_logs[f"M2b_ERA5_30d_MatchedGFS_2022_2026_Kalman_orig_0_0d__{cv}"] = t_ek

        # 4d. ecmwf_ifs025 (0.25 deg archived open-data IFS, 2024-02-04..2026-07-31 -> covered SWOT era 2024-2026 LOYO only;
        #     insufficient pre-2024 history for 2024 rolling fold, so run LOYO across 2024-2026 + Rolling on 2025-2026)
        run_experiment(
            "M2_OpenMeteoHistFcst_IFS025_4ptCatch_30d_2024_2026",
            "omhf_ecmwf_ifs025_cat_mm",
            0,
            rain_30d_feats,
            [
                ("Kalman_orig_0_0d", TAU_GRID_ORIG, 0, 0),
                ("Kalman_orig_3_45d", TAU_GRID_ORIG, 3, 45),
            ],
            require_valid_30d=True,
            cv_modes=("loyo", "rolling"),
            rolling_years=(2025, 2026),
        )
        run_experiment(
            "M2e_OpenMeteoHistFcst_IFS025_5ptCombined_30d_2024_2026",
            "omhf_ecmwf_ifs025_cat_mm",
            0,
            combined_5pt_30d_feats,
            [
                ("Kalman_orig_0_0d", TAU_GRID_ORIG, 0, 0),
                ("Kalman_orig_3_45d", TAU_GRID_ORIG, 3, 45),
            ],
            dam_rain_col="omhf_ecmwf_ifs025_dam_mm",
            require_valid_30d=True,
            cv_modes=("loyo", "rolling"),
            rolling_years=(2025, 2026),
        )

        # 4e. Domain-shift transfer test (exact live app behavior): keep fold-wise weights trained on
        #     ERA5-Land/CHIRPS (+ BPDB dam rain for 5-pt combined) and feed Open-Meteo historical-forecast-api
        #     rainfall at the app's configured points (NOT live validated; Day-0 archived NWP proxy only).
        transfer_shift_meta: Dict[str, dict] = {}
        if "ens_rain_mm" in daily.columns and "bpdb_rain_mm" in daily.columns:
            feat_tr_comb = build_features(daily, const, rain_col="ens_rain_mm", rain_lag_days=0, prefix="r", dam_rain_col="bpdb_rain_mm")
            obs_tr_comb = obs.merge(feat_tr_comb, on="date", how="inner")

            transfer_streams = [
                ("IFS", "omhf_best_match_cat_mm", "omhf_best_match_dam_mm", (2024, 2025, 2026), ""),
                ("GFS", "omhf_gfs_seamless_cat_mm", "omhf_gfs_seamless_dam_mm", (2024, 2025, 2026), "_2022_2026"),
                ("IFS025", "omhf_ecmwf_ifs025_cat_mm", "omhf_ecmwf_ifs025_dam_mm", (2025, 2026), "_2024_2026"),
            ]
            for sname, c_col, d_col, ryears, ysfx in transfer_streams:
                feat_te_comb = build_features(daily, const, rain_col=c_col, rain_lag_days=0, prefix="r", dam_rain_col=d_col)
                obs_te_comb = obs.merge(feat_te_comb, on="date", how="inner")
                v_mask = obs_te_comb["r_valid_30d"].astype(bool) & obs_te_comb["dam_valid_30d"].astype(bool)
                obs_te_valid = obs_te_comb[v_mask].reset_index(drop=True)

                # Log exact rainfall feature distribution shift on valid overpass dates
                ov_cmp = obs_tr_comb[["date", "r_log_api_30d", "dam_log_api_30d"]].merge(
                    obs_te_valid[["date", "r_log_api_30d", "dam_log_api_30d"]], on="date", suffixes=("_tr", "_te")
                )
                transfer_shift_meta[sname] = {
                    "n_valid_obs": int(len(ov_cmp)),
                    "catch_log_api_30d_train_mean": round(float(ov_cmp["r_log_api_30d_tr"].mean()), 4),
                    "catch_log_api_30d_test_mean": round(float(ov_cmp["r_log_api_30d_te"].mean()), 4),
                    "catch_log_api_30d_delta": round(float(ov_cmp["r_log_api_30d_te"].mean() - ov_cmp["r_log_api_30d_tr"].mean()), 4),
                    "catch_log_api_30d_corr": round(float(ov_cmp["r_log_api_30d_tr"].corr(ov_cmp["r_log_api_30d_te"])), 4),
                    "dam_log_api_30d_train_mean": round(float(ov_cmp["dam_log_api_30d_tr"].mean()), 4),
                    "dam_log_api_30d_test_mean": round(float(ov_cmp["dam_log_api_30d_te"].mean()), 4),
                    "dam_log_api_30d_delta": round(float(ov_cmp["dam_log_api_30d_te"].mean() - ov_cmp["dam_log_api_30d_tr"].mean()), 4),
                    "dam_log_api_30d_corr": round(float(ov_cmp["dam_log_api_30d_tr"].corr(ov_cmp["dam_log_api_30d_te"])), 4),
                }

                for mode_tag, feat_list in [
                    (f"M2e_Transfer_OMHistFcst_{sname}_5ptCombined_30d{ysfx}", combined_5pt_30d_feats),
                    (f"M2d_Transfer_OMHistFcst_{sname}_4ptCatch_30d{ysfx}", rain_30d_feats),
                ]:
                    for cv in ("loyo", "rolling"):
                        m_pr, _ = evaluate_transfer_spec(
                            obs_tr_comb, feat_list, obs_te_valid, feat_list, mode_tag, const,
                            cv_mode=cv, run_kalman=False, rolling_test_years=ryears,
                        )
                        results.append(m_pr)
                        for k_lbl, ds, da in [("Kalman_orig_0_0d", 0, 0), ("Kalman_orig_3_45d", 3, 45)]:
                            m_k, t_k = evaluate_transfer_spec(
                                obs_tr_comb, feat_list, obs_te_valid, feat_list, f"{mode_tag}_{k_lbl}", const,
                                cv_mode=cv, run_kalman=True, tau_grid=TAU_GRID_ORIG, d_swot=ds, d_atl13=da,
                                rolling_test_years=ryears,
                            )
                            results.append(m_k)
                            tau_logs[f"{mode_tag}_{k_lbl}__{cv}"] = t_k
        openmeteo_meta["transfer_distribution_shift"] = transfer_shift_meta

    res_df = pd.DataFrame(results)
    csv_path = out_dir / "retrain_v1_6_tables.csv"
    json_path = out_dir / "retrain_v1_6_summary.json"
    res_df.to_csv(csv_path, index=False)

    summary_payload = {
        "schema_version": "retrain_v1_6_reconciled",
        "uncertainty_scale_type": "two_regime_step",
        "uncertainty_scale_threshold_ft": const["thr_low_ft"],
        "alpha_grid": ALPHA_GRID,
        "tau_grid_orig": TAU_GRID_ORIG,
        "tau_grid_ext": TAU_GRID_EXT,
        "rainfall_points_from_config": const["rainfall_points"],
        "openmeteo_historical_forecast_proxy": openmeteo_meta,
        "results": results,
        "selected_tau_by_fold": tau_logs,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("\n" + "=" * 102)
    print("KAPTAI PAPER 2 (v1.6) RECONCILED RETRAINING & OPERATIONAL ABLATION SUMMARY")
    print("=" * 102)
    print(res_df.to_string(index=False))
    print("\nSelected nested tau_b (days) per fold (selected highlights):")
    for k, v in tau_logs.items():
        if "extTau" in k or "StageOnly" in k or "OpenMeteo" in k or "M2d_Ens_30d_Concave_Kalman_orig_0_0d" in k:
            print(f"  {k:58s}: {v}")
    print(f"\nSaved:\n  - {csv_path}\n  - {json_path}")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Step 02: Out-of-Sample Modeling, Uncertainty Calibration, Episodic Satellite Assimilation,
Alert Skill, and Dual-Wing Live Storage Error Reduction.

Kaptai Lake Paper 2 — Virtual Dual-Wing Gauge & Operational Decision-Support System

Strict Scientific & Engineering Guardrails:
- Fixed random seed (SEED = 42) throughout.
- Zero data leakage: scalers, static non-drawdown baselines (dh0, S0), Ridge alphas,
  heteroscedastic scale models, conformal quantiles, and Kalman filter tau_b are all
  fitted strictly inside each training fold.
- Evaluates BOTH Leave-One-Year-Out (LOYO) and Rolling-Forward (Expanding-Window) CV.
- Evaluates BOTH Target A (Wing 2 head W2-W1 in m & ft PWD excess) and Target B
  (Dynamic longitudinal slopes: Subalong constriction gradient, Wing 2 backwater slope,
  and 10-55 km corridor slope in cm/km & ft/km).
- Exports ONLY learned model parameters & anonymized summary tables to results/ (ZERO raw BPDB rows).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, QuantileRegressor, Ridge
from sklearn.preprocessing import StandardScaler

SEED = 42
FT_TO_M = 0.3048
M_TO_FT = 1.0 / FT_TO_M

ROOT = Path(__file__).resolve().parents[1]
_DATA_ROOT = Path(os.environ["KAPTAI_DATA_DIR"]) if "KAPTAI_DATA_DIR" in os.environ else (
    ROOT / "data" if (ROOT / "data" / "processed" / "private_bpdb_overpass_targets.csv").exists() else ROOT.parent / "data"
)
RAW = _DATA_ROOT / "raw"
PROC = _DATA_ROOT / "processed"
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Feature set definitions (causal 30-day & 15-day operational windows)
# ---------------------------------------------------------------------------
def get_feature_cols(rain_src: str = "ens", window_days: int = 30, include_inflow: bool = False) -> List[str]:
    """Return parsimonious, physically bounded causal feature set (prevents extreme-drought linear extrapolation)."""
    if window_days == 30:
        cols = [
            "log_hinge_93_5",
            "low_stage_sig",
            "dd_days_30d",
            "dH_15d_ft",
            f"{rain_src}_log_api_30d",
            f"{rain_src}_loghinge_x_logapi30",
            f"{rain_src}_sig_x_logapi30",
            "sin1",
            "cos1",
        ]
    elif window_days == 15:
        cols = [
            "log_hinge_93_5",
            "low_stage_sig",
            "dd_days_15d",
            "dH_15d_ft",
            f"{rain_src}_log_api_15d",
            f"{rain_src}_loghinge_x_logapi15",
            f"{rain_src}_sig_x_logapi15",
            "sin1",
            "cos1",
        ]
    else:
        raise ValueError(f"Unsupported window_days={window_days}")
    if include_inflow:
        cols.append("bpdb_inflow_7d_mean")
    return cols


def get_stage_only_feature_cols(window_days: int = 30) -> List[str]:
    """Stage-only operational benchmark: dam gauge trajectory + DOY harmonics (zero rainfall)."""
    dd_col = "dd_days_30d" if window_days == 30 else "dd_days_15d"
    return [
        "log_hinge_93_5",
        "low_stage_sig",
        dd_col,
        "dH_15d_ft",
        "sin1",
        "cos1",
    ]


def get_combined_feature_cols(window_days: int = 30) -> List[str]:
    """Combined operational model: dam gauge + BPDB dam rain + upstream catchment rainfall (ERA5+CHIRPS)."""
    if window_days == 30:
        return [
            "log_hinge_93_5",
            "low_stage_sig",
            "dd_days_30d",
            "dH_15d_ft",
            "dam_log_api_30d",
            "ens_log_api_30d",
            "dam_loghinge_x_logapi30",
            "ens_loghinge_x_logapi30",
            "ens_sig_x_logapi30",
            "sin1",
            "cos1",
        ]
    return [
        "log_hinge_93_5",
        "low_stage_sig",
        "dd_days_15d",
        "dH_15d_ft",
        "dam_log_api_15d",
        "ens_log_api_15d",
        "dam_loghinge_x_logapi15",
        "ens_loghinge_x_logapi15",
        "ens_sig_x_logapi15",
        "sin1",
        "cos1",
    ]


# ---------------------------------------------------------------------------
# Base learners (strictly fitted on X_tr, y_tr; returns point pred + inner-LOYO resid)
# ---------------------------------------------------------------------------
def select_ridge_alpha_inner_loyo(
    X_tr: np.ndarray, y_tr: np.ndarray, years_tr: np.ndarray, alphas: Tuple[float, ...] = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
) -> float:
    """Choose Ridge L2 regularization alpha via inner leave-one-year-out CV on training years only."""
    uniq = np.unique(years_tr)
    if len(uniq) < 2:
        return 10.0
    best_a, best_mse = alphas[0], float("inf")
    for a in alphas:
        errs = []
        for yr in uniq:
            m_val = years_tr == yr
            m_fit = ~m_val
            if m_fit.sum() < 5:
                continue
            sc = StandardScaler().fit(X_tr[m_fit])
            mod = Ridge(alpha=a, random_state=SEED).fit(sc.transform(X_tr[m_fit]), y_tr[m_fit])
            pred = mod.predict(sc.transform(X_tr[m_val]))
            errs.extend((y_tr[m_val] - pred) ** 2)
        mse = float(np.mean(errs)) if errs else float("inf")
        if mse < best_mse:
            best_mse = mse
            best_a = a
    return best_a


def fit_predict_learner(
    learner_type: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    years_tr: np.ndarray,
    stage_tr: np.ndarray,
    stage_te: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Fit learner strictly on training fold and return:
    (yhat_te, inner_oof_pred_tr, pi_scale_te, meta).
    Uses inner-LOYO out-of-fold residuals on training data for heteroscedastic conformal UQ.
    """
    sc = StandardScaler().fit(X_tr)
    Z_tr = sc.transform(X_tr)
    Z_te = sc.transform(X_te)

    # 1. Fit main model & compute inner-LOYO predictions on training fold for conformal calibration
    uniq_yrs = np.unique(years_tr)
    inner_oof = np.full_like(y_tr, np.nan, dtype=float)
    meta: dict = {"learner": learner_type}

    if learner_type == "flat_baseline":
        # Non-drawdown high-stage median (stage >= 93.5 ft PWD) strictly in training fold
        hi = stage_tr >= 93.5
        dh0 = float(np.median(y_tr[hi])) if hi.sum() >= 3 else float(np.median(y_tr))
        yhat_te = np.full(len(X_te), dh0, dtype=float)
        for yr in uniq_yrs:
            m_val = years_tr == yr
            m_fit = ~m_val
            hi_f = m_fit & (stage_tr >= 93.5)
            b0 = float(np.median(y_tr[hi_f])) if hi_f.sum() >= 3 else float(np.median(y_tr[m_fit]))
            inner_oof[m_val] = b0
        meta["dh0"] = dh0

    elif learner_type == "ridge":
        alpha = select_ridge_alpha_inner_loyo(X_tr, y_tr, years_tr)
        mod = Ridge(alpha=alpha, random_state=SEED).fit(Z_tr, y_tr)
        yhat_te = mod.predict(Z_te)
        for yr in uniq_yrs:
            m_val = years_tr == yr
            m_fit = ~m_val
            if m_fit.sum() >= 5:
                s_i = StandardScaler().fit(X_tr[m_fit])
                m_i = Ridge(alpha=alpha, random_state=SEED).fit(s_i.transform(X_tr[m_fit]), y_tr[m_fit])
                inner_oof[m_val] = m_i.predict(s_i.transform(X_tr[m_val]))
        meta["alpha"] = float(alpha)
        meta["coef"] = mod.coef_.tolist()
        meta["intercept"] = float(mod.intercept_)
        meta["scaler_mean"] = sc.mean_.tolist()
        meta["scaler_scale"] = sc.scale_.tolist()

    elif learner_type == "huber":
        mod = HuberRegressor(alpha=3.0, epsilon=1.35, max_iter=500).fit(Z_tr, y_tr)
        yhat_te = mod.predict(Z_te)
        for yr in uniq_yrs:
            m_val = years_tr == yr
            m_fit = ~m_val
            if m_fit.sum() >= 5:
                s_i = StandardScaler().fit(X_tr[m_fit])
                m_i = HuberRegressor(alpha=3.0, epsilon=1.35, max_iter=500).fit(s_i.transform(X_tr[m_fit]), y_tr[m_fit])
                inner_oof[m_val] = m_i.predict(s_i.transform(X_tr[m_val]))

    elif learner_type == "quantile":
        mod = QuantileRegressor(quantile=0.50, alpha=0.05, solver="highs").fit(Z_tr, y_tr)
        yhat_te = mod.predict(Z_te)
        for yr in uniq_yrs:
            m_val = years_tr == yr
            m_fit = ~m_val
            if m_fit.sum() >= 5:
                s_i = StandardScaler().fit(X_tr[m_fit])
                m_i = QuantileRegressor(quantile=0.50, alpha=0.05, solver="highs").fit(s_i.transform(X_tr[m_fit]), y_tr[m_fit])
                inner_oof[m_val] = m_i.predict(s_i.transform(X_tr[m_val]))

    elif learner_type == "hgbr":
        mod = HistGradientBoostingRegressor(
            max_depth=3,
            max_iter=60,
            learning_rate=0.06,
            min_samples_leaf=5,
            l2_regularization=2.0,
            random_state=SEED,
        ).fit(X_tr, y_tr)
        yhat_te = mod.predict(X_te)
        for yr in uniq_yrs:
            m_val = years_tr == yr
            m_fit = ~m_val
            if m_fit.sum() >= 8:
                m_i = HistGradientBoostingRegressor(
                    max_depth=3, max_iter=60, learning_rate=0.06, min_samples_leaf=5, l2_regularization=2.0, random_state=SEED
                ).fit(X_tr[m_fit], y_tr[m_fit])
                inner_oof[m_val] = m_i.predict(X_tr[m_val])
    else:
        raise ValueError(learner_type)

    # Fallback if any inner_oof NaN (e.g. 1-year training set)
    if np.isnan(inner_oof).any():
        in_sample = yhat_te if len(yhat_te) == len(y_tr) else np.full_like(y_tr, np.mean(y_tr))
        inner_oof = np.where(np.isnan(inner_oof), in_sample, inner_oof)

    # 2. Heteroscedastic local residual scale (strict two-regime step scale: s_lo for H < 93.5 ft, s_hi for H >= 93.5 ft)
    abs_res = np.abs(y_tr - inner_oof)
    hi_mask = stage_tr >= 93.5
    lo_mask = ~hi_mask
    s_hi = float(np.sqrt(np.mean((y_tr[hi_mask] - inner_oof[hi_mask]) ** 2))) if hi_mask.sum() >= 4 else float(np.std(y_tr - inner_oof))
    s_lo = float(np.sqrt(np.mean((y_tr[lo_mask] - inner_oof[lo_mask]) ** 2))) if lo_mask.sum() >= 4 else s_hi
    s_hi = max(s_hi, 0.03)
    s_lo = max(s_lo, s_hi)

    # Strict two-regime step scale around 93.5 ft PWD (s_lo for H < 93.5 ft, s_hi for H >= 93.5 ft)
    def step_scale(st: np.ndarray) -> np.ndarray:
        return np.where(st < 93.5, s_lo, s_hi)

    scale_tr = step_scale(stage_tr)
    scale_te = step_scale(stage_te)

    # Conformal finite-sample quantiles of standardized inner-LOYO residuals |r_i| / scale_i
    scores = abs_res / scale_tr
    n_cal = len(scores)

    def conf_q(level: float) -> float:
        k = min(n_cal, int(math.ceil((n_cal + 1) * level)))
        return float(np.sort(scores)[max(0, k - 1)])

    meta["s_hi"] = s_hi
    meta["s_lo"] = s_lo
    meta["q90"] = conf_q(0.90)
    meta["q95"] = conf_q(0.95)
    meta["sigma_prior_overall"] = float(np.sqrt(np.mean((y_tr - inner_oof) ** 2)))
    return yhat_te, inner_oof, scale_te, meta


# ---------------------------------------------------------------------------
# Model 3: Strictly Causal Exponentially Damped Scalar Kalman Bias Filter
# ---------------------------------------------------------------------------
def run_causal_kalman_assimilation(
    dates: pd.Series,
    y_prior: np.ndarray,
    y_obs: np.ndarray,
    sensors: pd.Series,
    n_seg_min: np.ndarray,
    sigma_prior_vec: np.ndarray,
    tau_b: float,
    r_swot: float = 0.07**2,
    r_atl13_base: float = 0.11**2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run strictly causal episodic satellite assimilation in chronological order.
    At each pass date t:
      1) Propagate prior bias b_{t|t-1} and variance P_{t|t-1} from previous pass.
      2) Emit strictly out-of-sample prediction y_post_pred[t] = y_prior[t] + b_{t|t-1}
         BEFORE observing y_obs[t].
      3) Assimilate y_obs[t] to update b_{t|t}, P_{t|t} for future days.
    """
    n = len(dates)
    y_pred_assim = np.zeros(n, dtype=float)
    std_assim = np.zeros(n, dtype=float)
    innovations = np.zeros(n, dtype=float)
    gains = np.zeros(n, dtype=float)

    b = 0.0
    P = float(np.mean(sigma_prior_vec) ** 2)
    prev_date = None

    for i in range(n):
        dt_cur = pd.Timestamp(dates.iloc[i])
        sig_p = float(sigma_prior_vec[i])
        q_var = sig_p**2

        if prev_date is None:
            b_pred = 0.0
            P_pred = q_var
        else:
            delta_d = max(0.0, float((dt_cur - prev_date).days))
            phi = math.exp(-delta_d / tau_b)
            b_pred = phi * b
            P_pred = (phi**2) * P + q_var * (1.0 - phi**2)

        # Strictly out-of-sample prediction BEFORE seeing y_obs[i]
        y_pred_assim[i] = float(y_prior[i]) + b_pred
        std_assim[i] = math.sqrt(max(1e-6, P_pred))

        # Measurement update using sensor-specific variance R_s
        sens = str(sensors.iloc[i])
        if "SWOT" in sens:
            R_s = r_swot
        else:
            nseg = float(n_seg_min[i]) if not np.isnan(n_seg_min[i]) else 10.0
            R_s = r_atl13_base * max(1.0, 30.0 / max(nseg, 5.0))

        K = P_pred / (P_pred + R_s)
        nu = float(y_obs[i]) - y_pred_assim[i]
        b = b_pred + K * nu
        P = (1.0 - K) * P_pred

        innovations[i] = nu
        gains[i] = K
        prev_date = dt_cur

    return y_pred_assim, std_assim, innovations, gains


def tune_tau_b_on_training(
    df_tr: pd.DataFrame,
    inner_oof: np.ndarray,
    y_col: str,
    s_hi: float,
    s_lo: float,
    r_swot: float,
    r_atl13_base: float,
    candidates: Tuple[float, ...] = (7.0, 10.0, 14.0, 21.0, 30.0, 45.0),
) -> Tuple[float, float, float]:
    """Tune Kalman memory timescale tau_b strictly on chronological training-fold inner-OOF series."""
    ord_idx = np.argsort(df_tr["date"].to_numpy())
    sub = df_tr.iloc[ord_idx].reset_index(drop=True)
    pr = inner_oof[ord_idx]
    st = sub["stage_ft"].to_numpy(dtype=float)
    sig_vec = np.where(st < 93.5, s_lo, s_hi)
    y_obs = sub[y_col].to_numpy(dtype=float)
    nseg = sub["n_seg_min"].to_numpy(dtype=float)

    best_tau, best_rmse = 14.0, float("inf")
    best_scores = None
    for tau in candidates:
        yp, sd, _, _ = run_causal_kalman_assimilation(
            sub["date"], pr, y_obs, sub["sensor"], nseg, sig_vec, tau, r_swot=r_swot, r_atl13_base=r_atl13_base
        )
        rmse = float(np.sqrt(np.mean((y_obs - yp) ** 2)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_tau = tau
            best_scores = np.abs(y_obs - yp) / sd

    n_cal = len(best_scores)
    q90 = float(np.sort(best_scores)[max(0, min(n_cal, int(math.ceil((n_cal + 1) * 0.90))) - 1)])
    q95 = float(np.sort(best_scores)[max(0, min(n_cal, int(math.ceil((n_cal + 1) * 0.95))) - 1)])
    return best_tau, q90, q95


# ---------------------------------------------------------------------------
# Evaluation metrics (Head, Slope, UQ, Alert Skill, Storage Error Reduction)
# ---------------------------------------------------------------------------
def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lo90: np.ndarray,
    hi90: np.ndarray,
    lo95: np.ndarray,
    hi95: np.ndarray,
    stage_ft: np.ndarray,
) -> dict:
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - np.sum(err**2) / ss_tot) if ss_tot > 0 else np.nan

    dd = stage_ft < 93.5
    rmse_dd = float(np.sqrt(np.mean(err[dd] ** 2))) if dd.sum() > 0 else np.nan
    mae_dd = float(np.mean(np.abs(err[dd]))) if dd.sum() > 0 else np.nan

    cov90 = float(np.mean((y_true >= lo90) & (y_true <= hi90))) if not np.isnan(lo90).all() else np.nan
    cov95 = float(np.mean((y_true >= lo95) & (y_true <= hi95))) if not np.isnan(lo95).all() else np.nan
    w90 = float(np.mean(hi90 - lo90)) if not np.isnan(lo90).all() else np.nan
    w95 = float(np.mean(hi95 - lo95)) if not np.isnan(lo95).all() else np.nan

    # Winkler score at 90% (alpha=0.10)
    if not np.isnan(lo90).all():
        alpha = 0.10
        winkler90 = float(
            np.mean(
                (hi90 - lo90)
                + (2.0 / alpha) * np.maximum(0.0, lo90 - y_true)
                + (2.0 / alpha) * np.maximum(0.0, y_true - hi90)
            )
        )
    else:
        winkler90 = np.nan

    return {
        "n": int(len(y_true)),
        "rmse": rmse,
        "mae": mae,
        "bias": bias,
        "r2": r2,
        "rmse_dd": rmse_dd,
        "mae_dd": mae_dd,
        "cov90": cov90,
        "cov95": cov95,
        "width90": w90,
        "width95": w95,
        "winkler90": winkler90,
    }


def compute_alert_skill(y_true_exc_ft: np.ndarray, y_pred_exc_ft: np.ndarray, thresh_ft: float) -> dict:
    obs = y_true_exc_ft >= thresh_ft
    prd = y_pred_exc_ft >= thresh_ft
    tp = int(np.sum(obs & prd))
    fp = int(np.sum((~obs) & prd))
    fn = int(np.sum(obs & (~prd)))
    tn = int(np.sum((~obs) & (~prd)))
    pod = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    pofd = fp / (fp + tn) if (fp + tn) > 0 else np.nan
    far = fp / (tp + fp) if (tp + fp) > 0 else 0.0
    csi = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else np.nan
    return {"thresh_ft": thresh_ft, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "pod": pod, "pofd": pofd, "far": far, "csi": csi}


def compute_storage_error_mm3(
    df_eval: pd.DataFrame, y_true_m: np.ndarray, y_pred_m: np.ndarray, hyps: dict
) -> dict:
    """Propagate Wing 2 head error into equivalent dual-wing live-storage error (Mm3)
    using audited Sentinel-2 MNDWI and Sentinel-1 VV linear Wing 2 hypsometry.
    Uses each date's satellite Wing 2 WSE (internal m EGM2008) to evaluate A_W2(h).
    """
    h_w2 = df_eval["w2_wse_m"].to_numpy(dtype=float)
    a_s2 = np.clip(
        hyps["wing2_s2_mndwi"]["slope_km2_per_m"] * h_w2 + hyps["wing2_s2_mndwi"]["intercept_km2"],
        70.0,
        170.55,
    )
    a_s1 = np.clip(
        hyps["wing2_s1_vv"]["slope_km2_per_m"] * h_w2 + hyps["wing2_s1_vv"]["intercept_km2"],
        70.0,
        170.55,
    )
    a_mid = 0.5 * (a_s2 + a_s1)
    # 1 km^2 * 1 m = 1 Mm^3 (10^6 m^3)
    abs_err_m = np.abs(y_pred_m - y_true_m)
    vol_err_mid = a_mid * abs_err_m
    vol_err_s2 = a_s2 * abs_err_m
    vol_err_s1 = a_s1 * abs_err_m
    dd = df_eval["stage_ft"].to_numpy(dtype=float) < 93.5
    return {
        "storage_mae_all_Mm3": float(np.mean(vol_err_mid)),
        "storage_rmse_all_Mm3": float(np.sqrt(np.mean(vol_err_mid**2))),
        "storage_mae_dd_Mm3": float(np.mean(vol_err_mid[dd])) if dd.sum() > 0 else np.nan,
        "storage_rmse_dd_Mm3": float(np.sqrt(np.mean(vol_err_mid[dd] ** 2))) if dd.sum() > 0 else np.nan,
        "storage_mae_dd_s2_Mm3": float(np.mean(vol_err_s2[dd])) if dd.sum() > 0 else np.nan,
        "storage_mae_dd_s1_Mm3": float(np.mean(vol_err_s1[dd])) if dd.sum() > 0 else np.nan,
        "storage_max_err_Mm3": float(np.max(vol_err_mid)),
    }


# ---------------------------------------------------------------------------
# Generic CV runner (LOYO & Rolling-Forward)
# ---------------------------------------------------------------------------
def evaluate_cv(
    df: pd.DataFrame,
    y_col: str,
    model_specs: List[dict],
    cv_mode: str = "loyo",
    rolling_test_years: Tuple[int, ...] = (2024, 2025, 2026),
    r_swot: float = 0.07**2,
    r_atl13_base: float = 0.11**2,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Run leak-free LOYO or Rolling-Forward CV across model_specs."""
    df = df.sort_values("date").reset_index(drop=True).copy()
    years = sorted(df["year"].unique())

    if cv_mode == "loyo":
        folds = [(yr, df["year"] != yr, df["year"] == yr) for yr in years]
    elif cv_mode == "rolling":
        folds = [(yr, df["year"] < yr, df["year"] == yr) for yr in rolling_test_years if (df["year"] == yr).sum() > 0]
    else:
        raise ValueError(cv_mode)

    summary_rows = []
    oof_store: Dict[str, pd.DataFrame] = {}

    for spec in model_specs:
        name = spec["name"]
        learner = spec["learner"]
        cols = spec["cols"]
        use_kalman = spec.get("kalman", False)

        recs = []
        for yr, m_tr, m_te in folds:
            tr = df[m_tr].reset_index(drop=True)
            te = df[m_te].reset_index(drop=True)
            if len(tr) < 5 or len(te) == 0:
                continue

            X_tr = tr[cols].to_numpy(dtype=float) if cols else np.zeros((len(tr), 1))
            X_te = te[cols].to_numpy(dtype=float) if cols else np.zeros((len(te), 1))
            y_tr = tr[y_col].to_numpy(dtype=float)
            y_te = te[y_col].to_numpy(dtype=float)
            st_tr = tr["stage_ft"].to_numpy(dtype=float)
            st_te = te["stage_ft"].to_numpy(dtype=float)
            yr_tr = tr["year"].to_numpy()

            # Fold-trained non-drawdown static baseline (stage >= 93.5 ft PWD)
            hi_tr = st_tr >= 93.5
            y0_fold = float(np.median(y_tr[hi_tr])) if hi_tr.sum() >= 3 else float(np.median(y_tr))

            yhat_te, inner_oof, scale_te, meta = fit_predict_learner(
                learner, X_tr, y_tr, X_te, yr_tr, st_tr, st_te
            )

            if use_kalman:
                tau_b, q90_k, q95_k = tune_tau_b_on_training(
                    tr, inner_oof, y_col, meta["s_hi"], meta["s_lo"], r_swot=r_swot, r_atl13_base=r_atl13_base
                )
                tau_b_fold = float(tau_b)
                # For rolling CV, warm-start filter from preceding training year(s) for realistic continuity,
                # OR run causally through test year (for LOYO, run strictly within held-out year so future years never leak!)
                if cv_mode == "rolling":
                    # Concatenate chronologically all prior training obs + test year, predict causally, slice test year
                    tr_ord = tr.sort_values("date").reset_index(drop=True)
                    te_ord = te.sort_values("date").reset_index(drop=True)
                    comb = pd.concat([tr_ord, te_ord], ignore_index=True)
                    # Prior preds on tr_ord (use inner_oof re-ordered) + te_ord
                    pr_tr = inner_oof[np.argsort(tr["date"].to_numpy())]
                    pr_all = np.concatenate([pr_tr, yhat_te])
                    st_all = comb["stage_ft"].to_numpy(dtype=float)
                    sig_all = np.where(st_all < 93.5, meta["s_lo"], meta["s_hi"])
                    yp_all, sd_all, nu_all, k_all = run_causal_kalman_assimilation(
                        comb["date"],
                        pr_all,
                        comb[y_col].to_numpy(dtype=float),
                        comb["sensor"],
                        comb["n_seg_min"].to_numpy(dtype=float),
                        sig_all,
                        tau_b,
                        r_swot=r_swot,
                        r_atl13_base=r_atl13_base,
                    )
                    n_te = len(te_ord)
                    yhat_final = yp_all[-n_te:]
                    sd_final = sd_all[-n_te:]
                    nu_final = nu_all[-n_te:]
                    k_final = k_all[-n_te:]
                else:
                    yhat_final, sd_final, nu_final, k_final = run_causal_kalman_assimilation(
                        te["date"],
                        yhat_te,
                        y_te,
                        te["sensor"],
                        te["n_seg_min"].to_numpy(dtype=float),
                        scale_te,
                        tau_b,
                        r_swot=r_swot,
                        r_atl13_base=r_atl13_base,
                    )
                lo90 = yhat_final - q90_k * sd_final
                hi90 = yhat_final + q90_k * sd_final
                lo95 = yhat_final - q95_k * sd_final
                hi95 = yhat_final + q95_k * sd_final
            else:
                tau_b_fold = np.nan
                yhat_final = yhat_te
                sd_final = scale_te
                nu_final = np.full(len(te), np.nan)
                k_final = np.full(len(te), np.nan)
                if learner == "flat_baseline":
                    lo90 = hi90 = lo95 = hi95 = np.full(len(te), np.nan)
                else:
                    lo90 = yhat_final - meta["q90"] * scale_te
                    hi90 = yhat_final + meta["q90"] * scale_te
                    lo95 = yhat_final - meta["q95"] * scale_te
                    hi95 = yhat_final + meta["q95"] * scale_te

            fold_df = pd.DataFrame(
                {
                    "date": te["date"],
                    "year": te["year"],
                    "sensor": te["sensor"],
                    "crid": te["crid"],
                    "n_seg_min": te["n_seg_min"],
                    "stage_ft": te["stage_ft"],
                    "w1_wse_m": te["w1_wse_m"],
                    "w2_wse_m": te["w2_wse_m"],
                    "y_true": y_te,
                    "y_pred": yhat_final,
                    "y_prior": yhat_te,
                    "y0_fold": y0_fold,
                    "lo90": lo90,
                    "hi90": hi90,
                    "lo95": lo95,
                    "hi95": hi95,
                    "sd_pred": sd_final,
                    "innovation": nu_final,
                    "kalman_gain": k_final,
                    "tau_b_fold": tau_b_fold,
                }
            )
            recs.append(fold_df)

        oof = pd.concat(recs, ignore_index=True).sort_values("date").reset_index(drop=True)
        oof_store[name] = oof

        m = compute_metrics(
            oof["y_true"].to_numpy(),
            oof["y_pred"].to_numpy(),
            oof["lo90"].to_numpy(),
            oof["hi90"].to_numpy(),
            oof["lo95"].to_numpy(),
            oof["hi95"].to_numpy(),
            oof["stage_ft"].to_numpy(),
        )
        m["model"] = name
        m["cv_mode"] = cv_mode
        summary_rows.append(m)

    return pd.DataFrame(summary_rows), oof_store


def fit_export_operational_model(prim: pd.DataFrame, slopes_df: pd.DataFrame, hyps: dict) -> dict:
    """Fit final portable operational models (ZERO raw BPDB rows exported!) for Streamlit app."""
    bins = pd.read_csv(RAW / "Test1_Longitudinal_1km_Bins.csv")
    # Static non-drawdown median longitudinal profile (km -> dwse_m) for 0..60 km profile reconstruction
    nondd = bins[~bins["is_dd"].astype(bool)]
    dd = bins[bins["is_dd"].astype(bool)]
    prof_nondd = nondd.groupby("km")["dwse"].median()
    prof_dd = dd.groupby("km")["dwse"].median()
    # Normalized dynamic drawdown shape function (0 at dam, 1 in Wing 2 open reach 32-45 km)
    dyn_diff = (prof_dd - prof_nondd).dropna()
    ref_scale = float(dyn_diff.loc[(dyn_diff.index >= 32) & (dyn_diff.index <= 45)].median())
    shape_norm = {
        str(int(k)): float(v / ref_scale)
        for k, v in dyn_diff.items()
        if 0 <= int(k) <= 60
    }

    def export_ridge_bundle(df_in: pd.DataFrame, y_col: str, cols: List[str], r_swot: float, r_atl: float) -> dict:
        df_s = df_in.dropna(subset=[y_col] + cols).sort_values("date").reset_index(drop=True)
        X = df_s[cols].to_numpy(dtype=float)
        y = df_s[y_col].to_numpy(dtype=float)
        st = df_s["stage_ft"].to_numpy(dtype=float)
        yrs = df_s["year"].to_numpy()

        _, inner_oof, _, meta = fit_predict_learner("ridge", X, y, X, yrs, st, st)
        tau_b, q90_k, q95_k = tune_tau_b_on_training(df_s, inner_oof, y_col, meta["s_hi"], meta["s_lo"], r_swot, r_atl)
        hi = st >= 93.5
        y0 = float(np.median(y[hi])) if hi.sum() >= 3 else float(np.median(y))
        return {
            "target": y_col,
            "n_train": int(len(df_s)),
            "features": cols,
            "y0_static_baseline": y0,
            "alpha": meta["alpha"],
            "intercept": meta["intercept"],
            "coef": meta["coef"],
            "scaler_mean": meta["scaler_mean"],
            "scaler_scale": meta["scaler_scale"],
            "uncertainty_scale_type": "two_regime_step",
            "uncertainty_scale_threshold_ft": 93.5,
            "s_hi": meta["s_hi"],
            "s_lo": meta["s_lo"],
            "q90_prior": meta["q90"],
            "q95_prior": meta["q95"],
            "kalman_tau_b_days": tau_b,
            "q90_kalman": q90_k,
            "q95_kalman": q95_k,
            "r_swot": r_swot,
            "r_atl13_base": r_atl,
        }

    bundle = {
        "schema_version": "kaptai_vdwg_v1.6",
        "uncertainty_scale_type": "two_regime_step",
        "uncertainty_scale_threshold_ft": 93.5,
        "datum_note": "Relative upstream Wing 2 head excess (ft PWD) above non-drawdown baseline; NO absolute PWD-EGM2008 geodetic tie.",
        "advisory_disclaimer": "ADVISORY DECISION SUPPORT ONLY — Not a replacement for physical upstream telemetry or a bathymetry-calibrated hydrodynamic flood model.",
        "seed": SEED,
        "head_models": {
            "stage_only_30d": export_ridge_bundle(prim, "w2_minus_w1_m", get_stage_only_feature_cols(30), 0.07**2, 0.11**2),
            "catchment_era5_30d": export_ridge_bundle(prim, "w2_minus_w1_m", get_feature_cols("era5", 30), 0.07**2, 0.11**2),
            "catchment_ens_30d": export_ridge_bundle(prim, "w2_minus_w1_m", get_feature_cols("ens", 30), 0.07**2, 0.11**2),
            "catchment_ens_15d": export_ridge_bundle(prim, "w2_minus_w1_m", get_feature_cols("ens", 15), 0.07**2, 0.11**2),
            "combined_30d": export_ridge_bundle(prim, "w2_minus_w1_m", get_combined_feature_cols(30), 0.07**2, 0.11**2),
            "combined_15d": export_ridge_bundle(prim, "w2_minus_w1_m", get_combined_feature_cols(15), 0.07**2, 0.11**2),
            "dam_rain_30d": export_ridge_bundle(prim, "w2_minus_w1_m", get_feature_cols("dam", 30), 0.07**2, 0.11**2),
        },
        "slope_models": {
            "subalong_grad_ens_30d": export_ridge_bundle(slopes_df, "subalong_grad_raw_cm_km", get_feature_cols("ens", 30), 1.5**2, 2.5**2),
            "subalong_grad_combined_30d": export_ridge_bundle(slopes_df, "subalong_grad_raw_cm_km", get_combined_feature_cols(30), 1.5**2, 2.5**2),
            "wing2_slope_ens_30d": export_ridge_bundle(slopes_df, "slope_w2_raw_cm_km", get_feature_cols("ens", 30), 0.35**2, 0.6**2),
            "wing2_slope_combined_30d": export_ridge_bundle(slopes_df, "slope_w2_raw_cm_km", get_combined_feature_cols(30), 0.35**2, 0.6**2),
            "corridor_slope_ens_30d": export_ridge_bundle(slopes_df, "slope_corridor_raw_cm_km", get_feature_cols("ens", 30), 0.30**2, 0.5**2),
        },
        "longitudinal_dynamic_shape_norm": shape_norm,
        "hypsometry": hyps,
    }
    return bundle


def main() -> None:
    overpass = pd.read_csv(PROC / "private_bpdb_overpass_targets.csv", parse_dates=["date"])
    with open(PROC / "s1_s2_hypsometry_params.json", "r", encoding="utf-8") as f:
        hyps = json.load(f)

    prim = overpass[overpass["is_primary"] & overpass["bpdb_matched"]].copy().reset_index(drop=True)
    sens = overpass[overpass["bpdb_matched"]].copy().reset_index(drop=True)
    slopes = overpass[overpass["slope_w2_raw_cm_km"].notna() & overpass["bpdb_matched"]].copy().reset_index(drop=True)

    # -----------------------------------------------------------------------
    # 1. Target A (Wing 2 Head W2 - W1) — Core Hierarchy + Stage-Only & Rainfall Ablations
    # -----------------------------------------------------------------------
    head_specs = [
        {"name": "B0_FlatLake", "learner": "flat_baseline", "cols": []},
        {"name": "M1_Harmonic_DOY", "learner": "ridge", "cols": ["sin1", "cos1", "sin2", "cos2"]},
        {"name": "M1b_StageOnly", "learner": "ridge", "cols": get_stage_only_feature_cols(30)},
        {"name": "M2a_DamRain_15d", "learner": "ridge", "cols": get_feature_cols("dam", 15)},
        {"name": "M2a_DamRain_30d", "learner": "ridge", "cols": get_feature_cols("dam", 30)},
        {"name": "M2b_ERA5_Catchment_30d", "learner": "ridge", "cols": get_feature_cols("era5", 30)},
        {"name": "M2c_CHIRPS_Catchment_30d", "learner": "ridge", "cols": get_feature_cols("chirps", 30)},
        {"name": "M2d_CatchmentEns_15d", "learner": "ridge", "cols": get_feature_cols("ens", 15)},
        {"name": "M2d_CatchmentEns_30d", "learner": "ridge", "cols": get_feature_cols("ens", 30)},
        {"name": "M2e_Combined_15d", "learner": "ridge", "cols": get_combined_feature_cols(15)},
        {"name": "M2e_Combined_30d", "learner": "ridge", "cols": get_combined_feature_cols(30)},
        {"name": "M2f_Combined_30d_Huber", "learner": "huber", "cols": get_combined_feature_cols(30)},
        {"name": "M2g_Combined_30d_Quantile", "learner": "quantile", "cols": get_combined_feature_cols(30)},
        {"name": "M2h_Combined_30d_HGBR", "learner": "hgbr", "cols": get_combined_feature_cols(30)},
        {"name": "M2i_Diag_WithBPDBInflow_30d", "learner": "ridge", "cols": get_feature_cols("ens", 30, include_inflow=True)},
        {"name": "M3_StageOnly_Kalman", "learner": "ridge", "cols": get_stage_only_feature_cols(30), "kalman": True},
        {"name": "M3a_ERA5_30d_Kalman", "learner": "ridge", "cols": get_feature_cols("era5", 30), "kalman": True},
        {"name": "M3b_CatchmentEns_30d_Kalman", "learner": "ridge", "cols": get_feature_cols("ens", 30), "kalman": True},
        {"name": "M3c_Combined_30d_Kalman", "learner": "ridge", "cols": get_combined_feature_cols(30), "kalman": True},
        {"name": "M3d_Combined_15d_Kalman", "learner": "ridge", "cols": get_combined_feature_cols(15), "kalman": True},
    ]

    loyo_head_tbl, loyo_head_oof = evaluate_cv(prim, "w2_minus_w1_m", head_specs, cv_mode="loyo")
    roll_head_tbl, roll_head_oof = evaluate_cv(
        prim, "w2_minus_w1_m", head_specs, cv_mode="rolling", rolling_test_years=(2024, 2025, 2026)
    )
    # Sensitivity run on expanded all-pass subset (all same-day ATL13 + Cycle 33 LakeSP)
    sens_specs = [
        s
        for s in head_specs
        if s["name"]
        in (
            "B0_FlatLake",
            "M1_Harmonic_DOY",
            "M1b_StageOnly",
            "M2a_DamRain_30d",
            "M2d_CatchmentEns_30d",
            "M2e_Combined_30d",
            "M3_StageOnly_Kalman",
            "M3b_CatchmentEns_30d_Kalman",
            "M3c_Combined_30d_Kalman",
        )
    ]
    loyo_sens_tbl, _ = evaluate_cv(sens, "w2_minus_w1_m", sens_specs, cv_mode="loyo")
    n_loyo = int(loyo_head_tbl["n"].iloc[0])
    n_roll = int(roll_head_tbl["n"].iloc[0])
    n_sens = int(loyo_sens_tbl["n"].iloc[0])
    loyo_sens_tbl["cv_mode"] = f"loyo_sens_n{n_sens}"

    # Add native ft units to head summary tables
    for tbl in (loyo_head_tbl, roll_head_tbl, loyo_sens_tbl):
        tbl["rmse_ft"] = tbl["rmse"] * M_TO_FT
        tbl["mae_ft"] = tbl["mae"] * M_TO_FT
        tbl["rmse_dd_ft"] = tbl["rmse_dd"] * M_TO_FT
        tbl["width90_ft"] = tbl["width90"] * M_TO_FT
        tbl["width95_ft"] = tbl["width95"] * M_TO_FT

    loyo_head_tbl.to_csv(RES / "table_loyo_wing2_head.csv", index=False)
    roll_head_tbl.to_csv(RES / "table_rolling_wing2_head.csv", index=False)
    loyo_sens_tbl.to_csv(RES / "table_loyo_wing2_head_sens.csv", index=False)

    # Save OOF predictions (NO raw BPDB stage values in public export — keep only date, sensor, public n_seg_min, y_true/pred/intervals, regime flag)
    oof_cols = [
        "model", "date", "year", "sensor", "crid", "n_seg_min", "is_low_stage",
        "y_true", "y_pred", "y_prior", "y0_fold",
        "lo90", "hi90", "lo95", "hi95", "sd_pred",
        "innovation", "kalman_gain", "tau_b_fold",
    ]
    oof_out = []
    for mname in (
        "B0_FlatLake",
        "M1_Harmonic_DOY",
        "M1b_StageOnly",
        "M2a_DamRain_30d",
        "M2b_ERA5_Catchment_30d",
        "M2d_CatchmentEns_30d",
        "M2e_Combined_30d",
        "M3_StageOnly_Kalman",
        "M3b_CatchmentEns_30d_Kalman",
        "M3c_Combined_30d_Kalman",
    ):
        d = loyo_head_oof[mname].copy()
        d["model"] = mname
        d["is_low_stage"] = (d["stage_ft"] < 93.5).astype(int)
        oof_out.append(d[oof_cols])
    pd.concat(oof_out, ignore_index=True).to_csv(RES / "oof_loyo_wing2_head.csv", index=False)

    # Also save rolling OOF predictions (sanitized)
    roll_out = []
    for mname in (
        "B0_FlatLake",
        "M1_Harmonic_DOY",
        "M1b_StageOnly",
        "M2a_DamRain_30d",
        "M2d_CatchmentEns_30d",
        "M2e_Combined_30d",
        "M3_StageOnly_Kalman",
        "M3b_CatchmentEns_30d_Kalman",
        "M3c_Combined_30d_Kalman",
    ):
        d = roll_head_oof[mname].copy()
        d["model"] = mname
        d["is_low_stage"] = (d["stage_ft"] < 93.5).astype(int)
        roll_out.append(d[oof_cols])
    pd.concat(roll_out, ignore_index=True).to_csv(RES / "oof_rolling_wing2_head.csv", index=False)

    # -----------------------------------------------------------------------
    # 2. Alert Skill & Dual-Wing Live Storage Error Reduction (LOYO & Rolling)
    # -----------------------------------------------------------------------
    decision_rows = []
    loyo_cv_lbl = f"LOYO_n{n_loyo}"
    roll_cv_lbl = f"Rolling_2024_2026_n{n_roll}"
    for cv_lbl, oof_dict in [(loyo_cv_lbl, loyo_head_oof), (roll_cv_lbl, roll_head_oof)]:
        b0_df = oof_dict["B0_FlatLake"]
        b0_stor = compute_storage_error_mm3(b0_df, b0_df["y_true"].to_numpy(), b0_df["y_pred"].to_numpy(), hyps)
        for mname, d in oof_dict.items():
            y_true_exc_ft = (d["y_true"].to_numpy() - d["y0_fold"].to_numpy()) * M_TO_FT
            y_pred_exc_ft = (d["y_pred"].to_numpy() - d["y0_fold"].to_numpy()) * M_TO_FT
            a1 = compute_alert_skill(y_true_exc_ft, y_pred_exc_ft, 1.0)
            a2 = compute_alert_skill(y_true_exc_ft, y_pred_exc_ft, 2.0)
            st = compute_storage_error_mm3(d, d["y_true"].to_numpy(), d["y_pred"].to_numpy(), hyps)
            red_all_pct = (1.0 - st["storage_mae_all_Mm3"] / b0_stor["storage_mae_all_Mm3"]) * 100.0
            red_dd_pct = (1.0 - st["storage_mae_dd_Mm3"] / b0_stor["storage_mae_dd_Mm3"]) * 100.0
            decision_rows.append(
                {
                    "cv_mode": cv_lbl,
                    "model": mname,
                    "watch_1ft_pod": a1["pod"],
                    "watch_1ft_pofd": a1["pofd"],
                    "watch_1ft_far": a1["far"],
                    "watch_1ft_csi": a1["csi"],
                    "advisory_2ft_pod": a2["pod"],
                    "advisory_2ft_pofd": a2["pofd"],
                    "advisory_2ft_far": a2["far"],
                    "advisory_2ft_csi": a2["csi"],
                    "storage_mae_all_Mm3": st["storage_mae_all_Mm3"],
                    "storage_rmse_all_Mm3": st["storage_rmse_all_Mm3"],
                    "storage_mae_dd_Mm3": st["storage_mae_dd_Mm3"],
                    "storage_rmse_dd_Mm3": st["storage_rmse_dd_Mm3"],
                    "storage_mae_dd_s2_Mm3": st["storage_mae_dd_s2_Mm3"],
                    "storage_mae_dd_s1_Mm3": st["storage_mae_dd_s1_Mm3"],
                    "storage_max_err_Mm3": st["storage_max_err_Mm3"],
                    "storage_err_red_all_pct": red_all_pct,
                    "storage_err_red_dd_pct": red_dd_pct,
                }
            )
    dec_df = pd.DataFrame(decision_rows)
    dec_df.to_csv(RES / "table_alert_skill_and_storage.csv", index=False)

    # -----------------------------------------------------------------------
    # 3. Target B (Dynamic Longitudinal Water-Surface Slopes, SWOT dual-tile)
    # -----------------------------------------------------------------------
    slope_specs = [
        {"name": "B0_FlatLake", "learner": "flat_baseline", "cols": []},
        {"name": "M1_Harmonic_DOY", "learner": "ridge", "cols": ["sin1", "cos1", "sin2", "cos2"]},
        {"name": "M2a_DamRain_30d", "learner": "ridge", "cols": get_feature_cols("dam", 30)},
        {"name": "M2b_ERA5_Catchment_30d", "learner": "ridge", "cols": get_feature_cols("era5", 30)},
        {"name": "M2d_CatchmentEns_30d", "learner": "ridge", "cols": get_feature_cols("ens", 30)},
        {"name": "M2e_Combined_30d", "learner": "ridge", "cols": get_combined_feature_cols(30)},
        {"name": "M3b_CatchmentEns_30d_Kalman", "learner": "ridge", "cols": get_feature_cols("ens", 30), "kalman": True},
        {"name": "M3c_Combined_30d_Kalman", "learner": "ridge", "cols": get_combined_feature_cols(30), "kalman": True},
    ]

    slope_tables = []
    slope_oof_rows = []
    for target_col, target_label, r_sw in [
        ("subalong_grad_raw_cm_km", "Subalong_Constriction_Grad_cm_km", 1.5**2),
        ("slope_w2_raw_cm_km", "Wing2_Backwater_Slope_cm_km", 0.35**2),
        ("slope_corridor_raw_cm_km", "Corridor_10_55km_Slope_cm_km", 0.30**2),
    ]:
        st_loyo, oof_s = evaluate_cv(slopes, target_col, slope_specs, cv_mode="loyo", r_swot=r_sw, r_atl13_base=r_sw * 2)
        st_loyo["target"] = target_label
        slope_tables.append(st_loyo)
        st_roll, _ = evaluate_cv(
            slopes, target_col, slope_specs, cv_mode="rolling", rolling_test_years=(2025, 2026), r_swot=r_sw, r_atl13_base=r_sw * 2
        )
        st_roll["target"] = target_label
        slope_tables.append(st_roll)

        for mname in ("B0_FlatLake", "M1_Harmonic_DOY", "M2d_CatchmentEns_30d", "M2e_Combined_30d", "M3c_Combined_30d_Kalman"):
            d = oof_s[mname].copy()
            d["target"] = target_label
            d["model"] = mname
            d["is_low_stage"] = (d["stage_ft"] < 93.5).astype(int)
            slope_oof_rows.append(
                d[["target", "model", "date", "year", "is_low_stage", "y_true", "y_pred", "y0_fold", "lo90", "hi90", "lo95", "hi95"]]
            )

    slope_all_df = pd.concat(slope_tables, ignore_index=True)
    slope_all_df.to_csv(RES / "table_loyo_and_rolling_slopes.csv", index=False)
    pd.concat(slope_oof_rows, ignore_index=True).to_csv(RES / "oof_loyo_slopes.csv", index=False)

    # -----------------------------------------------------------------------
    # 4. Export Portable, BPDB-Free Operational Model Artifact
    # -----------------------------------------------------------------------
    bundle = fit_export_operational_model(prim, slopes, hyps)
    with open(RES / "trained_operational_model.json", "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)

    # -----------------------------------------------------------------------
    # Print concise quantitative summary
    # -----------------------------------------------------------------------
    print(f"\n================ LOYO WING 2 HEAD (n={n_loyo}, 2020-2026) ================")
    cols_show = ["model", "rmse", "rmse_ft", "mae", "r2", "rmse_dd", "cov90", "cov95", "width90_ft"]
    print(loyo_head_tbl[cols_show].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print(f"\n================ ROLLING-FORWARD WING 2 HEAD (2024-2026, n={n_roll}) ================")
    print(roll_head_tbl[cols_show].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print(f"\n================ ALERT SKILL & STORAGE REDUCTION (LOYO n={n_loyo}) ================")
    d_loyo = dec_df[dec_df["cv_mode"] == loyo_cv_lbl][
        ["model", "watch_1ft_pod", "watch_1ft_far", "watch_1ft_csi", "advisory_2ft_pod", "advisory_2ft_far", "storage_mae_dd_Mm3", "storage_err_red_dd_pct"]
    ]
    print(d_loyo.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print(f"\n================ LOYO DYNAMIC SLOPES (n={len(slopes)} SWOT DUAL-TILE) ================")
    sl_loyo = slope_all_df[slope_all_df["cv_mode"] == "loyo"][["target", "model", "rmse", "mae", "r2", "cov90", "cov95"]]
    print(sl_loyo.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()

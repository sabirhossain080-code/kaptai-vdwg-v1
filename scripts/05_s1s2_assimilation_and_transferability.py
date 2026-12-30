#!/usr/bin/env python3
"""
Step 05: Sentinel-1/2 Area-Inverted Assimilation Sensitivity & SWOT-Outage Gap Stress Test
Kaptai Lake Paper 2 — Virtual Dual-Wing Gauge & Operational Decision-Support System

Purpose (Environmental Modelling & Software Rigor):
Tests whether inverting Sentinel-1 VV and Sentinel-2 MNDWI water surface area (WSA) into
an auxiliary water-level proxy via training-fold hypsometry improves episodic Kalman
assimilation — both under normal SWOT/ATL13 cadence and under a 50% SWOT-outage stress test
(42-day altimetry gaps).

Strict Guardrails:
- Zero data leakage: all hypsometric inversion curves (linear & quadratic) and empirical
  proxy error variances R_S1S2 are fitted strictly inside each training fold.
- No absolute PWD-EGM2008 geodetic tie is claimed or used; all gauge-anchored area
  anomalies are strictly relative.
- Exports sanitized public summary CSVs (ZERO raw BPDB stage values).
"""

from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_DATA_ROOT = Path(os.environ["KAPTAI_DATA_DIR"]) if "KAPTAI_DATA_DIR" in os.environ else (
    ROOT / "data" if (ROOT / "data" / "processed" / "private_bpdb_overpass_targets.csv").exists() else ROOT.parent / "data"
)
RAW = _DATA_ROOT / "raw"
PROC = _DATA_ROOT / "processed"
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)

SEED = 42
M_TO_FT = 1.0 / 0.3048
WING1_GEE_KM2 = 161.48
WING2_GEE_KM2 = 170.55

# Import helpers cleanly from scripts/02_models_and_validation.py
_spec = importlib.util.spec_from_file_location("m02", ROOT / "scripts" / "02_models_and_validation.py")
m02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m02)


def load_primary_with_s1s2() -> pd.DataFrame:
    """Attach >=95%-coverage Sentinel-1 VV and Sentinel-2 MNDWI WSA columns to primary targets."""
    ov = pd.read_csv(PROC / "private_bpdb_overpass_targets.csv", parse_dates=["date"])
    prim = ov[ov["is_primary"] & ov["bpdb_matched"]].sort_values("date").reset_index(drop=True)

    wsa = pd.read_csv(RAW / "Kaptai_Track2_S1_S2_WSA_46dates_clean.csv", parse_dates=["swot_date"])
    w1 = wsa[wsa["wing_name"] == "Wing1_West_Dam"].rename(columns={"swot_date": "date"}).copy()
    w2 = wsa[wsa["wing_name"] == "Wing2_East_Main"].rename(columns={"swot_date": "date"}).copy()

    w1["w1_s1_area"] = np.where(w1["s1_valid_km2"] >= 0.95 * WING1_GEE_KM2, w1["s1_wsa_vv_km2"], np.nan)
    w1["w1_s2_area"] = np.where(w1["s2_clear_km2"] >= 0.95 * WING1_GEE_KM2, w1["s2_wsa_mndwi_km2"], np.nan)
    w2["w2_s1_area"] = np.where(w2["s1_valid_km2"] >= 0.95 * WING2_GEE_KM2, w2["s1_wsa_vv_km2"], np.nan)
    w2["w2_s2_area"] = np.where(w2["s2_clear_km2"] >= 0.95 * WING2_GEE_KM2, w2["s2_wsa_mndwi_km2"], np.nan)

    out = prim.merge(w1[["date", "w1_s1_area", "w1_s2_area"]], on="date", how="left").merge(
        w2[["date", "w2_s1_area", "w2_s2_area"]], on="date", how="left"
    )
    return out


def fit_and_invert_s1s2_proxies(
    tr: pd.DataFrame, te: pd.DataFrame
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, float]]:
    """Fit three strictly leak-free S1/S2 area-inversion proxies on training fold `tr`
    and apply them to both `tr` (for empirical variance R_S1S2) and `te` (out-of-sample):
      - dual_linear: (h_W2_inv - h_W1_inv) from W2 & W1 linear S1/S2 hypsometry (zero gauge used)
      - w2_linear_anom: dh0 + (A_W2_obs - A_W2_expected(stage_ft)) / slope_W2 (relative, datum-safe)
      - w2_quad_anom:   dh0 + (A_W2_obs - A_W2_quad(stage_ft)) / dA_dh_local (captures valley-wall curvature)
    """
    hi_tr = tr["stage_ft"] >= 93.5
    dh0 = float(np.median(tr.loc[hi_tr, "w2_minus_w1_m"])) if hi_tr.sum() >= 3 else float(np.median(tr["w2_minus_w1_m"]))

    def _fit_eval_sensor(a1_col: str, a2_col: str) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        # 1. Dual-wing linear hypsometry inversion: A_k = slope_k * h_k + ic_k -> h_inv = (A_k - ic_k) / slope_k
        v1 = tr[[a1_col, "w1_wse_m"]].dropna()
        v2 = tr[[a2_col, "w2_wse_m"]].dropna()
        dual_tr = np.full(len(tr), np.nan)
        dual_te = np.full(len(te), np.nan)
        if len(v1) >= 5 and len(v2) >= 5:
            s1, i1 = np.polyfit(v1["w1_wse_m"], v1[a1_col], 1)
            s2, i2 = np.polyfit(v2["w2_wse_m"], v2[a2_col], 1)
            if s1 > 1.0 and s2 > 1.0:
                dual_tr = (tr[a2_col].to_numpy() - i2) / s2 - (tr[a1_col].to_numpy() - i1) / s1
                dual_te = (te[a2_col].to_numpy() - i2) / s2 - (te[a1_col].to_numpy() - i1) / s1

        # 2. Single-wing W2 linear area anomaly relative to dam stage (fitted on ALL training dates with W2 area)
        v2s = tr[[a2_col, "stage_ft", "w2_wse_m"]].dropna()
        lin_tr = np.full(len(tr), np.nan)
        lin_te = np.full(len(te), np.nan)
        quad_tr = np.full(len(tr), np.nan)
        quad_te = np.full(len(te), np.nan)
        if len(v2s) >= 6:
            s2_m, _ = np.polyfit(v2s["w2_wse_m"], v2s[a2_col], 1)  # km2/m
            # Flat-lake expected W2 area given dam stage (fitted on high-stage training dates if >=5, else all)
            v2_hi = v2s[v2s["stage_ft"] >= 93.5]
            ref_df = v2_hi if len(v2_hi) >= 6 else v2s
            # Linear A_W2 vs stage_ft (slope anchored to physical s2_m * 0.3048 km2/ft so extrapolation is stable!)
            slope_ft = s2_m * 0.3048
            ic_lin = float(np.median(ref_df[a2_col] - slope_ft * ref_df["stage_ft"]))
            lin_tr = dh0 + (tr[a2_col].to_numpy() - (slope_ft * tr["stage_ft"].to_numpy() + ic_lin)) / s2_m
            lin_te = dh0 + (te[a2_col].to_numpy() - (slope_ft * te["stage_ft"].to_numpy() + ic_lin)) / s2_m

            # Quadratic A_W2(stage_ft) fitted across full training stage range (captures low-stage concavity)
            c2, c1, c0 = np.polyfit(v2s["stage_ft"], v2s[a2_col], 2)
            # Local derivative dA/dh (km2/m) = (2*c2*stage + c1) / 0.3048, floored at 4.0 km2/m
            dadh_tr = np.maximum(4.0, (2.0 * c2 * tr["stage_ft"].to_numpy() + c1) / 0.3048)
            dadh_te = np.maximum(4.0, (2.0 * c2 * te["stage_ft"].to_numpy() + c1) / 0.3048)
            a_exp_tr = c2 * tr["stage_ft"].to_numpy() ** 2 + c1 * tr["stage_ft"].to_numpy() + c0
            a_exp_te = c2 * te["stage_ft"].to_numpy() ** 2 + c1 * te["stage_ft"].to_numpy() + c0
            # Center residuals around training mean W2-W1 at matching stage
            quad_tr = dh0 + (tr[a2_col].to_numpy() - a_exp_tr) / dadh_tr
            quad_te = dh0 + (te[a2_col].to_numpy() - a_exp_te) / dadh_te

        return (
            {"dual_linear": dual_tr, "w2_linear_anom": lin_tr, "w2_quad_anom": quad_tr},
            {"dual_linear": dual_te, "w2_linear_anom": lin_te, "w2_quad_anom": quad_te},
        )

    s1_tr, s1_te = _fit_eval_sensor("w1_s1_area", "w2_s1_area")
    s2_tr, s2_te = _fit_eval_sensor("w1_s2_area", "w2_s2_area")

    # Fuse S1 and S2 when both valid (equal mean), else take whichever is valid
    tr_fused: Dict[str, np.ndarray] = {}
    te_fused: Dict[str, np.ndarray] = {}
    r_emp: Dict[str, float] = {}
    y_tr = tr["w2_minus_w1_m"].to_numpy(dtype=float)

    def _pair_mean(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        out = np.full(len(a), np.nan, dtype=float)
        both = (~np.isnan(a)) & (~np.isnan(b))
        only_a = (~np.isnan(a)) & np.isnan(b)
        only_b = np.isnan(a) & (~np.isnan(b))
        out[both] = 0.5 * (a[both] + b[both])
        out[only_a] = a[only_a]
        out[only_b] = b[only_b]
        return out

    for key in ("dual_linear", "w2_linear_anom", "w2_quad_anom"):
        tr_arr = _pair_mean(s1_tr[key], s2_tr[key])
        te_arr = _pair_mean(s1_te[key], s2_te[key])
        tr_fused[key] = tr_arr
        te_fused[key] = te_arr
        valid = ~np.isnan(tr_arr)
        if valid.sum() >= 4:
            r_emp[key] = float(np.mean((tr_arr[valid] - y_tr[valid]) ** 2))
        else:
            r_emp[key] = 1.0**2

    return tr_fused, te_fused, r_emp


def run_multisensor_kalman(
    dates: pd.Series,
    y_prior: np.ndarray,
    y_obs: np.ndarray,
    sensors: pd.Series,
    n_seg_min: np.ndarray,
    s1s2_proxy: np.ndarray,
    sigma_prior_vec: np.ndarray,
    tau_b: float,
    mode: str,
    r_swot: float = 0.07**2,
    r_atl13_base: float = 0.11**2,
    r_s1s2: float = 1.0**2,
    swot_keep_mask: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal multi-sensor Kalman bias filter supporting:
      - prior_only: no satellite updates
      - s1s2_only: assimilate S1/S2 proxy only (at dates where s1s2_proxy is valid)
      - swot_atl13: assimilate SWOT + ATL13 (respecting optional swot_keep_mask for gap stress test)
      - multisensor: assimilate SWOT + ATL13 (respecting swot_keep_mask) AND S1/S2 proxy when altimetry absent/coincident
    At every step i, prediction y_pred[i] is emitted BEFORE observing date i!
    """
    n = len(dates)
    y_pred = np.zeros(n, dtype=float)
    sd_pred = np.zeros(n, dtype=float)
    gains = np.full(n, np.nan, dtype=float)

    if mode == "prior_only":
        return y_prior.copy(), sigma_prior_vec.copy(), gains

    b = 0.0
    P = float(np.mean(sigma_prior_vec) ** 2)
    prev_dt = None

    for i in range(n):
        dt = pd.Timestamp(dates.iloc[i])
        q_var = float(sigma_prior_vec[i] ** 2)
        if prev_dt is None:
            b_pred = 0.0
            P_pred = q_var
        else:
            dd = max(0.0, float((dt - prev_dt).days))
            phi = math.exp(-dd / tau_b)
            b_pred = phi * b
            P_pred = (phi**2) * P + q_var * (1.0 - phi**2)

        # Strictly out-of-sample prediction BEFORE assimilating today's observation
        y_pred[i] = float(y_prior[i]) + b_pred
        sd_pred[i] = math.sqrt(max(1e-6, P_pred))

        # Decide which sensor(s) update the filter AFTER evaluation on date i
        sens = str(sensors.iloc[i])
        is_swot = "SWOT" in sens
        swot_avail = is_swot and (swot_keep_mask is None or bool(swot_keep_mask[i]))
        atl_avail = (not is_swot)
        s1s2_avail = not np.isnan(s1s2_proxy[i])

        b_cur, P_cur = b_pred, P_pred
        k_log = np.nan

        if mode in ("swot_atl13", "multisensor"):
            if swot_avail:
                K = P_cur / (P_cur + r_swot)
                nu = float(y_obs[i]) - (float(y_prior[i]) + b_cur)
                b_cur = b_cur + K * nu
                P_cur = (1.0 - K) * P_cur
                k_log = K
            elif atl_avail:
                nseg = float(n_seg_min[i]) if not np.isnan(n_seg_min[i]) else 10.0
                R_a = r_atl13_base * max(1.0, 30.0 / max(nseg, 5.0))
                K = P_cur / (P_cur + R_a)
                nu = float(y_obs[i]) - (float(y_prior[i]) + b_cur)
                b_cur = b_cur + K * nu
                P_cur = (1.0 - K) * P_cur
                k_log = K

        if mode == "s1s2_only" or (mode == "multisensor" and (not swot_avail) and (not atl_avail)):
            # Assimilate S1/S2 proxy (in multisensor mode, especially bridges masked SWOT outage dates!)
            if s1s2_avail:
                K = P_cur / (P_cur + r_s1s2)
                nu = float(s1s2_proxy[i]) - (float(y_prior[i]) + b_cur)
                b_cur = b_cur + K * nu
                P_cur = (1.0 - K) * P_cur
                k_log = K
        elif mode == "multisensor" and s1s2_avail and swot_avail:
            # Coincident sequential update with calibrated R_s1s2 (tests non-degradation under joint fusion)
            K = P_cur / (P_cur + r_s1s2)
            nu = float(s1s2_proxy[i]) - (float(y_prior[i]) + b_cur)
            b_cur = b_cur + K * nu
            P_cur = (1.0 - K) * P_cur

        b, P = b_cur, P_cur
        gains[i] = k_log
        prev_dt = dt

    return y_pred, sd_pred, gains


def main() -> None:
    df = load_primary_with_s1s2()
    cols = m02.get_feature_cols("ens", 30)  # Primary open catchment ensemble 30-day prior (M2d)
    years = sorted(df["year"].unique())

    # -----------------------------------------------------------------------
    # 1. Leak-free standalone accuracy audit of the 3 S1/S2 area-inversion proxies (LOYO)
    # -----------------------------------------------------------------------
    proxy_oof: Dict[str, List[Tuple[float, float, int]]] = {
        "dual_linear": [],
        "w2_linear_anom": [],
        "w2_quad_anom": [],
    }
    for yr in years:
        tr = df[df["year"] != yr].reset_index(drop=True)
        te = df[df["year"] == yr].reset_index(drop=True)
        _, te_p, _ = fit_and_invert_s1s2_proxies(tr, te)
        y_te = te["w2_minus_w1_m"].to_numpy(dtype=float)
        dd_te = (te["stage_ft"].to_numpy(dtype=float) < 93.5).astype(int)
        for k in proxy_oof:
            for obs, prd, dd in zip(y_te, te_p[k], dd_te):
                if not np.isnan(prd):
                    proxy_oof[k].append((obs, prd, dd))

    proxy_rows = []
    for k, vals in proxy_oof.items():
        arr = np.array(vals)
        obs, prd, dd = arr[:, 0], arr[:, 1], arr[:, 2].astype(bool)
        err = prd - obs
        r_corr = float(np.corrcoef(obs, prd)[0, 1]) if len(obs) > 2 else np.nan
        proxy_rows.append(
            {
                "proxy_formulation": k,
                "n_valid_s1s2_dates": int(len(obs)),
                "oof_rmse_m": float(np.sqrt(np.mean(err**2))),
                "oof_rmse_ft": float(np.sqrt(np.mean(err**2)) * M_TO_FT),
                "oof_mae_m": float(np.mean(np.abs(err))),
                "oof_bias_m": float(np.mean(err)),
                "oof_pearson_r": r_corr,
                "implied_r_ratio_vs_swot": float(np.mean(err**2) / (0.07**2)),
            }
        )
    proxy_df = pd.DataFrame(proxy_rows)
    proxy_df.to_csv(RES / "table_s1s2_proxy_accuracy.csv", index=False)

    # Pick lowest-RMSE proxy formulation for assimilation sensitivity (strictly empirical)
    best_proxy_key = proxy_df.sort_values("oof_rmse_m").iloc[0]["proxy_formulation"]

    # -----------------------------------------------------------------------
    # 2. Multi-Sensor Assimilation Sensitivity & 50% SWOT-Outage Gap Stress Test
    # -----------------------------------------------------------------------
    scenarios = [
        ("S0_Prior_Only_M2d", "prior_only", "calibrated", False),
        ("S1_S1S2_Only_CalibratedR", "s1s2_only", "calibrated", False),
        ("S2_S1S2_Only_NaiveLowR_0.15m", "s1s2_only", "naive_low", False),
        ("S3_SWOT_ATL13_Primary_M3b", "swot_atl13", "calibrated", False),
        ("S4_MultiSensor_SWOT_ATL13_S1S2_CalibratedR", "multisensor", "calibrated", False),
        ("S5_GapStress_50pctSWOT_Only", "swot_atl13", "calibrated", True),
        ("S6_GapStress_50pctSWOT_Plus_S1S2", "multisensor", "calibrated", True),
    ]

    n_loyo = int(len(df))
    n_roll = int(df["year"].isin([2024, 2025, 2026]).sum())
    summary_rows = []
    for cv_mode, fold_spec in [
        (f"LOYO_n{n_loyo}", [(yr, df["year"] != yr, df["year"] == yr) for yr in years]),
        (f"Rolling_2024_2026_n{n_roll}", [(yr, df["year"] < yr, df["year"] == yr) for yr in (2024, 2025, 2026)]),
    ]:
        for scen_name, mode, r_scheme, mask_half_swot in scenarios:
            recs = []
            gain_s1s2_list = []
            for yr, m_tr, m_te in fold_spec:
                tr = df[m_tr].reset_index(drop=True)
                te = df[m_te].reset_index(drop=True)
                X_tr = tr[cols].to_numpy(dtype=float)
                X_te = te[cols].to_numpy(dtype=float)
                y_tr = tr["w2_minus_w1_m"].to_numpy(dtype=float)
                y_te = te["w2_minus_w1_m"].to_numpy(dtype=float)
                st_tr = tr["stage_ft"].to_numpy(dtype=float)
                st_te = te["stage_ft"].to_numpy(dtype=float)

                yhat_te, inner_oof, scale_te, meta = m02.fit_predict_learner(
                    "ridge", X_tr, y_tr, X_te, tr["year"].to_numpy(), st_tr, st_te
                )
                tau_b, q90_k, q95_k = m02.tune_tau_b_on_training(
                    tr, inner_oof, "w2_minus_w1_m", meta["s_hi"], meta["s_lo"], 0.07**2, 0.11**2
                )
                tr_p, te_p, r_emp = fit_and_invert_s1s2_proxies(tr, te)
                r_use = r_emp[best_proxy_key] if r_scheme == "calibrated" else (0.15**2)

                # Deterministic 50% SWOT outage mask (drops every odd SWOT pass -> ~42-day altimetry gaps)
                def build_swot_mask(dframe: pd.DataFrame) -> np.ndarray:
                    if not mask_half_swot:
                        return np.ones(len(dframe), dtype=bool)
                    mask = np.ones(len(dframe), dtype=bool)
                    sw_idx = [idx for idx, s in enumerate(dframe["sensor"]) if "SWOT" in str(s)]
                    for k_i, idx in enumerate(sw_idx):
                        if k_i % 2 == 1:
                            mask[idx] = False
                    return mask

                if cv_mode.startswith("Rolling"):
                    comb = pd.concat([tr.sort_values("date"), te.sort_values("date")], ignore_index=True)
                    pr_tr = inner_oof[np.argsort(tr["date"].to_numpy())]
                    pr_all = np.concatenate([pr_tr, yhat_te])
                    px_tr = tr_p[best_proxy_key][np.argsort(tr["date"].to_numpy())]
                    px_all = np.concatenate([px_tr, te_p[best_proxy_key]])
                    st_all = comb["stage_ft"].to_numpy(dtype=float)
                    sig_all = np.where(st_all < 93.5, meta["s_lo"], meta["s_hi"])
                    sw_mask = build_swot_mask(comb)
                    yp_all, sd_all, g_all = run_multisensor_kalman(
                        comb["date"], pr_all, comb["w2_minus_w1_m"].to_numpy(dtype=float),
                        comb["sensor"], comb["n_seg_min"].to_numpy(dtype=float), px_all, sig_all,
                        tau_b, mode=mode, r_s1s2=r_use, swot_keep_mask=sw_mask
                    )
                    n_te = len(te)
                    yp, sd, gn = yp_all[-n_te:], sd_all[-n_te:], g_all[-n_te:]
                else:
                    sw_mask = build_swot_mask(te)
                    yp, sd, gn = run_multisensor_kalman(
                        te["date"], yhat_te, y_te, te["sensor"], te["n_seg_min"].to_numpy(dtype=float),
                        te_p[best_proxy_key], scale_te, tau_b, mode=mode, r_s1s2=r_use, swot_keep_mask=sw_mask
                    )

                if mode == "s1s2_only":
                    valid_g = gn[~np.isnan(gn)]
                    if len(valid_g) > 0:
                        gain_s1s2_list.extend(valid_g.tolist())

                q90_use = meta["q90"] if mode == "prior_only" else q90_k
                q95_use = meta["q95"] if mode == "prior_only" else q95_k
                recs.append(
                    pd.DataFrame(
                        {
                            "date": te["date"],
                            "stage_ft": st_te,
                            "y_true": y_te,
                            "y_pred": yp,
                            "lo90": yp - q90_use * sd,
                            "hi90": yp + q90_use * sd,
                            "lo95": yp - q95_use * sd,
                            "hi95": yp + q95_use * sd,
                            "r_s1s2_used": r_use,
                        }
                    )
                )

            oof = pd.concat(recs, ignore_index=True)
            met = m02.compute_metrics(
                oof["y_true"].to_numpy(), oof["y_pred"].to_numpy(),
                oof["lo90"].to_numpy(), oof["hi90"].to_numpy(),
                oof["lo95"].to_numpy(), oof["hi95"].to_numpy(),
                oof["stage_ft"].to_numpy(),
            )
            met["cv_mode"] = cv_mode
            met["scenario"] = scen_name
            met["proxy_used"] = best_proxy_key
            met["rmse_ft"] = met["rmse"] * M_TO_FT
            met["mae_ft"] = met["mae"] * M_TO_FT
            met["mean_r_s1s2_sd_m"] = float(np.sqrt(oof["r_s1s2_used"].mean()))
            met["mean_kalman_gain_s1s2"] = float(np.mean(gain_s1s2_list)) if gain_s1s2_list else np.nan
            summary_rows.append(met)

    sens_df = pd.DataFrame(summary_rows)
    sens_df.to_csv(RES / "table_s1s2_assimilation_sensitivity.csv", index=False)

    print("=== S1/S2 AREA-INVERSION PROXY STANDALONE LOYO ACCURACY ===")
    print(proxy_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nBest empirical proxy selected for Kalman sensitivity: {best_proxy_key}")

    print("\n=== S1/S2 ASSIMILATION & 50% SWOT-GAP STRESS TEST ===")
    show = ["cv_mode", "scenario", "rmse", "rmse_ft", "mae", "r2", "rmse_dd", "cov90", "cov95", "mean_r_s1s2_sd_m", "mean_kalman_gain_s1s2"]
    print(sens_df[show].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()

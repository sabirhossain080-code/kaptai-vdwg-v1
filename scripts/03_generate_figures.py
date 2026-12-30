#!/usr/bin/env python3
"""
Step 03: Publication-Quality Figures (300 DPI, Serif Typography, Okabe-Ito Colorblind-Safe Palette)
Kaptai Lake Paper 2 — Virtual Dual-Wing Gauge & Operational Decision-Support System

Generates 4 publication figures in results/figures/:
- Fig1_Model_Hierarchy_LOYO_and_Rolling.png:
    Baseline 0 -> Model 1 -> Model 2 (Dam vs. Catchment 15d/30d) -> Model 3 (Kalman)
    RMSE (ft & m), R^2, and 90%/95% Prediction-Interval Coverage.
- Fig2_Virtual_DualWing_TimeSeries_2020_2026.png:
    Out-of-sample 2020-2026 Advisory Wing 2 Excess Head (native ft PWD above normal baseline)
    with calibrated 90%/95% bands, SWOT/ATL13 observations, and Watch (1 ft) / Advisory (2 ft) lines.
- Fig3_Dynamic_WaterSurface_Slope_and_Profile.png:
    LOYO observed vs. predicted Subalong Constriction Gradient & 10-55 km Corridor Slope (cm/km),
    plus reconstructed 0-60 km longitudinal profile comparison (dry vs. wet drawdown).
- Fig4_Alert_Skill_and_DualWing_Storage_Reduction.png:
    Watch/Advisory alert skill (POD, FAR, CSI) and Dual-Wing Live-Storage MAE reduction (Mm^3)
    using audited Sentinel-1/2 hypsometry relative to Baseline 0.

Note: Zero raw BPDB absolute stage values are plotted or leaked in public figures;
all operational stage axes display relative excess head (ft PWD above flat-lake baseline).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path(__file__).resolve().parents[1]
_DATA_ROOT = Path(os.environ["KAPTAI_DATA_DIR"]) if "KAPTAI_DATA_DIR" in os.environ else (
    ROOT / "data" if (ROOT / "data" / "raw" / "Test1_Longitudinal_1km_Bins.csv").exists() else ROOT.parent / "data"
)
RAW = _DATA_ROOT / "raw"
RES = ROOT / "results"
FIG_DIR = RES / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

M_TO_FT = 1.0 / 0.3048

# Okabe-Ito colorblind-safe palette
OI = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#6E6E6E",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def fig1_model_hierarchy() -> None:
    loyo = pd.read_csv(RES / "table_loyo_wing2_head.csv")
    roll = pd.read_csv(RES / "table_rolling_wing2_head.csv")

    selected = [
        ("B0_FlatLake", "B0: Flat Lake\n(Status Quo)"),
        ("M1_Harmonic_DOY", "M1: Seasonal\nHarmonic"),
        ("M1b_StageOnly", "M1b: Dam Stage\nOnly (No Rain)"),
        ("M2a_DamRain_30d", "M2a: Dam Gauge\n+ Dam Rain (30d)"),
        ("M2b_ERA5_Catchment_30d", "M2b: Dam Gauge +\nERA5 Catchment (30d)"),
        ("M2d_CatchmentEns_30d", "M2d: Dam Gauge +\nCatchment Ens. (30d)"),
        ("M3a_ERA5_30d_Kalman", "M3a: ERA5 (30d)\n+ Satellite Kalman"),
        ("M3b_CatchmentEns_30d_Kalman", "M3b: Catchment Ens.\n+ Satellite Kalman"),
    ]
    keys = [k for k, _ in selected]
    labels = [lbl for _, lbl in selected]

    l_sub = loyo.set_index("model").loc[keys]
    r_sub = roll.set_index("model").loc[keys]

    n_loyo = int(loyo["n"].iloc[0])
    n_roll = int(roll["n"].iloc[0])

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 5.0), constrained_layout=True)
    y_pos = np.arange(len(keys))
    h = 0.36

    # Panel A: RMSE (ft)
    ax = axes[0]
    ax.barh(y_pos - h / 2, l_sub["rmse_ft"], height=h, color=OI["blue"], label=f"LOYO (2020–2026, n={n_loyo})")
    ax.barh(y_pos + h / 2, r_sub["rmse_ft"], height=h, color=OI["orange"], label=f"Rolling-Forward (2024–2026, n={n_roll})")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Out-of-Sample RMSE on W2 − W1 (ft)")
    ax.set_title("(a) Point Prediction Error (RMSE)")
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    for i, (lv, rv) in enumerate(zip(l_sub["rmse_ft"], r_sub["rmse_ft"])):
        ax.text(lv + 0.02, i - h / 2, f"{lv:.2f}", va="center", fontsize=8, color=OI["blue"])
        ax.text(rv + 0.02, i + h / 2, f"{rv:.2f}", va="center", fontsize=8, color="#A86500")
    ax.set_xlim(0, 1.45)
    ax.set_ylim(len(keys) - 0.1, -0.75)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, bbox_to_anchor=(1.0, -0.02), fontsize=7.8)

    # Panel B: R^2
    ax = axes[1]
    ax.barh(y_pos - h / 2, l_sub["r2"], height=h, color=OI["green"], label=f"LOYO (n={n_loyo})")
    ax.barh(y_pos + h / 2, r_sub["r2"], height=h, color=OI["sky"], label=f"Rolling-Forward (n={n_roll})")
    ax.axvline(0.0, color=OI["black"], linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([""] * len(keys))
    ax.invert_yaxis()
    ax.set_xlabel("Out-of-Sample Variance Explained ($R^2$)")
    ax.set_title("(b) Predictive Skill ($R^2$)")
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    for i, (lv, rv) in enumerate(zip(l_sub["r2"], r_sub["r2"])):
        ax.text(max(lv, 0) + 0.02, i - h / 2, f"{lv:+.2f}", va="center", fontsize=8)
        ax.text(max(rv, 0) + 0.02, i + h / 2, f"{rv:+.2f}", va="center", fontsize=8)
    ax.set_xlim(-0.45, 1.02)
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=7.8)

    # Panel C: Empirical 90% & 95% PI Coverage (LOYO)
    ax = axes[2]
    cov_keys = keys[1:]
    c_pos = np.arange(len(cov_keys))
    l_cov = loyo.set_index("model").loc[cov_keys]
    ax.plot(l_cov["cov90"] * 100, c_pos, "o-", color=OI["blue"], linewidth=1.8, markersize=6, label="Empirical 90% Coverage")
    ax.plot(l_cov["cov95"] * 100, c_pos, "s-", color=OI["vermilion"], linewidth=1.8, markersize=6, label="Empirical 95% Coverage")
    ax.axvline(90.0, color=OI["blue"], linestyle="--", linewidth=1.0, alpha=0.7)
    ax.axvline(95.0, color=OI["vermilion"], linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_yticks(c_pos)
    ax.set_yticklabels([lbl.replace("\n", " ") for lbl in labels[1:]], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Empirical LOYO Coverage (%)")
    ax.set_title("(c) Uncertainty Calibration (Conformal UQ)")
    ax.set_xlim(75, 102)
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    ax.legend(loc="lower left", frameon=True)

    fig.savefig(FIG_DIR / "Fig1_Model_Hierarchy_LOYO_and_Rolling.png", bbox_inches="tight")
    plt.close(fig)


def fig2_timeseries_uq() -> None:
    oof = pd.read_csv(RES / "oof_loyo_wing2_head.csv", parse_dates=["date"])
    m3 = oof[oof["model"] == "M3b_CatchmentEns_30d_Kalman"].sort_values("date").copy()
    m2 = oof[oof["model"] == "M2d_CatchmentEns_30d"].sort_values("date").copy()

    # Convert to datum-safe excess head above fold-trained non-drawdown baseline (ft PWD relative)
    for d in (m3, m2):
        d["obs_exc_ft"] = (d["y_true"] - d["y0_fold"]) * M_TO_FT
        d["pred_exc_ft"] = (d["y_pred"] - d["y0_fold"]) * M_TO_FT
        d["lo90_exc_ft"] = (d["lo90"] - d["y0_fold"]) * M_TO_FT
        d["hi90_exc_ft"] = (d["hi90"] - d["y0_fold"]) * M_TO_FT
        d["lo95_exc_ft"] = (d["lo95"] - d["y0_fold"]) * M_TO_FT
        d["hi95_exc_ft"] = (d["hi95"] - d["y0_fold"]) * M_TO_FT

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.0, 7.2), gridspec_kw={"height_ratios": [1.5, 1.0]}, constrained_layout=True)

    # Panel A: Full 2020-2026 LOYO time series (excess ft PWD)
    ax1.fill_between(m3["date"], m3["lo95_exc_ft"], m3["hi95_exc_ft"], color=OI["sky"], alpha=0.22, label="M3b 95% Conformal PI")
    ax1.fill_between(m3["date"], m3["lo90_exc_ft"], m3["hi90_exc_ft"], color=OI["blue"], alpha=0.25, label="M3b 90% Conformal PI")
    ax1.plot(m2["date"], m2["pred_exc_ft"], "--", color=OI["gray"], linewidth=1.1, alpha=0.85, label="M2d Prior (30d Catchment Rain + Dam Gauge)")
    ax1.plot(m3["date"], m3["pred_exc_ft"], "-", color=OI["blue"], linewidth=1.8, label="M3b Posterior (+ Episodic Satellite Kalman)")

    sw = m3[m3["sensor"] == "SWOT_Raster"]
    at = m3[m3["sensor"] == "ATL13_v007"]
    ax1.scatter(sw["date"], sw["obs_exc_ft"], s=34, color=OI["vermilion"], edgecolor="white", linewidth=0.5, zorder=5, label=f"Observed SWOT Version D (n={len(sw)})")
    ax1.scatter(at["date"], at["obs_exc_ft"], s=38, marker="^", color=OI["green"], edgecolor="white", linewidth=0.5, zorder=5, label=f"Observed ICESat-2 ATL13 v007 (n={len(at)})")

    ax1.axhline(0.0, color=OI["black"], linewidth=0.8)
    ax1.axhline(1.0, color=OI["orange"], linestyle=":", linewidth=1.2, label="Watch Threshold (+1.0 ft)")
    ax1.axhline(2.0, color=OI["vermilion"], linestyle="-.", linewidth=1.2, label="Advisory Threshold (+2.0 ft)")
    ax1.set_ylabel("Upstream Wing 2 Excess Head\n(ft above normal baseline)")
    ax1.set_title("(a) Out-of-Sample (LOYO) Advisory Wing 2 Excess Head & Uncertainty Bands (2020–2026; Native ft PWD Relative)")
    ax1.legend(ncol=3, loc="upper left", frameon=True, fontsize=8)
    ax1.grid(alpha=0.22, linestyle="--")
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # Panel B: Zoom on SWOT era (2024-2026) Rolling-Forward CV
    roll = pd.read_csv(RES / "oof_rolling_wing2_head.csv", parse_dates=["date"])
    r3 = roll[roll["model"] == "M3b_CatchmentEns_30d_Kalman"].sort_values("date").copy()
    r3["obs_exc_ft"] = (r3["y_true"] - r3["y0_fold"]) * M_TO_FT
    r3["pred_exc_ft"] = (r3["y_pred"] - r3["y0_fold"]) * M_TO_FT
    r3["lo90_exc_ft"] = (r3["lo90"] - r3["y0_fold"]) * M_TO_FT
    r3["hi90_exc_ft"] = (r3["hi90"] - r3["y0_fold"]) * M_TO_FT

    r3_err = r3["y_pred"].to_numpy() - r3["y_true"].to_numpy()
    r3_rmse_ft = float(np.sqrt(np.mean(r3_err**2)) * M_TO_FT)
    r3_r2 = float(1.0 - np.sum(r3_err**2) / np.sum((r3["y_true"].to_numpy() - r3["y_true"].mean()) ** 2))

    ax2.fill_between(r3["date"], r3["lo90_exc_ft"], r3["hi90_exc_ft"], color=OI["blue"], alpha=0.22, label="Rolling M3b (Catchment Ens. 30d + Kalman) 90% PI")
    ax2.plot(
        r3["date"],
        r3["pred_exc_ft"],
        "-o",
        color=OI["blue"],
        linewidth=1.6,
        markersize=3.5,
        label=f"Rolling-Forward Prediction (RMSE = {r3_rmse_ft:.2f} ft, R² = {r3_r2:.2f})",
    )
    ax2.scatter(r3["date"], r3["obs_exc_ft"], s=32, color=OI["vermilion"], zorder=5, label=f"Observed Satellite Excess Head (n={len(r3)})")
    ax2.axhline(1.0, color=OI["orange"], linestyle=":", linewidth=1.1)
    ax2.axhline(2.0, color=OI["vermilion"], linestyle="-.", linewidth=1.1)
    ax2.axhline(0.0, color=OI["black"], linewidth=0.8)
    ax2.set_ylim(-1.1, 4.9)
    ax2.set_ylabel("Wing 2 Excess Head (ft)")
    ax2.set_xlabel("Date (Strictly Chronological Out-of-Sample Evaluation)")
    ax2.set_title("(b) Rolling-Forward Operational Validation (2024–2026; Train ≤ Year−1, Test = Year)")
    ax2.legend(loc="upper center", frameon=True, framealpha=0.95, fontsize=8.3)
    ax2.grid(alpha=0.22, linestyle="--")
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    fig.savefig(FIG_DIR / "Fig2_Virtual_DualWing_TimeSeries_UQ.png", bbox_inches="tight")
    plt.close(fig)


def fig3_slopes_and_profile() -> None:
    soof = pd.read_csv(RES / "oof_loyo_slopes.csv", parse_dates=["date"])
    with open(RES / "trained_operational_model.json", "r", encoding="utf-8") as f:
        bundle = json.load(f)
    bins = pd.read_csv(RAW / "Test1_Longitudinal_1km_Bins.csv", parse_dates=["date"])

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), constrained_layout=True)

    # Panel A: Subalong Constriction Gradient (cm/km)
    ax = axes[0]
    sub = soof[(soof["target"] == "Subalong_Constriction_Grad_cm_km") & (soof["model"] == "M3c_Combined_30d_Kalman")].copy()
    sub["obs_dyn"] = sub["y_true"] - sub["y0_fold"]
    sub["pred_dyn"] = sub["y_pred"] - sub["y0_fold"]
    dd = sub["is_low_stage"] == 1
    ax.scatter(sub.loc[~dd, "obs_dyn"], sub.loc[~dd, "pred_dyn"], color=OI["sky"], edgecolor=OI["blue"], s=36, label="High Stage (≥93.5 ft)")
    ax.scatter(sub.loc[dd, "obs_dyn"], sub.loc[dd, "pred_dyn"], color=OI["vermilion"], edgecolor="white", s=46, marker="D", label="Low Stage (<93.5 ft)")
    lims = [-5, 30]
    ax.plot(lims, lims, "k--", linewidth=1.0, alpha=0.7)
    r2_val = 1.0 - np.sum((sub["pred_dyn"] - sub["obs_dyn"])**2) / np.sum((sub["obs_dyn"] - sub["obs_dyn"].mean())**2)
    rmse_val = np.sqrt(np.mean((sub["pred_dyn"] - sub["obs_dyn"])**2))
    ax.text(0.05, 0.88, f"LOYO n = {len(sub)}\nRMSE = {rmse_val:.2f} cm/km\nR² = {r2_val:.2f}", transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc"), fontsize=8.5)
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("Observed Dynamic Subalong Gradient (cm/km)")
    ax.set_ylabel("Predicted Dynamic Gradient (cm/km)")
    ax.set_title("(a) Subalong Narrows Gradient (4.5 km)")
    ax.legend(loc="lower right", frameon=True, fontsize=8)
    ax.grid(alpha=0.25, linestyle="--")

    # Panel B: Full Reservoir Corridor Slope (10-55 km)
    ax = axes[1]
    cor = soof[(soof["target"] == "Corridor_10_55km_Slope_cm_km") & (soof["model"] == "M3c_Combined_30d_Kalman")].copy()
    cor["obs_dyn"] = cor["y_true"] - cor["y0_fold"]
    cor["pred_dyn"] = cor["y_pred"] - cor["y0_fold"]
    dd = cor["is_low_stage"] == 1
    ax.scatter(cor.loc[~dd, "obs_dyn"], cor.loc[~dd, "pred_dyn"], color=OI["sky"], edgecolor=OI["blue"], s=36, label="High Stage")
    ax.scatter(cor.loc[dd, "obs_dyn"], cor.loc[dd, "pred_dyn"], color=OI["vermilion"], edgecolor="white", s=46, marker="D", label="Low Stage")
    lims2 = [-1.0, 5.6]
    ax.plot(lims2, lims2, "k--", linewidth=1.0, alpha=0.7)
    r2_c = 1.0 - np.sum((cor["pred_dyn"] - cor["obs_dyn"])**2) / np.sum((cor["obs_dyn"] - cor["obs_dyn"].mean())**2)
    rmse_c = np.sqrt(np.mean((cor["pred_dyn"] - cor["obs_dyn"])**2))
    ax.text(0.05, 0.88, f"LOYO n = {len(cor)}\nRMSE = {rmse_c:.2f} cm/km\nR² = {r2_c:.2f}", transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc"), fontsize=8.5)
    ax.set_xlim(lims2); ax.set_ylim(lims2)
    ax.set_xlabel("Observed Dynamic Corridor Slope (cm/km)")
    ax.set_ylabel("Predicted Dynamic Slope (cm/km)")
    ax.set_title("(b) Reservoir Corridor Slope (10–55 km)")
    ax.grid(alpha=0.25, linestyle="--")

    # Panel C: Reconstructed 0-50 km Dynamic Longitudinal Water-Surface Profile (ft above dam)
    ax = axes[2]
    shape = bundle["longitudinal_dynamic_shape_norm"]
    kms = np.array(sorted(int(k) for k in shape.keys() if 0 <= int(k) <= 50))
    s_norm = np.array([shape[str(k)] for k in kms])
    nondd_med = bins[~bins["is_dd"].astype(bool)].groupby("km")["dwse"].median()

    # Compare observed vs reconstructed on wet peak (2026-06-04) & moderate dry drawdown (2025-05-03)
    oof_h = pd.read_csv(RES / "oof_loyo_wing2_head.csv", parse_dates=["date"])
    m3_h = oof_h[oof_h["model"] == "M3c_Combined_30d_Kalman"].set_index("date")
    for dt_str, col, lbl in [
        ("2026-06-04", OI["vermilion"], "Peak Wet Drawdown (4 Jun 2026)"),
        ("2025-05-03", OI["blue"], "Dry Drawdown (3 May 2025)"),
    ]:
        dt = pd.Timestamp(dt_str)
        obs_prof = bins[bins["date"] == dt].set_index("km")["dwse"]
        obs_dyn_ft = ((obs_prof - nondd_med).reindex(kms)) * M_TO_FT
        pred_exc_ft = (m3_h.loc[dt, "y_pred"] - m3_h.loc[dt, "y0_fold"]) * M_TO_FT
        ax.plot(kms, obs_dyn_ft, "o", markersize=3.2, color=col, alpha=0.55)
        ax.plot(kms, pred_exc_ft * s_norm, "-", color=col, linewidth=2.2, label=f"{lbl} (pred)")
    ax.axvspan(25.3, 29.8, color=OI["orange"], alpha=0.18, label="Subalong Narrows (25.3–29.8 km)")
    ax.axhline(0.0, color=OI["black"], linewidth=0.8, linestyle="--")
    ax.set_xlim(0, 50)
    ax.set_xlabel("Distance North of Kaptai Dam (km)")
    ax.set_ylabel("Dynamic Elevation Excess vs. Dam (ft)")
    ax.set_title("(c) Reconstructed 0–50 km Dynamic Profile")
    ax.legend(loc="upper left", frameon=True, fontsize=7.5)
    ax.grid(alpha=0.25, linestyle="--")

    fig.savefig(FIG_DIR / "Fig3_Dynamic_WaterSurface_Slope_and_Profile.png", bbox_inches="tight")
    plt.close(fig)


def fig4_alert_and_storage() -> None:
    dec = pd.read_csv(RES / "table_alert_skill_and_storage.csv")
    d = dec[dec["cv_mode"].astype(str).str.startswith("LOYO")].set_index("model")

    keys = [
        ("B0_FlatLake", "B0: Flat Lake"),
        ("M1_Harmonic_DOY", "M1: Harmonic"),
        ("M1b_StageOnly", "M1b: Stage Only"),
        ("M2a_DamRain_30d", "M2a: Dam Rain (30d)"),
        ("M2b_ERA5_Catchment_30d", "M2b: ERA5 (30d)"),
        ("M2d_CatchmentEns_30d", "M2d: Catch. Ens."),
        ("M3a_ERA5_30d_Kalman", "M3a: ERA5+Kalman"),
        ("M3b_CatchmentEns_30d_Kalman", "M3b: Ens.+Kalman"),
    ]
    k_ids = [k for k, _ in keys]
    k_lbls = [lbl for _, lbl in keys]
    sub = d.loc[k_ids]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7), constrained_layout=True)
    x = np.arange(len(k_ids))
    w = 0.26

    # Panel A: Alert skill (Watch >=1 ft & Advisory >=2 ft)
    ax1.bar(x - w, sub["watch_1ft_pod"], width=w, color=OI["blue"], label="Watch (≥1 ft) Hit Rate (POD)")
    ax1.bar(x, sub["watch_1ft_csi"], width=w, color=OI["green"], label="Watch (≥1 ft) CSI")
    ax1.bar(x + w, sub["advisory_2ft_pod"], width=w, color=OI["vermilion"], label="Advisory (≥2 ft) Hit Rate (POD)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(k_lbls, rotation=24, ha="right")
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("Skill Score (0–1)")
    ax1.set_title("(a) Out-of-Sample Drawdown Decoupling Alert Skill (LOYO)")
    ax1.legend(loc="upper left", frameon=True, fontsize=8)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: Drawdown Dual-Wing Live Storage Error (Mm^3)
    bars = ax2.bar(x, sub["storage_mae_dd_Mm3"], width=0.55, color=[OI["gray"], OI["orange"], OI["purple"], OI["sky"], OI["sky"], OI["blue"], OI["green"], OI["green"]])
    # Add S1-S2 range error bars
    yerr_lo = np.maximum(0.0, sub["storage_mae_dd_Mm3"] - sub["storage_mae_dd_s1_Mm3"])
    yerr_hi = np.maximum(0.0, sub["storage_mae_dd_s2_Mm3"] - sub["storage_mae_dd_Mm3"])
    ax2.errorbar(x, sub["storage_mae_dd_Mm3"], yerr=[yerr_lo, yerr_hi], fmt="none", ecolor="black", elinewidth=1.2, capsize=3)
    for i, (val, red) in enumerate(zip(sub["storage_mae_dd_Mm3"], sub["storage_err_red_dd_pct"])):
        txt = f"{val:.1f} Mm³" if i == 0 else f"{val:.1f}\n(−{red:.0f}%)"
        ax2.text(i, val + 2.2, txt, ha="center", va="bottom", fontsize=7.8, fontweight="bold" if i >= 6 else "normal")
    ax2.set_xticks(x)
    ax2.set_xticklabels(k_lbls, rotation=24, ha="right")
    ax2.set_ylim(0, 62)
    ax2.set_ylabel("Drawdown Wing 2 Storage MAE (Mm³)\n[Bars: S1–S2 Hypsometry Range]")
    ax2.set_title("(b) Dual-Wing Live-Storage Error Reduction vs. Flat Lake")
    ax2.grid(axis="y", alpha=0.25, linestyle="--")

    fig.savefig(FIG_DIR / "Fig4_Alert_Skill_and_DualWing_Storage_Reduction.png", bbox_inches="tight")
    plt.close(fig)


def fig5_s1s2_sensitivity() -> None:
    sens_path = RES / "table_s1s2_assimilation_sensitivity.csv"
    prox_path = RES / "table_s1s2_proxy_accuracy.csv"
    if not (sens_path.exists() and prox_path.exists()):
        return

    sens = pd.read_csv(sens_path)
    prox = pd.read_csv(prox_path)
    n_loyo = int(pd.read_csv(RES / "table_loyo_wing2_head.csv")["n"].iloc[0])
    n_roll = int(pd.read_csv(RES / "table_rolling_wing2_head.csv")["n"].iloc[0])

    order = [
        ("S0_Prior_Only_M2d", "S0: Prior Only\n(M2d, No Sat.)"),
        ("S1_S1S2_Only_CalibratedR", "S1: S1/S2 Only\n(Calibrated R)"),
        ("S2_S1S2_Only_NaiveLowR_0.15m", "S2: S1/S2 Only\n(Naive Low R=0.15m)"),
        ("S3_SWOT_ATL13_Primary_M3b", "S3: SWOT + ATL13\n(Primary M3b)"),
        ("S4_MultiSensor_SWOT_ATL13_S1S2_CalibratedR", "S4: SWOT + ATL13\n+ S1/S2 (Calib. R)"),
        ("S5_GapStress_50pctSWOT_Only", "S5: 50% SWOT Outage\n(42-d Gaps Only)"),
        ("S6_GapStress_50pctSWOT_Plus_S1S2", "S6: 50% SWOT Outage\n+ S1/S2 (Calib. R)"),
    ]
    keys = [k for k, _ in order]
    lbls = [l for _, l in order]

    loyo = sens[sens["cv_mode"].astype(str).str.startswith("LOYO")].set_index("scenario").loc[keys]
    roll = sens[sens["cv_mode"].astype(str).str.startswith("Rolling")].set_index("scenario").loc[keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.35, 1.0]}, constrained_layout=True)

    # Panel A: RMSE across assimilation sensitivity & SWOT-outage stress tests
    y = np.arange(len(keys))
    h = 0.36
    colors_l = [OI["gray"], OI["sky"], OI["vermilion"], OI["green"], OI["green"], OI["blue"], OI["blue"]]
    colors_r = ["#A0A0A0", "#90D0F0", "#F09060", "#5CC5A6", "#5CC5A6", "#66A3D2", "#66A3D2"]
    ax1.barh(y - h / 2, loyo["rmse_ft"], height=h, color=colors_l, edgecolor="none", label=f"LOYO (2020–2026, n={n_loyo})")
    ax1.barh(y + h / 2, roll["rmse_ft"], height=h, color=colors_r, edgecolor="black", linewidth=0.4, hatch="//", label=f"Rolling (2024–2026, n={n_roll})")
    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Out-of-Sample RMSE on W2 − W1 (ft)")
    ax1.set_title("(a) Multi-Sensor Assimilation Sensitivity & 50% SWOT-Outage Stress Test")
    ax1.grid(axis="x", alpha=0.25, linestyle="--")
    for i, (lv, rv, r2l) in enumerate(zip(loyo["rmse_ft"], roll["rmse_ft"], loyo["r2"])):
        ax1.text(lv + 0.02, i - h / 2, f"{lv:.2f} ft (R²={r2l:+.2f})", va="center", fontsize=7.6)
        ax1.text(rv + 0.02, i + h / 2, f"{rv:.2f} ft", va="center", fontsize=7.6, color="#444444")
    ax1.set_xlim(0, 1.72)
    ax1.legend(loc="lower right", frameon=True, fontsize=8)

    # Panel B: Measurement / Inversion Error SD comparison (Log scale)
    src_labels = [
        "SWOT Version D\n(Direct Altimetry)",
        "ICESat-2 ATL13 v007\n(Direct Lidar)",
        "Model 2d Prior\n(30d Rain + Gauge)",
        "S1/S2 W2 Linear\nArea Inversion",
        "S1/S2 W2 Quad.\nArea Inversion",
        "S1/S2 Dual-Wing\nArea Inversion",
    ]
    p_map = prox.set_index("proxy_formulation")["oof_rmse_m"].to_dict()
    sd_vals = [
        0.07,
        0.11,
        float(loyo.loc["S0_Prior_Only_M2d", "rmse"]),
        float(p_map["w2_linear_anom"]),
        float(p_map["w2_quad_anom"]),
        float(p_map["dual_linear"]),
    ]
    bar_cols = [OI["green"], OI["blue"], OI["orange"], OI["vermilion"], OI["vermilion"], OI["purple"]]
    x2 = np.arange(len(src_labels))
    ax2.bar(x2, sd_vals, width=0.58, color=bar_cols, edgecolor="black", linewidth=0.4)
    ax2.set_yscale("log")
    ax2.set_ylim(0.04, 3.8)
    ax2.axhline(float(loyo.loc["S0_Prior_Only_M2d", "rmse"]), color=OI["orange"], linestyle="--", linewidth=1.1, alpha=0.8)
    for i, v in enumerate(sd_vals):
        ax2.text(i, v * 1.12, f"{v:.2f} m", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(src_labels, rotation=24, ha="right", fontsize=8)
    ax2.set_ylabel("Observation / Prediction Error SD (m, log scale)")
    ax2.set_title("(b) Sensor Precision Gap: Direct Altimetry vs. Area Inversion")
    ax2.grid(axis="y", which="both", alpha=0.22, linestyle="--")

    fig.savefig(FIG_DIR / "Fig5_S1S2_Assimilation_Sensitivity_and_GapStress.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    fig1_model_hierarchy()
    fig2_timeseries_uq()
    fig3_slopes_and_profile()
    fig4_alert_and_storage()
    fig5_s1s2_sensitivity()
    print("Generated publication-grade 300-DPI figures in:", FIG_DIR)
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"  {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

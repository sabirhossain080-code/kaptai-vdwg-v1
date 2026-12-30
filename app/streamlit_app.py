#!/usr/bin/env python3
"""
Kaptai Lake Virtual Dual-Wing Gauge & Operational Decision-Support System (kaptai-vdwg)
Portable Streamlit Advisory Prototype (Paper 2 — RUET Civil Engineering)

Strict Guardrails:
- ADVISORY DECISION SUPPORT ONLY banner persistently visible.
- All operator stage displays in native ft PWD (relative upstream excess above normal
  flat-lake baseline; NO absolute PWD-EGM2008 geodetic tie).
- Bundles ZERO raw BPDB files; runs out-of-the-box in 100% Open Demo Mode or accepts
  session-only local CSV/XLSX uploads from BPDB/BWDB operators.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from basin_config import DEFAULT_BASIN_CONFIG, list_available_configs, load_basin_config
from vdwg_engine import (
    DEFAULT_MODEL_PATH,
    M_TO_FT,
    build_live_input_df,
    build_simulator_input_df,
    fetch_open_meteo_catchment_rainfall,
    head_model_key,
    last_day_str,
    load_model_bundle,
    parse_csv_text,
    reconstruct_longitudinal_profile,
    run_operational_advisory,
)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"

# Okabe-Ito colorblind-safe palette
OI_BLUE = "#0072B2"
OI_SKY = "#56B4E9"
OI_ORANGE = "#E69F00"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_GRAY = "#6E6E6E"

st.set_page_config(
    page_title="Kaptai Lake Virtual Dual-Wing Gauge (Advisory DSS)",
    page_icon="🌊",
    layout="wide",
)
st.markdown(
    "<style>[data-testid='stMetricValue'], [data-testid='stMetricValue'] * "
    "{font-size: 1.25rem; white-space: normal; overflow: visible; "
    "text-overflow: clip;}</style>",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_bundle() -> dict:
    return load_model_bundle(DEFAULT_MODEL_PATH)


@st.cache_data
def load_public_demo_data() -> pd.DataFrame:
    """Load 100% open satellite + ERA5/CHIRPS catchment rainfall demo dataset (ZERO BPDB data)."""
    return pd.read_csv(PROC / "public_satellite_demo_bundle.csv", parse_dates=["date"])


def build_synthetic_open_demo_window(
    demo_df: pd.DataFrame, end_date: pd.Timestamp, window_days: int = 30
) -> Tuple[pd.DataFrame, list]:
    """Construct a 15- or 30-day open-data scenario from public ERA5-Land/CHIRPS catchment rainfall and
    synthetic illustrative dam-stage trajectory (anchored strictly to public satellite W1 dynamics,
    never exposing raw BPDB readings).

    Matches kaptai_vdwg_app.html demo preset behavior: satellite passes are collected from the full
    30-day case window so 15-day views retain pre-window warm-start passes identically.
    """
    start_30 = end_date - pd.Timedelta(days=29)
    sub30 = demo_df[(demo_df["date"] >= start_30) & (demo_df["date"] <= end_date)].copy()
    sat_pts = demo_df.dropna(subset=["w1_wse_m"]).set_index("date")["w1_wse_m"]
    w1_interp = sat_pts.reindex(demo_df["date"]).interpolate(method="time").bfill().ffill()
    w1_sub = w1_interp.loc[sub30["date"]].to_numpy(dtype=float)
    demo_stage_ft = 82.0 + (w1_sub - 24.0) * M_TO_FT

    op30 = pd.DataFrame(
        {
            "date": sub30["date"].dt.strftime("%Y-%m-%d").to_numpy(),
            "dam_stage_ft": np.round(demo_stage_ft, 2),
            "catchment_rain_mm": sub30["catchment_ens_mm"].fillna(0.0).to_numpy(),
            "dam_rain_mm": sub30["era5_dam_mm"].fillna(0.0).to_numpy(),
        }
    )
    sat_in_30 = sub30.dropna(subset=["w2_minus_w1_m"])
    sat_passes = [
        {
            "date": str(r["date"].date()),
            "sensor": str(r["sensor"]),
            "obs_val": float(r["w2_minus_w1_m"]),
            "n_seg_min": 50.0,
        }
        for _, r in sat_in_30.iterrows()
    ]
    op_df = op30.tail(int(window_days)).reset_index(drop=True)
    return op_df, sat_passes


def main() -> None:
    bundle = get_bundle()
    demo_df = load_public_demo_data()
    basin_cfg = load_basin_config(DEFAULT_BASIN_CONFIG)
    tz_name = str(basin_cfg.raw.get("timezone", "Asia/Dhaka"))

    # Persistent Non-Negotiable Advisory & Datum-Safety Banner
    st.warning(
        "**ADVISORY DECISION SUPPORT ONLY — DATUM SAFETY NOTICE:** "
        f"Active Basin: **{basin_cfg.basin_name}** (`{basin_cfg.basin_id}`, native unit `{basin_cfg.unit_label}`, "
        f"datum tie verified = `{basin_cfg.datum_tie_verified}`). "
        "This tool estimates upstream **Wing 2 (Kasalong arm) relative water-level excess** in native **`ft PWD`** "
        "and **dynamic water-surface slope (`cm/km` / `ft/km`)** above Kaptai Lake's normal high-water baseline "
        "(no absolute PWD–EGM2008 geodetic tie is claimed). It does **not** replace physical upstream telemetry "
        "or a bathymetry-calibrated hydrodynamic model during flash floods or active spillway releases.",
        icon="⚠️",
    )

    st.title("Kaptai Lake Virtual Dual-Wing Gauge & Slope Advisory System")
    st.caption(
        "Config-Driven Operational Decision Support for Single-Gauge Mountainous Reservoirs | "
        "Past 15-/30-Day Dam Gauge + Catchment Rainfall + Episodic SWOT / ICESat-2 Assimilation"
    )

    # ---------------- Sidebar Controls ----------------
    with st.sidebar.expander("0. Basin Configuration (Transferability)", expanded=False):
        avail_cfgs = list_available_configs()
        cfg_name = st.selectbox("Inspect Config File", list(avail_cfgs.keys()), index=0)
        inspected = load_basin_config(avail_cfgs[cfg_name])
        st.caption(
            f"**Basin:** {inspected.basin_name} | **Unit:** `{inspected.unit_label}` | "
            f"**Low-Stage Thr:** `{inspected.low_stage_threshold_native} {inspected.native_unit}` | "
            f"**Constriction:** `{inspected.constriction_km_range[0]}–{inspected.constriction_km_range[1]} km`"
        )
        st.caption("See `configs/TRANSFERABILITY_GUIDE.md` to configure new constricted reservoirs.")

    st.sidebar.header("1. Operational Inputs")
    window_days = st.sidebar.radio("Rolling Lookback Window", [30, 15], index=0, format_func=lambda x: f"Last {x} Days")
    data_mode = st.sidebar.selectbox(
        "Input Data Mode",
        [
            "Open-Data Demo (Public SWOT + ERA5/CHIRPS)",
            "Operator CSV Upload (Local Session Only)",
            "Interactive 30-Day Scenario Simulator",
            "Recent Weather (Open-Meteo) + Manual Stage",
        ],
    )

    hyps_label = st.sidebar.selectbox(
        "Wing 2 Hypsometry Benchmark",
        ["S1 + S2 Midpoint (Recommended)", "Sentinel-2 MNDWI (8.75 km²/m)", "Sentinel-1 VV (7.68 km²/m)"],
    )
    hyps_mode = "midpoint" if "Midpoint" in hyps_label else ("s2" if "Sentinel-2" in hyps_label else "s1")

    st.sidebar.header("2. Advisory Thresholds (ft PWD Excess)")
    watch_ft = st.sidebar.slider("Watch Tier (Moderate Decoupling, ft)", 0.5, 2.0, 1.0, 0.1)
    advisory_ft = st.sidebar.slider("Advisory Tier (Elevated Decoupling, ft)", 1.5, 3.5, 2.0, 0.1)

    st.sidebar.header("3. Episodic Satellite Assimilation")
    enable_sat = st.sidebar.checkbox("Enable SWOT / ICESat-2 Kalman Bias Update", value=True)

    op_df: Optional[pd.DataFrame] = None
    sat_passes: List[dict] = []
    use_combined_rain = False
    csv_notes: List[str] = []

    if data_mode.startswith("Open-Data Demo"):
        mode_key = "demo"
        preset = st.sidebar.selectbox(
            "Select Public Historical Case Study",
            [
                "Peak Wet Drawdown — 4 Jun 2026 (High Decoupling)",
                "Severe Drawdown — 23 Apr 2024 (SWOT + ATL13)",
                "Dry Quiescent Drawdown — 3 May 2025 (Low Decoupling)",
                "Monsoon High Stage — 17 Oct 2025 (Near-Flat Regime)",
            ],
        )
        preset_dates = {
            "Peak Wet Drawdown — 4 Jun 2026 (High Decoupling)": pd.Timestamp("2026-06-04"),
            "Severe Drawdown — 23 Apr 2024 (SWOT + ATL13)": pd.Timestamp("2024-04-23"),
            "Dry Quiescent Drawdown — 3 May 2025 (Low Decoupling)": pd.Timestamp("2025-05-03"),
            "Monsoon High Stage — 17 Oct 2025 (Near-Flat Regime)": pd.Timestamp("2025-10-17"),
        }
        op_df, demo_passes = build_synthetic_open_demo_window(demo_df, preset_dates[preset], window_days=window_days)
        st.sidebar.caption(
            "**Demo Stage Notice:** Preloaded demo stage series are **synthetic, display only, not BPDB data**. "
            "The illustrative scaling formula `82.0 + (W1 - 24.0) * 3.28084` is a **display-only placeholder, "
            "not a verified PWD–EGM2008 tie**."
        )
        if enable_sat:
            sat_passes = demo_passes

    elif data_mode.startswith("Operator CSV"):
        mode_key = "csv"
        st.sidebar.info(
            "Upload a local CSV with columns: `date`, `dam_stage_ft` (ft PWD), "
            "`catchment_rain_mm` (mm/day), and optional `dam_rain_mm`. Data stays strictly in session memory."
        )
        up = st.sidebar.file_uploader("Upload 15- or 30-Day Operational CSV", type=["csv"])
        if up is not None:
            raw_text = up.getvalue().decode("utf-8", errors="replace")
            parsed = parse_csv_text(raw_text, basin_cfg=basin_cfg)
            if "error" in parsed:
                st.sidebar.error(parsed["error"])
                op_df = None
                csv_notes = []
            else:
                op_df = parsed["df"]
                use_combined_rain = bool(parsed["has_dam_rain"])
                csv_notes = list(parsed["notes"])
                st.sidebar.caption(f"Loaded {len(op_df)} rows from {up.name}.")
        else:
            st.sidebar.caption("No file uploaded yet. No result is shown until a valid file is loaded.")

    elif data_mode.startswith("Interactive"):
        mode_key = "sim"
        today_stage = st.sidebar.slider("Latest 12 AM Dam Stage (ft PWD)", 78.5, 115.0, 84.5, 0.25)
        stage_change_15d = st.sidebar.slider("15-Day Dam Stage Change (ft)", -8.0, 12.0, -2.5, 0.25)
        rain_30d_total = st.sidebar.slider("Past 30-Day Upstream Catchment Rain (mm)", 0.0, 500.0, 220.0, 10.0)
        recent_7d_share = st.sidebar.slider("Share of Rain in Last 7 Days (%)", 0, 100, 55, 5) / 100.0
        op_df = build_simulator_input_df(
            latest_stage_ft=today_stage,
            stage_change_15d_ft=stage_change_15d,
            rain_30d_mm=rain_30d_total,
            recent_7d_share=recent_7d_share,
            window_days=window_days,
            tz_name=tz_name,
        )

    else:  # Recent Weather (Open-Meteo) + Manual Stage
        mode_key = "live"
        today_stage = st.sidebar.slider("Latest 12 AM Dam Stage (ft PWD)", 78.5, 115.0, 86.0, 0.25)
        stage_change_15d = st.sidebar.slider("15-Day Stage Trend (ft)", -6.0, 10.0, -1.5, 0.25)

        if "live_rain_df" not in st.session_state:
            st.session_state["live_rain_df"] = None
        if "live_status" not in st.session_state:
            st.session_state["live_status"] = (
                "Click above to fetch recent rainfall at the 5 Kaptai points. No result is shown until it loads."
            )
        if "live_error" not in st.session_state:
            st.session_state["live_error"] = False

        if st.sidebar.button("Fetch Live Open-Meteo Rainfall"):
            om_df, msg = fetch_open_meteo_catchment_rainfall(past_days=60, forecast_days=1, basin_cfg=basin_cfg)
            st.session_state["live_rain_df"] = om_df
            st.session_state["live_status"] = msg
            st.session_state["live_error"] = om_df is None

        if st.session_state["live_error"]:
            st.sidebar.error(st.session_state["live_status"])
        else:
            st.sidebar.caption(st.session_state["live_status"])

        if st.session_state["live_rain_df"] is not None:
            op_df = build_live_input_df(
                st.session_state["live_rain_df"],
                latest_stage_ft=today_stage,
                stage_change_15d_ft=stage_change_15d,
            )
            use_combined_rain = True
        else:
            op_df = None

    # Optional manual satellite pass entry for Assimilation (non-demo modes)
    if enable_sat and mode_key != "demo":
        with st.sidebar.expander("Add Latest SWOT / ATL13 Satellite Pass"):
            use_manual_pass = st.checkbox("Assimilate a recent satellite pass", value=False)
            if use_manual_pass:
                default_end = (
                    pd.to_datetime(op_df["date"]).max().date()
                    if op_df is not None and len(op_df) > 0
                    else dt.date.fromisoformat(last_day_str(tz_name))
                )
                p_date = st.date_input("Pass Date", value=default_end - dt.timedelta(days=5))
                p_sens = st.selectbox("Sensor", ["SWOT_Raster", "ATL13_v007"])
                p_obs_m = st.number_input("Observed W2 − W1 (m EGM2008)", min_value=-0.5, max_value=2.5, value=0.95, step=0.05)
                sat_passes = [{"date": str(p_date), "sensor": p_sens, "obs_val": float(p_obs_m), "n_seg_min": 50.0}]

    # Run operational advisory engine (full history -> slice last 30/15 days -> exact notices)
    res = run_operational_advisory(
        op_df,
        bundle=bundle,
        data_mode=mode_key,
        window_days=window_days,
        use_combined_rain=use_combined_rain,
        sat_passes=sat_passes if enable_sat else None,
        hyps_mode=hyps_mode,
        watch_ft=watch_ft,
        advisory_ft=advisory_ft,
        basin_cfg=basin_cfg,
        csv_notes=csv_notes,
    )

    if res["notices"]:
        notice_md = "\n\n".join(res["notices"])
        if res["is_error"]:
            st.error(notice_md)
        else:
            st.warning(notice_md)

    pred_df = res["pred"]
    if pred_df.empty:
        st.stop()

    latest = pred_df.iloc[-1]

    # ---------------- Tabs ----------------
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Today's Wing 2 Level & Slope",
            "2. Dual-Wing Storage Adjustment",
            "3. Satellite Assimilation Audit",
            "4. Out-of-Sample Benchmarks & Export",
        ]
    )

    with tab1:
        is_demo_mode = mode_key == "demo"
        st.subheader(f"Operating Day Advisory — {pd.Timestamp(latest['date']).strftime('%Y-%m-%d')}")
        if is_demo_mode:
            st.info(
                "**Synthetic Demo Stage Series (Display Only — Not BPDB Data):** "
                "The preloaded demo dam-stage trajectory shown below is **synthetic, display only, not BPDB data**; "
                "its illustrative scaling formula (`82.0 + (W1 - 24.0) * 3.28084`) is a **display-only placeholder, "
                "not a verified PWD–EGM2008 tie**. Upload a local operational CSV in the sidebar for real dam readings."
            )
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric(
            "Demo Stage (Synthetic, Not BPDB)" if is_demo_mode else "Dam Gauge (Wing 1)",
            f"{latest['dam_stage_ft']:.2f} ft PWD",
        )
        c2.metric(
            "Advisory Wing 2 Level",
            f"{latest['w2_advisory_stage_ft']:.2f} ft PWD",
            delta=f"{latest['w2_excess_ft']:+.2f} ft excess",
        )
        c3.metric(
            "95% PI (Wing 2 Excess)",
            f"[{latest['w2_excess_lo95_ft']:+.2f}, {latest['w2_excess_hi95_ft']:+.2f}] ft",
        )
        c4.metric(
            "Subalong / Corridor Slope",
            f"{latest['subalong_grad_cm_km']:.1f} / {latest['corridor_slope_cm_km']:.2f} cm/km",
            delta=f"{latest['corridor_slope_ft_km']:.3f} ft/km corridor",
        )
        c5.metric(
            "Wing 2 Storage Adj.",
            f"+{latest['storage_adj_Mm3']:.1f} Mm³",
            delta=latest["advisory_tier"].split(" ")[0],
        )

        # Dual Interactive Charts: (Left) 15-/30-day Wing 1 vs Advisory Wing 2; (Right) 0-50 km Profile
        col_l, col_r = st.columns([1.35, 1.0])
        with col_l:
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=pd.concat([pred_df["date"], pred_df["date"][::-1]]),
                    y=pd.concat([pred_df["w2_advisory_hi95_ft"], pred_df["w2_advisory_lo95_ft"][::-1]]),
                    fill="toself",
                    fillcolor="rgba(86, 180, 233, 0.22)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name="Wing 2 95% Conformal PI",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=pred_df["date"],
                    y=pred_df["w2_advisory_stage_ft"],
                    mode="lines+markers",
                    name="Advisory Wing 2 Level (ft PWD rel.)",
                    line=dict(color=OI_VERMILION, width=2.5),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=pred_df["date"],
                    y=pred_df["dam_stage_ft"],
                    mode="lines",
                    name=(
                        "Synthetic Demo Dam Stage (display only, not BPDB)"
                        if is_demo_mode
                        else "Dam Gauge (Wing 1)"
                    ),
                    line=dict(color=OI_BLUE, width=2.2, dash="dash"),
                )
            )
            fig.update_layout(
                title=f"{window_days}-Day Dam vs. Advisory Upstream Wing 2 Stage (ft PWD)",
                xaxis_title="Date",
                yaxis_title="Water Level (ft PWD, Wing 2 relative)",
                height=390,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                margin=dict(l=40, r=20, t=55, b=35),
            )
            st.plotly_chart(fig, width="stretch")

        with col_r:
            prof = reconstruct_longitudinal_profile(
                bundle, float(latest["w2_excess_ft"]), float(latest["dam_stage_ft"]), basin_cfg=basin_cfg
            )
            c_lo, c_hi = basin_cfg.constriction_km_range
            fig_p = go.Figure()
            fig_p.add_vrect(x0=c_lo, x1=c_hi, fillcolor="rgba(230,159,0,0.18)", line_width=0, annotation_text="Subalong Narrows")
            fig_p.add_trace(
                go.Scatter(
                    x=prof["km_north_of_dam"],
                    y=prof["advisory_stage_ft_pwd"],
                    mode="lines",
                    name="Advisory Surface Profile",
                    line=dict(color=OI_VERMILION, width=2.6),
                )
            )
            fig_p.add_hline(
                y=float(latest["dam_stage_ft"]),
                line_dash="dash",
                line_color=OI_BLUE,
                annotation_text=f"Flat-Lake Assumption ({latest['dam_stage_ft']:.2f} ft)",
            )
            fig_p.update_layout(
                title=f"Reconstructed 0–{int(basin_cfg.profile_max_km)} km Longitudinal Water-Surface Profile",
                xaxis_title="Distance North of Kaptai Dam (km)",
                yaxis_title="Advisory Water Level (ft PWD)",
                height=390,
                margin=dict(l=40, r=20, t=55, b=35),
            )
            st.plotly_chart(fig_p, width="stretch")

    with tab2:
        st.subheader("Dual-Wing Live-Storage Accounting Adjustment (Audited Sentinel-1/2 Hypsometry)")
        st.write(
            "Relative to assuming uniform Kaptai Dam stage across upstream Wing 2 (Baseline 0), "
            "this chart shows the equivalent Wing 2 live-storage adjustment (`Mm³`) propagated "
            "through audited Sentinel-2 MNDWI (`8.75 km²/m`) and Sentinel-1 VV (`7.68 km²/m`) hypsometry. "
            "Dam stage is converted to elevation with an **assumed** scale (78.37–118 ft PWD to 23.8–33.5 m), "
            "not a surveyed datum tie, so treat these volumes as approximate."
        )
        fig_s = go.Figure()
        fig_s.add_trace(
            go.Scatter(
                x=pd.concat([pred_df["date"], pred_df["date"][::-1]]),
                y=pd.concat([pred_df["storage_adj_s2_Mm3"], pred_df["storage_adj_s1_Mm3"][::-1]]),
                fill="toself",
                fillcolor="rgba(0, 158, 115, 0.22)",
                line=dict(color="rgba(255,255,255,0)"),
                name="S1 VV – S2 MNDWI Hypsometry Spread",
            )
        )
        fig_s.add_trace(
            go.Scatter(
                x=pred_df["date"],
                y=pred_df["storage_adj_Mm3"],
                mode="lines+markers",
                name="Equivalent Wing 2 Storage Adjustment (Mm³)",
                line=dict(color=OI_GREEN, width=2.4),
            )
        )
        fig_s.update_layout(
            xaxis_title="Date",
            yaxis_title="Equivalent Upstream Storage Adjustment (Mm³)",
            height=380,
            margin=dict(l=40, r=20, t=30, b=35),
        )
        st.plotly_chart(fig_s, width="stretch")

    with tab3:
        st.subheader("Episodic Satellite Assimilation (Exponentially Damped Scalar Kalman Filter)")
        active_hkey = head_model_key(window_days, use_combined_rain)
        active_tau = float(bundle["head_models"][active_hkey]["kalman_tau_b_days"])
        st.write(
            f"Active Kalman memory timescale: **τ_b = {active_tau:.1f} days**. "
            "Note Paper 1 CRID continuity caveat: SWOT Version D transitions from reprocessed `PGD0_01` to forward-processed `PID0_01` "
            "(+4.3–5.7 cm single-wing offset shift), which largely cancels in the inter-wing target `W2 − W1`."
        )
        st.dataframe(
            pred_df[
                ["date", "dam_stage_ft", "catchment_rain_mm", "w2_excess_ft", "kalman_bias_ft", "kalman_gain", "kalman_innovation_ft", "advisory_tier"]
            ].tail(15),
            width="stretch",
        )
        s1s2_path = RES / "table_s1s2_assimilation_sensitivity.csv"
        loyo_path = RES / "table_loyo_wing2_head.csv"
        loyo_df_tab = pd.read_csv(loyo_path) if loyo_path.exists() else None
        n_loyo_lbl = int(loyo_df_tab["n"].iloc[0]) if (loyo_df_tab is not None and "n" in loyo_df_tab.columns and len(loyo_df_tab) > 0) else 0
        if s1s2_path.exists():
            st.markdown(f"**Sentinel-1/2 Area-Inversion Assimilation Sensitivity & 50% SWOT-Outage Stress Test (LOYO n = {n_loyo_lbl}):**")
            s1s2_df = pd.read_csv(s1s2_path)
            st.dataframe(
                s1s2_df[s1s2_df["cv_mode"].astype(str).str.startswith("LOYO")][
                    ["scenario", "rmse", "rmse_ft", "r2", "cov90", "cov95", "mean_r_s1s2_sd_m"]
                ],
                width="stretch",
            )

    with tab4:
        st.subheader("Paper 2 Verified Out-of-Sample Model Benchmarks (LOYO & Rolling-Forward CV)")
        alert_path = RES / "table_alert_skill_and_storage.csv"
        if loyo_df_tab is not None:
            st.markdown(f"**Leave-One-Year-Out (LOYO, 2020–2026, n = {n_loyo_lbl}) — Wing 2 Head Accuracy & UQ:**")
            st.dataframe(
                loyo_df_tab[["model", "rmse", "rmse_ft", "mae", "r2", "rmse_dd", "cov90", "cov95", "width90_ft"]],
                width="stretch",
            )
        if alert_path.exists():
            st.markdown(f"**Drawdown Alert Skill & Dual-Wing Live-Storage Error Reduction (LOYO n = {n_loyo_lbl}):**")
            dec = pd.read_csv(alert_path)
            st.dataframe(
                dec[dec["cv_mode"].astype(str).str.startswith("LOYO")][
                    ["model", "watch_1ft_pod", "watch_1ft_far", "watch_1ft_csi", "advisory_2ft_pod", "advisory_2ft_far", "storage_mae_dd_Mm3", "storage_err_red_dd_pct"]
                ],
                width="stretch",
            )

        # Daily Advisory Bulletin Export (Sanitized)
        source_labels = {
            "demo": "synthetic demo",
            "sim": "simulated",
            "live": "entered by user",
            "csv": "from uploaded file",
        }
        bulletin = (
            f"# Kaptai Lake Virtual Dual-Wing Gauge — Daily Advisory Bulletin\n"
            f"- **Operating Date:** {pd.Timestamp(latest['date']).strftime('%Y-%m-%d')}\n"
            f"- **Disclaimer:** ADVISORY DECISION SUPPORT ONLY (no absolute PWD–EGM2008 datum tie).\n"
            f"- **Dam Gauge (Wing 1), {source_labels[mode_key]}:** {latest['dam_stage_ft']:.2f} ft PWD\n"
            f"- **Advisory Wing 2 Water Level:** {latest['w2_advisory_stage_ft']:.2f} ft PWD "
            f"(Relative Excess: {latest['w2_excess_ft']:+.2f} ft; 95% PI [{latest['w2_excess_lo95_ft']:.2f}, {latest['w2_excess_hi95_ft']:.2f}] ft)\n"
            f"- **Dynamic Subalong Constriction Gradient:** {latest['subalong_grad_cm_km']:.1f} cm/km ({latest['subalong_grad_ft_km']:.3f} ft/km)\n"
            f"- **Dynamic Corridor Effective Slope (10–55 km):** {latest['corridor_slope_cm_km']:.2f} cm/km ({latest['corridor_slope_ft_km']:.3f} ft/km)\n"
            f"- **Equivalent Wing 2 Live-Storage Adjustment:** +{latest['storage_adj_Mm3']:.1f} Mm³ "
            f"(S1–S2 range: {latest['storage_adj_s1_Mm3']:.1f}–{latest['storage_adj_s2_Mm3']:.1f} Mm³)\n"
            f"- **Operational Tier:** {latest['advisory_tier']}\n"
        )
        st.download_button(
            "Download Daily Advisory Bulletin (.md)",
            data=bulletin,
            file_name=f"kaptai_vdwg_advisory_{pd.Timestamp(latest['date']).strftime('%Y%m%d')}.md",
            mime="text/markdown",
        )
        st.download_button(
            f"Download {window_days}-Day Advisory Table (.csv)",
            data=pred_df.to_csv(index=False),
            file_name=f"kaptai_vdwg_series_{pd.Timestamp(latest['date']).strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()


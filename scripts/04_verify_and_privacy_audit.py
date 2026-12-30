#!/usr/bin/env python3
"""
Step 04: End-to-End Inference, Python-HTML Parity, Manuscript/README Table-CSV Parity,
Step-Scale Invariant, and Public Privacy Audit.

Verifies:
1. Declarative basin configs & hypsometry parity.
2. app/vdwg_engine.py regression tests (30d/15d windows, unsorted/duplicate CSV invariance,
   pre-window Kalman warm-start, future-pass blocking).
3. Exact numerical parity (< 1e-9) between Python app/vdwg_engine.py and standalone
   HTML kaptai_vdwg_app.html (executed via Node.js) across identical inputs, plus exact
   APP_DATA parity with trained_operational_model.json, configs/kaptai_lake.json, and
   results/table_*.csv.
4. Automated parity between README.md / manuscript markdown tables and results/*.csv
   (+ scripts/06_latency_and_persistence_audit.py and results/retrain_v1_6/retrain_v1_6_tables.csv).
5. Strict two-regime step uncertainty scale invariant (<=2 unique sd_pred per fold for
   prior models) and zero-delay replay parity.
6. Headless Streamlit AppTest rendering with zero exceptions.
7. Zero raw BPDB stage columns or spreadsheets in public export directories.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from basin_config import CONFIGS_DIR, load_basin_config, validate_basin_dict
from vdwg_engine import (
    DEFAULT_MODEL_PATH,
    load_model_bundle,
    predict_operational_series,
    reconstruct_longitudinal_profile,
)

FORBIDDEN_PUBLIC_COLUMNS = {
    "bpdb_wl12_ft",
    "bpdb_head_ft",
    "Water Level(12AM)",
    "Water Level(Head)",
    "Water Level(Tail)",
    "Total Genaretion(KWH)",
    "Power House Discharge(CFS)",
    "Inflow(CFS)",
    "Rain-Fall(inch)",
    "Spillway Discharge(CFS)",
}


def test_engine_inference() -> None:
    bundle = load_model_bundle(DEFAULT_MODEL_PATH)
    assert bundle.get("uncertainty_scale_type") == "two_regime_step", "Model bundle must declare two_regime_step scale"
    demo = pd.read_csv(ROOT / "data" / "processed" / "public_satellite_demo_bundle.csv", parse_dates=["date"])

    # Synthetic 30-day drawdown scenario (zero BPDB data)
    sub = demo[(demo["date"] >= "2026-05-06") & (demo["date"] <= "2026-06-04")].copy()
    op_df = pd.DataFrame(
        {
            "date": sub["date"],
            "dam_stage_ft": [84.0 - 0.05 * i for i in range(len(sub))],
            "catchment_rain_mm": sub["catchment_ens_mm"].fillna(0.0),
        }
    )

    p30 = predict_operational_series(op_df, bundle, window_days=30, sat_passes=None)
    p15 = predict_operational_series(op_df, bundle, window_days=15, sat_passes=None)
    assert len(p30) == 30 and len(p15) == 30
    assert (p30["w2_advisory_hi95_ft"] > p30["w2_advisory_lo95_ft"]).all()
    assert (p30["subalong_grad_cm_km"] >= 0).all()

    passes = [{"date": "2026-05-25", "sensor": "SWOT_Raster", "obs_val": 1.15}]
    p30_k = predict_operational_series(op_df, bundle, window_days=30, sat_passes=passes)
    assert abs(p30_k.iloc[-1]["kalman_bias_ft"]) > 0.0
    assert pd.notna(p30_k.loc[p30_k["date"] == "2026-05-25", "kalman_gain"].iloc[0])

    prof = reconstruct_longitudinal_profile(bundle, float(p30_k.iloc[-1]["w2_excess_ft"]), 82.5)
    assert len(prof) >= 45

    # Regression Test 1: Unsorted & duplicate-date invariance
    op_messy = pd.concat([op_df.iloc[::-1], op_df.iloc[[0, 5]]], ignore_index=True)
    p30_messy = predict_operational_series(op_messy, bundle, window_days=30, sat_passes=None)
    assert (p30["catchment_rain_mm"].to_numpy() == p30_messy["catchment_rain_mm"].to_numpy()).all()
    assert abs(float((p30["w2_excess_ft"] - p30_messy["w2_excess_ft"]).abs().max())) < 1e-12

    # Regression Test 2: Pre-window warm-start & future-pass causality block
    pre_pass = [{"date": "2026-05-01", "sensor": "SWOT_Raster", "obs_val": 1.25}]
    p30_pre = predict_operational_series(op_df, bundle, window_days=30, sat_passes=pre_pass)
    assert abs(float(p30_pre.iloc[0]["kalman_bias_ft"])) > 0.05

    fut_pass = [{"date": "2026-06-20", "sensor": "SWOT_Raster", "obs_val": 2.50}]
    p30_fut = predict_operational_series(op_df, bundle, window_days=30, sat_passes=fut_pass)
    assert abs(float(p30_fut["kalman_bias_ft"].abs().max())) < 1e-12

    print(
        f"[PASS] Engine inference & regression tests OK | Operating Day 2026-06-04 demo: "
        f"excess={p30_k.iloc[-1]['w2_excess_ft']:+.2f} ft "
        f"(95% PI [{p30_k.iloc[-1]['w2_excess_lo95_ft']:+.2f}, {p30_k.iloc[-1]['w2_excess_hi95_ft']:+.2f}] ft), "
        f"Subalong={p30_k.iloc[-1]['subalong_grad_cm_km']:.1f} cm/km, "
        f"Corridor={p30_k.iloc[-1]['corridor_slope_cm_km']:.2f} cm/km, "
        f"Storage Adj=+{p30_k.iloc[-1]['storage_adj_Mm3']:.1f} Mm3"
    )


def test_basin_configs() -> None:
    cfgs = sorted(CONFIGS_DIR.glob("*.json"))
    assert len(cfgs) >= 2, f"Expected >=2 basin configs in {CONFIGS_DIR}"
    for cp in cfgs:
        bc = load_basin_config(cp)
        assert not bc.datum_tie_verified, f"Default config {cp.name} should keep datum_tie_verified=False"
        assert abs(bc.native_to_m(bc.m_to_native(1.234)) - 1.234) < 1e-9

    k_cfg = load_basin_config(CONFIGS_DIR / "kaptai_lake.json").raw["hypsometry_upstream_arm"]
    hyps = json.loads((ROOT / "data" / "processed" / "s1_s2_hypsometry_params.json").read_text(encoding="utf-8"))
    assert abs(k_cfg["optical_slope_km2_per_m"] - hyps["wing2_s2_mndwi"]["slope_km2_per_m"]) < 1e-3
    assert abs(k_cfg["optical_intercept_km2"] - hyps["wing2_s2_mndwi"]["intercept_km2"]) < 1e-3
    assert abs(k_cfg["sar_slope_km2_per_m"] - hyps["wing2_s1_vv"]["slope_km2_per_m"]) < 1e-3
    assert abs(k_cfg["sar_intercept_km2"] - hyps["wing2_s1_vv"]["intercept_km2"]) < 1e-3

    bad = load_basin_config(CONFIGS_DIR / "template_new_reservoir.json").raw.copy()
    bad["datum_and_units"] = dict(bad["datum_and_units"], native_stage_unit="furlongs")
    assert len(validate_basin_dict(bad)) > 0
    print(f"[PASS] Basin config & hypsometry parity audit OK | Validated {len(cfgs)} configs.")


def test_python_html_prediction_parity() -> None:
    """Execute the JS inference engine inside kaptai_vdwg_app.html via Node.js and assert
    numerical parity (< 1e-9) against app/vdwg_engine.py across identical inputs, plus exact
    APP_DATA parity with trained_operational_model.json, configs/kaptai_lake.json, and CSVs."""
    html_path = ROOT / "kaptai_vdwg_app.html"
    assert html_path.exists(), f"Missing standalone HTML app: {html_path}"
    node_bin = shutil.which("node")
    assert node_bin is not None, "Node.js (`node`) is required to verify Python vs. HTML JS prediction parity"

    html_txt = html_path.read_text(encoding="utf-8")
    m_data = re.search(r"const APP_DATA = (\{.*?\});\n", html_txt, re.S)
    assert m_data, "Could not locate APP_DATA JSON inside kaptai_vdwg_app.html"
    app_data = json.loads(m_data.group(1))

    # 1. Verify embedded bundle & basin_cfg match canonical JSON files identically
    bundle = load_model_bundle(DEFAULT_MODEL_PATH)
    basin_cfg = load_basin_config(CONFIGS_DIR / "kaptai_lake.json")
    assert app_data["bundle"] == bundle, "APP_DATA.bundle in kaptai_vdwg_app.html differs from trained_operational_model.json"
    assert app_data["basin_cfg"] == basin_cfg.raw, "APP_DATA.basin_cfg in kaptai_vdwg_app.html differs from configs/kaptai_lake.json"

    # 2. Verify embedded HTML benchmark tables match results/table_*.csv
    loyo_df = pd.read_csv(ROOT / "results" / "table_loyo_wing2_head.csv").set_index("model")
    assert len(app_data["bench_loyo"]) == len(loyo_df), "HTML bench_loyo row count differs from table_loyo_wing2_head.csv"
    for row in app_data["bench_loyo"]:
        csv_row = loyo_df.loc[row["model"]]
        for col in ("rmse", "rmse_ft", "mae", "r2", "rmse_dd", "cov90", "cov95", "width90_ft"):
            hv = row[col]
            cv = csv_row[col]
            if pd.isna(cv):
                assert hv is None, f"HTML bench_loyo[{row['model']}][{col}] expected null, got {hv}"
            else:
                assert abs(float(hv) - float(cv)) <= 1e-4, f"HTML bench_loyo mismatch {row['model']}.{col}: {hv} vs {cv}"

    alert_df = pd.read_csv(ROOT / "results" / "table_alert_skill_and_storage.csv")
    alert_l = alert_df[alert_df["cv_mode"].astype(str).str.startswith("LOYO")].set_index("model")
    assert len(app_data["bench_alert"]) == len(alert_l), "HTML bench_alert row count differs from CSV"
    for row in app_data["bench_alert"]:
        csv_row = alert_l.loc[row["model"]]
        for col in ("watch_1ft_pod", "watch_1ft_far", "watch_1ft_csi", "advisory_2ft_pod", "advisory_2ft_far", "storage_mae_dd_Mm3", "storage_err_red_dd_pct"):
            assert abs(float(row[col]) - float(csv_row[col])) <= 1e-4, f"HTML bench_alert mismatch {row['model']}.{col}"

    s1s2_df = pd.read_csv(ROOT / "results" / "table_s1s2_assimilation_sensitivity.csv")
    s1s2_l = s1s2_df[s1s2_df["cv_mode"].astype(str).str.startswith("LOYO")].set_index("scenario")
    assert len(app_data["bench_s1s2"]) == len(s1s2_l), "HTML bench_s1s2 row count differs from CSV"
    for row in app_data["bench_s1s2"]:
        csv_row = s1s2_l.loc[row["scenario"]]
        for col in ("rmse", "rmse_ft", "r2", "cov90", "cov95", "mean_r_s1s2_sd_m"):
            assert abs(float(row[col]) - float(csv_row[col])) <= 1e-4, f"HTML bench_s1s2 mismatch {row['scenario']}.{col}"

    # 3. Extract pure JS engine functions from kaptai_vdwg_app.html and run in Node.js on 4 test cases
    preset_rows = app_data["demo_presets"]["peak_2026_06_04"]["rows"]
    sweep_dates = pd.date_range("2026-04-20", periods=30, freq="D").strftime("%Y-%m-%d").tolist()
    sweep_rows = [
        {
            "date": d,
            "dam_stage_ft": 93.49 if i < 15 else (93.50 if i == 15 else 93.50 + 0.5 * (i - 15)),
            "catchment_rain_mm": float((i % 5) * 4.5),
            "dam_rain_mm": float(((i + 2) % 4) * 3.2),
        }
        for i, d in enumerate(sweep_dates)
    ]

    cases = [
        {
            "name": "demo_30d_prior_only",
            "rows": preset_rows,
            "window_days": 30,
            "use_combined_rain": False,
            "hyps_mode": "midpoint",
            "sat_passes": [],
        },
        {
            "name": "demo_30d_multi_sensor_kalman",
            "rows": preset_rows,
            "window_days": 30,
            "use_combined_rain": False,
            "hyps_mode": "s2",
            "sat_passes": [
                {"date": "2026-05-01", "sensor": "ATL13_v007", "obs_val": 0.92, "n_seg_min": 18.0},
                {"date": "2026-05-25", "sensor": "SWOT_Raster", "obs_val": 1.18},
                {"date": "2026-06-15", "sensor": "SWOT_Raster", "obs_val": 2.40},  # future: must be ignored
            ],
        },
        {
            "name": "combined_15d_swot_kalman",
            "rows": preset_rows[-15:],
            "window_days": 15,
            "use_combined_rain": True,
            "hyps_mode": "s1",
            "sat_passes": [
                {"date": "2026-05-26", "sensor": "SWOT_Raster", "obs_val": 1.05},
            ],
        },
        {
            "name": "step_threshold_93_5ft_sweep",
            "rows": sweep_rows,
            "window_days": 30,
            "use_combined_rain": True,
            "hyps_mode": "midpoint",
            "sat_passes": [],
        },
    ]

    node_driver = r"""
const fs = require("fs");
const vm = require("vm");
const html = fs.readFileSync(process.argv[1], "utf8");
const cases = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));

const startIdx = html.indexOf("const APP_DATA = ");
const endIdx = html.indexOf("function buildScenarioInput()");
if (startIdx < 0 || endIdx < 0) throw new Error("Failed to slice JS engine from HTML");
const engineCode = html.slice(startIdx, endIdx)
  .replace(/const APP_DATA\b/, "var APP_DATA")
  .replace(/const state =/, "var state =") + '\n' + html.slice(html.indexOf("function headKey("), html.indexOf("}", html.indexOf("function headKey("))+1);

const ctx = { Math, Number, String, Array, Map, Date, Boolean, Object, JSON, isNaN, parseFloat };
vm.createContext(ctx);
vm.runInContext(engineCode, ctx);

const results = {};
for (const c of cases) {
  ctx.state.windowDays = c.window_days;
  ctx.state.hypsMode = c.hyps_mode;
  ctx.state.watchFt = 1.0;
  ctx.state.advisoryFt = 2.0;
  results[c.name] = ctx.predictOperationalSeries(c.rows, c.use_combined_rain, c.sat_passes);
}
process.stdout.write(JSON.stringify(results));
"""
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(cases, tf)
        cases_path = tf.name
    try:
        raw_js = subprocess.check_output([node_bin, "-e", node_driver, str(html_path), cases_path], text=True)
    finally:
        Path(cases_path).unlink(missing_ok=True)
    js_out = json.loads(raw_js)

    num_cols = [
        "dam_stage_ft",
        "catchment_rain_mm",
        "w2_excess_ft",
        "w2_excess_lo95_ft",
        "w2_excess_hi95_ft",
        "w2_advisory_stage_ft",
        "w2_advisory_lo95_ft",
        "w2_advisory_hi95_ft",
        "subalong_grad_cm_km",
        "subalong_grad_ft_km",
        "corridor_slope_cm_km",
        "corridor_slope_ft_km",
        "wing2_backwater_slope_cm_km",
        "kalman_bias_ft",
        "kalman_gain",
        "kalman_innovation_ft",
        "storage_adj_Mm3",
        "storage_adj_s1_Mm3",
        "storage_adj_s2_Mm3",
    ]
    max_diff_all = 0.0
    for c in cases:
        df_in = pd.DataFrame(c["rows"])
        py_df = predict_operational_series(
            df_in,
            bundle=bundle,
            window_days=c["window_days"],
            use_combined_rain=c["use_combined_rain"],
            sat_passes=c["sat_passes"] if c["sat_passes"] else None,
            hyps_mode=c["hyps_mode"],
            watch_ft=1.0,
            advisory_ft=2.0,
            basin_cfg=basin_cfg,
        )
        js_rows = js_out[c["name"]]
        assert len(js_rows) == len(py_df), f"Row count mismatch in {c['name']}"
        for i, jr in enumerate(js_rows):
            py_dt = pd.Timestamp(py_df.iloc[i]["date"]).strftime("%Y-%m-%d")
            assert jr["date"] == py_dt, f"Date mismatch in {c['name']}[{i}]: {jr['date']} vs {py_dt}"
            assert jr["advisory_tier"] == py_df.iloc[i]["advisory_tier"], f"Tier mismatch in {c['name']}[{i}]"
            for col in num_cols:
                pv = py_df.iloc[i][col]
                jv = jr[col]
                if pd.isna(pv):
                    assert jv is None, f"Null mismatch in {c['name']}[{i}].{col}: JS={jv}, PY=NaN"
                else:
                    assert jv is not None, f"Null mismatch in {c['name']}[{i}].{col}: JS=None, PY={pv}"
                    diff = abs(float(jv) - float(pv))
                    max_diff_all = max(max_diff_all, diff)
                    assert diff < 1e-9, f"Python vs HTML parity failed in {c['name']}[{i}].{col}: PY={pv}, JS={jv}, diff={diff}"

    # Verify strict two-regime step jump right at 93.49 vs 93.50 ft in sweep case
    sw = js_out["step_threshold_93_5ft_sweep"]
    w_lo = sw[14]["w2_excess_hi95_ft"] - sw[14]["w2_excess_lo95_ft"]
    w_hi = sw[15]["w2_excess_hi95_ft"] - sw[15]["w2_excess_lo95_ft"]
    w_hi2 = sw[29]["w2_excess_hi95_ft"] - sw[29]["w2_excess_lo95_ft"]
    assert abs(w_hi - w_hi2) < 1e-9 and w_lo > 2.0 * w_hi, "Step scale transition failed at 93.5 ft threshold"
    print(
        f"[PASS] Python vs. HTML JS prediction & APP_DATA parity OK | "
        f"4 scenarios ({len(num_cols)} numeric cols + tier), max |PY - JS| = {max_diff_all:.2e}"
    )


# ---------------------------------------------------------------------------
# Markdown Table Parsing & Manuscript / README <-> CSV Parity Checks
# ---------------------------------------------------------------------------
def _clean_cell(s: str) -> str:
    s = s.strip()
    s = re.sub(r"[*`]", "", s)
    s = s.replace("−", "-").replace("–", "-").replace("—", "-")
    return s.strip()


def _parse_float(s: str) -> float:
    s = _clean_cell(s).replace("%", "").replace("+", "").strip()
    return float(s)


def _extract_md_tables(md_text: str) -> List[Tuple[str, List[str], List[List[str]]]]:
    """Return list of (preceding_context_line, headers, rows) for every markdown table."""
    lines = md_text.splitlines()
    tables = []
    i = 0
    while i < len(lines):
        if lines[i].strip().startswith("|") and i + 1 < len(lines) and re.match(r"^\|\s*[-:]+", lines[i + 1].strip()):
            ctx = ""
            for k in range(i - 1, max(-1, i - 6), -1):
                if lines[k].strip():
                    ctx = lines[k].strip()
                    break
            headers = [_clean_cell(c) for c in lines[i].strip().strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [_clean_cell(c) for c in lines[i].strip().strip("|").split("|")]
                rows.append(cells)
                i += 1
            tables.append((ctx, headers, rows))
        else:
            i += 1
    return tables


def _assert_close(actual: float, expected: float, tol: float, label: str) -> None:
    if abs(actual - expected) > tol:
        raise AssertionError(f"TABLE-CSV PARITY MISMATCH [{label}]: doc={actual} vs csv={expected} (tol={tol})")


def _load_audit_06() -> dict:
    spec = importlib.util.spec_from_file_location("m06", ROOT / "scripts" / "06_latency_and_persistence_audit.py")
    m06 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m06)
    return m06.compute_audit_tables()


def verify_readme_table_parity(readme_text: str) -> int:
    loyo = pd.read_csv(ROOT / "results" / "table_loyo_wing2_head.csv").set_index("model")
    roll = pd.read_csv(ROOT / "results" / "table_rolling_wing2_head.csv").set_index("model")
    alert = pd.read_csv(ROOT / "results" / "table_alert_skill_and_storage.csv")
    al_l = alert[alert["cv_mode"].astype(str).str.startswith("LOYO")].set_index("model")
    al_r = alert[alert["cv_mode"].astype(str).str.startswith("Rolling")].set_index("model")

    name_map = {
        "B0": "B0_FlatLake",
        "M1": "M1_Harmonic_DOY",
        "M1b": "M1b_StageOnly",
        "M2a": "M2a_DamRain_30d",
        "M2b": "M2b_ERA5_Catchment_30d",
        "M2d": "M2d_CatchmentEns_30d",
        "M3": "M3_StageOnly_Kalman",
        "M3a": "M3a_ERA5_30d_Kalman",
        "M3b": "M3b_CatchmentEns_30d_Kalman",
    }
    tables = _extract_md_tables(readme_text)
    assert len(tables) >= 1, "No validation table found in README.md"
    _, _, rows = tables[0]
    checked = 0
    for r in rows:
        prefix = r[0].split(":")[0].strip()
        assert prefix in name_map, f"Unmapped README model tier: {r[0]}"
        m = name_map[prefix]
        lm, lft = [_parse_float(x) for x in r[1].split("/")]
        _assert_close(lm, loyo.loc[m, "rmse"], 0.001, f"README {m} LOYO rmse_m")
        _assert_close(lft, loyo.loc[m, "rmse_ft"], 0.01, f"README {m} LOYO rmse_ft")
        _assert_close(_parse_float(r[2]), loyo.loc[m, "r2"], 0.001, f"README {m} LOYO r2")
        if r[3] != "-":
            c90, c95 = [_parse_float(x) for x in r[3].split("/")]
            _assert_close(c90, loyo.loc[m, "cov90"] * 100.0, 0.1, f"README {m} LOYO cov90")
            _assert_close(c95, loyo.loc[m, "cov95"] * 100.0, 0.1, f"README {m} LOYO cov95")
        rm, rft = [_parse_float(x) for x in r[4].split("/")]
        _assert_close(rm, roll.loc[m, "rmse"], 0.001, f"README {m} Roll rmse_m")
        _assert_close(rft, roll.loc[m, "rmse_ft"], 0.01, f"README {m} Roll rmse_ft")
        _assert_close(_parse_float(r[5]), roll.loc[m, "r2"], 0.001, f"README {m} Roll r2")
        red_l, red_r = [_parse_float(x) for x in r[6].split("/")]
        _assert_close(red_l, al_l.loc[m, "storage_err_red_dd_pct"], 0.1, f"README {m} LOYO stor_red")
        _assert_close(red_r, al_r.loc[m, "storage_err_red_dd_pct"], 0.1, f"README {m} Roll stor_red")
        checked += 1
    assert checked == len(name_map), f"Expected {len(name_map)} README rows, checked {checked}"
    return checked


def verify_manuscript_table_parity(md_text: str) -> int:
    """Verify Tables 2, 3, 4, 5, 7, 8, 9, and 10 in the Paper 2 v1.6 manuscript against CSVs & 06 audit."""
    loyo = pd.read_csv(ROOT / "results" / "table_loyo_wing2_head.csv").set_index("model")
    roll = pd.read_csv(ROOT / "results" / "table_rolling_wing2_head.csv").set_index("model")
    sens = pd.read_csv(ROOT / "results" / "table_loyo_wing2_head_sens.csv").set_index("model")
    slp = pd.read_csv(ROOT / "results" / "table_loyo_and_rolling_slopes.csv")
    alert = pd.read_csv(ROOT / "results" / "table_alert_skill_and_storage.csv")
    s1s2 = pd.read_csv(ROOT / "results" / "table_s1s2_assimilation_sensitivity.csv")
    ret = pd.read_csv(ROOT / "results" / "retrain_v1_6" / "retrain_v1_6_tables.csv")
    aud06 = _load_audit_06()

    tables = _extract_md_tables(md_text)
    by_num: Dict[int, List[List[str]]] = {}
    for ctx, _, rows in tables:
        mt = re.search(r"Table\s+(\d+)\.", ctx)
        if mt:
            by_num[int(mt.group(1))] = rows

    checked_cells = 0

    # --- Table 2: LOYO, Rolling, and Expanded Sensitivity ---
    assert 2 in by_num, "Manuscript missing Table 2"
    t2_map = {
        "B0": "B0_FlatLake",
        "M1": "M1_Harmonic_DOY",
        "M1b": "M1b_StageOnly",
        "M2a (15d)": "M2a_DamRain_15d",
        "M2a (30d)": "M2a_DamRain_30d",
        "M2b": "M2b_ERA5_Catchment_30d",
        "M2c": "M2c_CHIRPS_Catchment_30d",
        "M2d (15d)": "M2d_CatchmentEns_15d",
        "M2d (30d)": "M2d_CatchmentEns_30d",
        "M2e (15d)": "M2e_Combined_15d",
        "M2e (30d)": "M2e_Combined_30d",
        "M2f": "M2f_Combined_30d_Huber",
        "M2g": "M2g_Combined_30d_Quantile",
        "M2h": "M2h_Combined_30d_HGBR",
        "M3": "M3_StageOnly_Kalman",
        "M3a": "M3a_ERA5_30d_Kalman",
        "M3b": "M3b_CatchmentEns_30d_Kalman",
        "M3c": "M3c_Combined_30d_Kalman",
        "M3d": "M3d_Combined_15d_Kalman",
    }
    for r in by_num[2]:
        lbl = r[0]
        if "Sensitivity" in lbl:
            m = "M3b_CatchmentEns_30d_Kalman"
            lm, lft = [_parse_float(x) for x in r[1].split("/")]
            _assert_close(lm, sens.loc[m, "rmse"], 0.001, "T2 sens rmse_m")
            _assert_close(lft, sens.loc[m, "rmse_ft"], 0.01, "T2 sens rmse_ft")
            _assert_close(_parse_float(r[2]), sens.loc[m, "mae"], 0.001, "T2 sens mae")
            _assert_close(_parse_float(r[3]), sens.loc[m, "r2"], 0.001, "T2 sens r2")
            _assert_close(_parse_float(r[4]), sens.loc[m, "rmse_dd"], 0.001, "T2 sens rmse_dd")
            c90, c95 = [_parse_float(x) for x in r[5].split("/")]
            _assert_close(c90, sens.loc[m, "cov90"] * 100.0, 0.1, "T2 sens cov90")
            _assert_close(c95, sens.loc[m, "cov95"] * 100.0, 0.1, "T2 sens cov95")
            _assert_close(_parse_float(r[6]), sens.loc[m, "width90_ft"], 0.01, "T2 sens width90_ft")
            checked_cells += 8
            continue
        code = lbl.split(":")[0].strip()
        if code in ("M2a", "M2d", "M2e"):
            code = f"{code} (15d)" if "(15d)" in lbl else f"{code} (30d)"
        assert code in t2_map, f"Unmapped Table 2 row: {lbl}"
        m = t2_map[code]
        lm, lft = [_parse_float(x) for x in r[1].split("/")]
        _assert_close(lm, loyo.loc[m, "rmse"], 0.001, f"T2 {m} LOYO rmse_m")
        _assert_close(lft, loyo.loc[m, "rmse_ft"], 0.01, f"T2 {m} LOYO rmse_ft")
        _assert_close(_parse_float(r[2]), loyo.loc[m, "mae"], 0.001, f"T2 {m} LOYO mae")
        _assert_close(_parse_float(r[3]), loyo.loc[m, "r2"], 0.001, f"T2 {m} LOYO r2")
        _assert_close(_parse_float(r[4]), loyo.loc[m, "rmse_dd"], 0.001, f"T2 {m} LOYO rmse_dd")
        if r[5] != "-":
            c90, c95 = [_parse_float(x) for x in r[5].split("/")]
            _assert_close(c90, loyo.loc[m, "cov90"] * 100.0, 0.1, f"T2 {m} LOYO cov90")
            _assert_close(c95, loyo.loc[m, "cov95"] * 100.0, 0.1, f"T2 {m} LOYO cov95")
            _assert_close(_parse_float(r[6]), loyo.loc[m, "width90_ft"], 0.01, f"T2 {m} LOYO w90")
        rm, rft = [_parse_float(x) for x in r[7].split("/")]
        _assert_close(rm, roll.loc[m, "rmse"], 0.001, f"T2 {m} Roll rmse_m")
        _assert_close(rft, roll.loc[m, "rmse_ft"], 0.01, f"T2 {m} Roll rmse_ft")
        _assert_close(_parse_float(r[8]), roll.loc[m, "r2"], 0.001, f"T2 {m} Roll r2")
        if r[9] != "-":
            rc90, rc95 = [_parse_float(x) for x in r[9].split("/")]
            _assert_close(rc90, roll.loc[m, "cov90"] * 100.0, 0.1, f"T2 {m} Roll cov90")
            _assert_close(rc95, roll.loc[m, "cov95"] * 100.0, 0.1, f"T2 {m} Roll cov95")
        checked_cells += 10

    # --- Table 3: Dynamic Slopes ---
    assert 3 in by_num, "Manuscript missing Table 3"
    cur_tgt = None
    tgt_map = {
        "Subalong": "Subalong_Constriction_Grad_cm_km",
        "Corridor": "Corridor_10_55km_Slope_cm_km",
        "Wing 2": "Wing2_Backwater_Slope_cm_km",
    }
    sl_m_map = {
        "B0": "B0_FlatLake",
        "M1": "M1_Harmonic_DOY",
        "M2a": "M2a_DamRain_30d",
        "M2d": "M2d_CatchmentEns_30d",
        "M2e": "M2e_Combined_30d",
        "M3b": "M3b_CatchmentEns_30d_Kalman",
        "M3c": "M3c_Combined_30d_Kalman",
    }
    for r in by_num[3]:
        if r[0]:
            for k, v in tgt_map.items():
                if k in r[0]:
                    cur_tgt = v
                    break
        m = sl_m_map[r[1].split(":")[0].strip()]
        rl = slp[(slp["target"] == cur_tgt) & (slp["cv_mode"] == "loyo") & (slp["model"] == m)].iloc[0]
        rr = slp[(slp["target"] == cur_tgt) & (slp["cv_mode"] == "rolling") & (slp["model"] == m)].iloc[0]
        _assert_close(_parse_float(r[2]), rl["rmse"], 0.001, f"T3 {cur_tgt} {m} LOYO rmse")
        _assert_close(_parse_float(r[3]), rl["mae"], 0.001, f"T3 {cur_tgt} {m} LOYO mae")
        _assert_close(_parse_float(r[4]), rl["r2"], 0.001, f"T3 {cur_tgt} {m} LOYO r2")
        if r[5] != "-":
            c90, c95 = [_parse_float(x) for x in r[5].split("/")]
            _assert_close(c90, rl["cov90"] * 100.0, 0.1, f"T3 {cur_tgt} {m} LOYO cov90")
            _assert_close(c95, rl["cov95"] * 100.0, 0.1, f"T3 {cur_tgt} {m} LOYO cov95")
        _assert_close(_parse_float(r[6]), rr["rmse"], 0.001, f"T3 {cur_tgt} {m} Roll rmse")
        _assert_close(_parse_float(r[7]), rr["r2"], 0.001, f"T3 {cur_tgt} {m} Roll r2")
        if r[8] != "-":
            rc90, rc95 = [_parse_float(x) for x in r[8].split("/")]
            _assert_close(rc90, rr["cov90"] * 100.0, 0.1, f"T3 {cur_tgt} {m} Roll cov90")
            _assert_close(rc95, rr["cov95"] * 100.0, 0.1, f"T3 {cur_tgt} {m} Roll cov95")
        checked_cells += 8

    # --- Table 4: Alert Skill & Storage ---
    assert 4 in by_num, "Manuscript missing Table 4"
    cur_cv = None
    al_m_map = {
        "B0": "B0_FlatLake",
        "M1": "M1_Harmonic_DOY",
        "M1b": "M1b_StageOnly",
        "M2a": "M2a_DamRain_30d",
        "M2b": "M2b_ERA5_Catchment_30d",
        "M2d": "M2d_CatchmentEns_30d",
        "M3": "M3_StageOnly_Kalman",
        "M3a": "M3a_ERA5_30d_Kalman",
        "M3b": "M3b_CatchmentEns_30d_Kalman",
        "M3c": "M3c_Combined_30d_Kalman",
    }
    for r in by_num[4]:
        if r[0]:
            cur_cv = "LOYO" if "LOYO" in r[0] else "Rolling"
        m = al_m_map[r[1].split(":")[0].strip()]
        row_csv = alert[(alert["cv_mode"].astype(str).str.startswith(cur_cv)) & (alert["model"] == m)].iloc[0]
        _assert_close(_parse_float(r[2]), row_csv["watch_1ft_pod"], 0.001, f"T4 {cur_cv} {m} w_pod")
        _assert_close(_parse_float(r[3]), row_csv["watch_1ft_far"], 0.001, f"T4 {cur_cv} {m} w_far")
        _assert_close(_parse_float(r[4]), row_csv["watch_1ft_csi"], 0.001, f"T4 {cur_cv} {m} w_csi")
        _assert_close(_parse_float(r[5]), row_csv["advisory_2ft_pod"], 0.001, f"T4 {cur_cv} {m} a_pod")
        _assert_close(_parse_float(r[6]), row_csv["advisory_2ft_far"], 0.001, f"T4 {cur_cv} {m} a_far")
        stor_mid = float(r[7].split("[")[0].strip())
        _assert_close(stor_mid, row_csv["storage_mae_dd_Mm3"], 0.01, f"T4 {cur_cv} {m} stor_mae")
        _assert_close(_parse_float(r[8]), row_csv["storage_err_red_dd_pct"], 0.1, f"T4 {cur_cv} {m} stor_red")
        _assert_close(_parse_float(r[9]), row_csv["storage_max_err_Mm3"], 0.1, f"T4 {cur_cv} {m} stor_max")
        checked_cells += 8

    # --- Table 5: S1/S2 Sensitivity ---
    assert 5 in by_num, "Manuscript missing Table 5"
    s_map = {
        "S0": "S0_Prior_Only_M2d",
        "S1": "S1_S1S2_Only_CalibratedR",
        "S2": "S2_S1S2_Only_NaiveLowR_0.15m",
        "S3": "S3_SWOT_ATL13_Primary_M3b",
        "S4": "S4_MultiSensor_SWOT_ATL13_S1S2_CalibratedR",
        "S5": "S5_GapStress_50pctSWOT_Only",
        "S6": "S6_GapStress_50pctSWOT_Plus_S1S2",
    }
    for r in by_num[5]:
        sc = s_map[r[0].split(":")[0].strip()]
        rl = s1s2[(s1s2["cv_mode"].astype(str).str.startswith("LOYO")) & (s1s2["scenario"] == sc)].iloc[0]
        rr = s1s2[(s1s2["cv_mode"].astype(str).str.startswith("Rolling")) & (s1s2["scenario"] == sc)].iloc[0]
        lm, lft = [_parse_float(x) for x in r[1].split("/")]
        _assert_close(lm, rl["rmse"], 0.001, f"T5 {sc} LOYO rmse_m")
        _assert_close(lft, rl["rmse_ft"], 0.01, f"T5 {sc} LOYO rmse_ft")
        _assert_close(_parse_float(r[2]), rl["r2"], 0.001, f"T5 {sc} LOYO r2")
        c90, c95 = [_parse_float(x) for x in r[3].split("/")]
        _assert_close(c90, rl["cov90"] * 100.0, 0.1, f"T5 {sc} LOYO cov90")
        _assert_close(c95, rl["cov95"] * 100.0, 0.1, f"T5 {sc} LOYO cov95")
        rm, rft = [_parse_float(x) for x in r[4].split("/")]
        _assert_close(rm, rr["rmse"], 0.001, f"T5 {sc} Roll rmse_m")
        _assert_close(rft, rr["rmse_ft"], 0.01, f"T5 {sc} Roll rmse_ft")
        _assert_close(_parse_float(r[5]), rr["r2"], 0.001, f"T5 {sc} Roll r2")
        checked_cells += 8

    # --- Table 7, 8, 9 vs 06_latency_and_persistence_audit.py ---
    if 7 in by_num:
        t7_by_name = {x["stratum"]: x for x in aud06["table_7_strata"]}
        for r in by_num[7]:
            if r[0] in t7_by_name:
                ref = t7_by_name[r[0]]
                _assert_close(float(r[1]), ref["n"], 0.0, f"T7 {r[0]} n")
                rm, rft = [_parse_float(x) for x in r[2].split("/")]
                _assert_close(rm, ref["rmse_m"], 0.001, f"T7 {r[0]} rmse_m")
                _assert_close(rft, ref["rmse_ft"], 0.01, f"T7 {r[0]} rmse_ft")
                _assert_close(_parse_float(r[3]), ref["bias_m"], 0.001, f"T7 {r[0]} bias")
                _assert_close(_parse_float(r[4]), ref["r2"], 0.001, f"T7 {r[0]} r2")
                checked_cells += 5

    if 8 in by_num:
        t8_by_name = {x["regime"]: x for x in aud06["table_8_latency"]}
        for r in by_num[8]:
            assert r[0] in t8_by_name, f"Unmapped Table 8 row: {r[0]}"
            ref = t8_by_name[r[0]]
            _assert_close(_parse_float(r[1]), ref["rmse_all_m"], 0.0005, f"T8 {r[0]} all")
            _assert_close(_parse_float(r[2]), ref["rmse_low_m"], 0.0005, f"T8 {r[0]} low")
            _assert_close(_parse_float(r[3]), ref["rmse_2020_23_m"], 0.0005, f"T8 {r[0]} 2020-23")
            _assert_close(_parse_float(r[4]), ref["rmse_2024_26_m"], 0.0005, f"T8 {r[0]} 2024-26")
            expected_adv = f"{ref['adv_tp']}/{ref['adv_n']} (FP={ref['adv_fp']})"
            assert r[5] == expected_adv, f"T8 {r[0]} adv mismatch: {r[5]} vs {expected_adv}"
            checked_cells += 5

    if 9 in by_num:
        t9_by_name = {x["tau_b_label"]: x for x in aud06["table_9_fixed_tau"]}
        for r in by_num[9]:
            key = r[0].replace("∞", "inf").strip()
            assert key in t9_by_name, f"Unmapped Table 9 row: {r[0]}"
            ref = t9_by_name[key]
            _assert_close(_parse_float(r[1]), ref["rmse_m"], 0.0005, f"T9 {key} rmse_m")
            _assert_close(_parse_float(r[2]), ref["rmse_ft"], 0.001, f"T9 {key} rmse_ft")
            _assert_close(_parse_float(r[3]), ref["r2"], 0.001, f"T9 {key} r2")
            checked_cells += 3

    # --- Table 10: Operational Ablation & Open-Meteo Historical Forecast Proxy vs retrain_v1_6_tables.csv ---
    if 10 in by_num:
        ret_idx = ret.set_index(["model", "cv_mode"])
        for r in by_num[10]:
            m_key = r[0].strip()
            cv_key = r[1].strip().lower()
            assert (m_key, cv_key) in ret_idx.index, f"Unmapped Table 10 row: ({m_key}, {cv_key})"
            ref = ret_idx.loc[(m_key, cv_key)]
            _assert_close(float(r[2]), float(ref["n"]), 0.0, f"T10 {m_key} n")
            rm, rft = [_parse_float(x) for x in r[3].split("/")]
            _assert_close(rm, float(ref["rmse_m"]), 0.0005, f"T10 {m_key} rmse_m")
            _assert_close(rft, float(ref["rmse_ft"]), 0.001, f"T10 {m_key} rmse_ft")
            _assert_close(_parse_float(r[4]), float(ref["r2"]), 0.0005, f"T10 {m_key} r2")
            assert r[5].strip() == str(ref["watch_hits"]), f"T10 {m_key} watch_hits"
            assert r[6].strip() == str(ref["adv_hits"]), f"T10 {m_key} adv_hits"
            _assert_close(_parse_float(r[7]), float(ref["stor_mae_dd_mcm"]), 0.01, f"T10 {m_key} stor_mae")
            checked_cells += 7

    return checked_cells


def test_cross_script_and_table_parity(manuscript_path: Optional[Path] = None, require_manuscript: bool = False) -> None:
    # 1. Step-scale uniqueness invariant in oof_loyo_wing2_head.csv & zero-delay replay parity in script 06
    oof = pd.read_csv(ROOT / "results" / "oof_loyo_wing2_head.csv")
    for mname in ("M1_Harmonic_DOY", "M1b_StageOnly", "M2a_DamRain_30d", "M2b_ERA5_Catchment_30d", "M2d_CatchmentEns_30d", "M2e_Combined_30d"):
        sub = oof[oof["model"] == mname]
        for yr, g in sub.groupby("year"):
            n_uniq = int(g["sd_pred"].round(10).nunique())
            assert n_uniq <= 2, f"STEP-SCALE VIOLATION: {mname} year {yr} has {n_uniq} unique sd_pred values (expected <=2)"

    aud06 = _load_audit_06()
    assert aud06["max_zero_delay_replay_diff_m"] < 1e-12, (
        f"Script 06 zero-delay replay mismatch: {aud06['max_zero_delay_replay_diff_m']}"
    )

    # 2. Cross-script parity between 02_models_and_validation.py CSVs and 07_retrain_operational_ablation.py CSV
    loyo = pd.read_csv(ROOT / "results" / "table_loyo_wing2_head.csv").set_index("model")
    roll = pd.read_csv(ROOT / "results" / "table_rolling_wing2_head.csv").set_index("model")
    alert = pd.read_csv(ROOT / "results" / "table_alert_skill_and_storage.csv")
    ret = pd.read_csv(ROOT / "results" / "retrain_v1_6" / "retrain_v1_6_tables.csv").set_index(["model", "cv_mode"])
    pairs = [
        ("M1b_StageOnly", "M1b_StageOnly"),
        ("M3_StageOnly_Kalman", "M1b_StageOnly_Kalman_0_0d"),
        ("M2b_ERA5_Catchment_30d", "M2b_ERA5_30d_rlag0d"),
        ("M3a_ERA5_30d_Kalman", "M2b_ERA5_30d_rlag0d_Kalman_orig_0_0d"),
        ("M2d_CatchmentEns_30d", "M2d_Ens_30d_Concave"),
        ("M3b_CatchmentEns_30d_Kalman", "M2d_Ens_30d_Concave_Kalman_orig_0_0d"),
    ]
    for m02, m07 in pairs:
        for cv, tbl, cv_pref in [("loyo", loyo, "LOYO"), ("rolling", roll, "Rolling")]:
            r07 = ret.loc[(m07, cv)]
            al_row = alert[(alert["cv_mode"].astype(str).str.startswith(cv_pref)) & (alert["model"] == m02)].iloc[0]
            _assert_close(float(r07["rmse_m"]), float(tbl.loc[m02, "rmse"]), 0.0001, f"02 vs 07 {m02} {cv} rmse")
            _assert_close(float(r07["r2"]), float(tbl.loc[m02, "r2"]), 0.0001, f"02 vs 07 {m02} {cv} r2")
            _assert_close(float(r07["stor_mae_dd_mcm"]), float(al_row["storage_mae_dd_Mm3"]), 0.01, f"02 vs 07 {m02} {cv} stor")

    # 3. README.md table parity
    readme_n = verify_readme_table_parity((ROOT / "README.md").read_text(encoding="utf-8"))
    print(
        f"[PASS] Cross-script (02/06/07), step-scale invariant, & README table parity OK "
        f"({readme_n} README rows)."
    )

    if manuscript_path is not None or require_manuscript:
        test_manuscript_table_parity(manuscript_path=manuscript_path, require_manuscript=require_manuscript)


def test_manuscript_table_parity(manuscript_path: Optional[Path] = None, require_manuscript: bool = False) -> None:
    """Verify external manuscript markdown tables (Tables 2-5 & 7-10) against CSVs if present."""
    ms_candidates = []
    if manuscript_path is not None:
        ms_candidates.append(manuscript_path)
    if "KAPTAI_MANUSCRIPT_MD" in os.environ:
        ms_candidates.append(Path(os.environ["KAPTAI_MANUSCRIPT_MD"]))
    ms_candidates.extend(
        [
            ROOT / "drafts" / "Kaptai_Paper2_Manuscript_v1_6.md",
            ROOT.parent / "drafts" / "Kaptai_Paper2_Manuscript_v1_6.md",
        ]
    )
    ms_found = next((p for p in ms_candidates if p.exists()), None)
    if ms_found is None:
        if require_manuscript:
            raise FileNotFoundError(f"Manuscript markdown not found in {ms_candidates}")
        print("[PASS] Manuscript table parity skipped (external manuscript markdown not bundled in repo).")
    else:
        ms_cells = verify_manuscript_table_parity(ms_found.read_text(encoding="utf-8"))
        print(
            f"[PASS] Manuscript ({ms_found.name}: {ms_cells} cells across Tables 2-5 & 7-10) CSV parity OK!"
        )


def test_streamlit_headless() -> None:
    """Execute app/streamlit_app.py headlessly via Streamlit AppTest and verify zero exceptions."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=20)
    at.run()
    assert not at.exception, f"Streamlit Open-Data Demo crashed: {at.exception}"
    assert len(at.warning) >= 1, "Mandatory Advisory & Datum-Safety banner missing!"
    assert len(at.metric) >= 5, "Expected 5 KPI metrics on Tab 1"

    mode_sb = [sb for sb in at.sidebar.selectbox if sb.label == "Input Data Mode"][0]
    mode_sb.select("Interactive 30-Day Scenario Simulator").run()
    assert not at.exception, f"Streamlit Interactive Simulator crashed: {at.exception}"
    print("[PASS] Headless Streamlit AppTest OK | Open-Data Demo & Interactive Simulator rendered with zero exceptions.")


def test_public_privacy_audit() -> None:
    public_csvs = (
        list((ROOT / "results").rglob("*.csv"))
        + list((ROOT / "data" / "processed").glob("public_*.csv"))
    )
    assert len(public_csvs) >= 9, "Expected public result/demo/S1-S2 CSVs missing"
    for p in public_csvs:
        cols = set(pd.read_csv(p, nrows=2).columns)
        leak = cols & FORBIDDEN_PUBLIC_COLUMNS
        assert not leak, f"PRIVACY VIOLATION in {p}: found {leak}"
        assert "stage_ft" not in cols, f"PRIVACY VIOLATION in {p}: raw BPDB stage_ft column present"

    for jf in [ROOT / "results" / "trained_operational_model.json"] + list(CONFIGS_DIR.glob("*.json")):
        txt = jf.read_text(encoding="utf-8")
        for bad in ("Water Level(12AM)", "BPDB_QC_Final_Dataset", "Rain-Fall(inch)"):
            assert bad not in txt, f"PRIVACY VIOLATION in {jf}: {bad}"

    figs = sorted((ROOT / "results" / "figures").glob("*.png"))
    assert len(figs) == 5, f"Expected 5 figures, found {len(figs)}"
    print(f"[PASS] Privacy audit OK | Audited {len(public_csvs)} public CSVs, configs, model JSON, and {len(figs)} figures — ZERO BPDB leakage.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify configs, engine, Python-HTML parity, CSV-table parity, Streamlit, and privacy.")
    ap.add_argument("--manuscript", default=None, help="Optional explicit path to manuscript markdown for table parity audit.")
    ap.add_argument("--require-manuscript", action="store_true", help="Fail if manuscript markdown is missing.")
    args = ap.parse_args()

    ms_path = Path(args.manuscript) if args.manuscript else None
    sections = [
        ("basin_configs", lambda: test_basin_configs()),
        ("engine_inference", lambda: test_engine_inference()),
        ("python_html_prediction_parity", lambda: test_python_html_prediction_parity()),
        ("cross_script_and_readme_parity", lambda: test_cross_script_and_table_parity()),
        ("manuscript_table_parity", lambda: test_manuscript_table_parity(manuscript_path=ms_path, require_manuscript=args.require_manuscript)),
        ("streamlit_headless", lambda: test_streamlit_headless()),
        ("public_privacy_audit", lambda: test_public_privacy_audit()),
    ]
    failures: List[Tuple[str, str]] = []
    for name, fn in sections:
        try:
            fn()
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            print(f"[FAIL] {name}: {msg}")
            failures.append((name, msg))

    print(f"\n=== AUDIT SUMMARY: {len(sections) - len(failures)}/{len(sections)} sections passed, {len(failures)} failed ===")
    if failures:
        for name, msg in failures:
            print(f"  - {name}: {msg}")
        sys.exit(1)


if __name__ == "__main__":
    main()

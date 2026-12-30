#!/usr/bin/env python3
"""
Python-vs-Browser Parity Suite for kaptai-vdwg (Work Order 1, Task 3).

Runs identical made-up inputs through BOTH:
  - Python engine / Streamlit helpers (app/vdwg_engine.py & app/streamlit_app.py)
  - Browser app (kaptai_vdwg_app.html executed in headless Chromium via Playwright)

Verifies:
  1. 30-day and 15-day windows, with and without dam_rain_mm, with and without a
     satellite pass (in-window SWOT, pre-window ATL13, and ignored future pass).
  2. All 4 Open-Data Demo presets (30-day and 15-day views) plus exact notices.
  3. Every rejected CSV input case (identical rejections in browser and Python).
  4. Warning/notice parity (blank middle stage fill, old gap drop, short history,
     >3 ft jump, future satellite pass ignored, pre-window satellite pass).
  5. Simulator mode and Live Open-Meteo mode (simulated HTTP: ok, null rain gap,
     HTTP 500 failure — verifying yesterday Asia/Dhaka cutoff, no forecast days,
     and zero demo fallback).
  6. Headless Streamlit AppTest checks for Demo, CSV (no file), Simulator, and
     Live (before fetch) modes.
  7. Pass thresholds: Wing 2 excess & both 95% limits agree within 0.001 ft;
     Subalong gradient, corridor slope, and storage match; tiers and rejections
     are identical.

All test inputs are synthetic/made up; zero BPDB data or live internet calls.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import pathlib
import re
import sys
from typing import Dict, List, Optional, Tuple

import pandas as pd
from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from basin_config import DEFAULT_BASIN_CONFIG, load_basin_config
from streamlit_app import build_synthetic_open_demo_window
from vdwg_engine import (
    DEFAULT_MODEL_PATH,
    build_live_input_df,
    build_simulator_input_df,
    fetch_open_meteo_catchment_rainfall,
    last_day_str,
    load_model_bundle,
    parse_csv_text,
    predict_operational_series,
    run_operational_advisory,
    today_dhaka_str,
    validate_operational_dataframe,
)

TOL_FT = 0.001
TOL_SLOPE = 0.005
TOL_STORAGE = 0.01

FAILS = 0


def check(name: str, ok: bool, info: str = "") -> None:
    global FAILS
    if not ok:
        FAILS += 1
    status = "PASS" if ok else "FAIL"
    print(f"{status} {name}" + (f" | {info}" if info else ""))


def compare_series(
    label: str,
    py_df: pd.DataFrame,
    js_rows: List[dict],
    *,
    tol_ft: float = TOL_FT,
    tol_slope: float = TOL_SLOPE,
    tol_storage: float = TOL_STORAGE,
) -> None:
    if len(py_df) != len(js_rows):
        check(label, False, f"length mismatch PY={len(py_df)} JS={len(js_rows)}")
        return

    max_exc = 0.0
    max_lo95 = 0.0
    max_hi95 = 0.0
    max_sub = 0.0
    max_cor = 0.0
    max_stor = 0.0
    tier_ok = True
    date_ok = True

    for i, jr in enumerate(js_rows):
        pr = py_df.iloc[i]
        py_date = pd.Timestamp(pr["date"]).strftime("%Y-%m-%d")
        if py_date != jr["date"]:
            date_ok = False
        if str(pr["advisory_tier"]) != str(jr["advisory_tier"]):
            tier_ok = False
        max_exc = max(max_exc, abs(float(pr["w2_excess_ft"]) - float(jr["w2_excess_ft"])))
        max_lo95 = max(max_lo95, abs(float(pr["w2_excess_lo95_ft"]) - float(jr["w2_excess_lo95_ft"])))
        max_hi95 = max(max_hi95, abs(float(pr["w2_excess_hi95_ft"]) - float(jr["w2_excess_hi95_ft"])))
        max_sub = max(max_sub, abs(float(pr["subalong_grad_cm_km"]) - float(jr["subalong_grad_cm_km"])))
        max_cor = max(max_cor, abs(float(pr["corridor_slope_cm_km"]) - float(jr["corridor_slope_cm_km"])))
        max_stor = max(max_stor, abs(float(pr["storage_adj_Mm3"]) - float(jr["storage_adj_Mm3"])))

    ok = (
        date_ok
        and tier_ok
        and max_exc <= tol_ft
        and max_lo95 <= tol_ft
        and max_hi95 <= tol_ft
        and max_sub <= tol_slope
        and max_cor <= tol_slope
        and max_stor <= tol_storage
    )
    info = (
        f"n={len(py_df)} dExc={max_exc:.2e}ft dLo95={max_lo95:.2e}ft dHi95={max_hi95:.2e}ft "
        f"dSub={max_sub:.2e} dCor={max_cor:.2e} dStor={max_stor:.2e} "
        f"tier={py_df.iloc[-1]['advisory_tier'].split()[0]}"
    )
    check(label, ok, info)


class _MockResponse:
    def __init__(self, status_code: int, payload: Optional[dict] = None):
        self.status_code = status_code
        self._payload = payload or {}

    def json(self) -> dict:
        return self._payload


def run_parity_suite() -> int:
    bundle = load_model_bundle(DEFAULT_MODEL_PATH)
    basin_cfg = load_basin_config(DEFAULT_BASIN_CONFIG)
    demo_df = pd.read_csv(ROOT / "data" / "processed" / "public_satellite_demo_bundle.csv", parse_dates=["date"])
    html_uri = (ROOT / "kaptai_vdwg_app.html").resolve().as_uri()

    today_dhaka = dt.date.fromisoformat(today_dhaka_str("Asia/Dhaka"))
    yesterday_dhaka = dt.date.fromisoformat(last_day_str("Asia/Dhaka"))

    # Made-up 90-day synthetic operational series (zero BPDB data)
    n_days = 90
    days = [yesterday_dhaka - dt.timedelta(days=n_days - 1 - i) for i in range(n_days)]
    stages = [round(94.2 - 0.12 * i + (0.6 if i % 11 == 0 else 0.0), 2) for i in range(n_days)]
    cat_rain = [round(18.5 if i % 5 == 0 else (4.2 if i % 3 == 0 else 0.0), 2) for i in range(n_days)]
    dam_rain = [round(14.0 if i % 7 == 0 else (1.8 if i % 2 == 0 else 0.0), 2) for i in range(n_days)]

    hdr_no_dam = "date,dam_stage_ft,catchment_rain_mm"
    hdr_with_dam = "date,dam_stage_ft,catchment_rain_mm,dam_rain_mm"
    rows_no_dam = [f"{d},{s},{r}" for d, s, r in zip(days, stages, cat_rain)]
    rows_with_dam = [f"{d},{s},{r},{dr}" for d, s, r, dr in zip(days, stages, cat_rain, dam_rain)]

    def edit_row(base_rows: List[str], idx: int, text: str) -> List[str]:
        return base_rows[:idx] + [text] + base_rows[idx + 1 :]

    def build_csv(header: str, row_lines: List[str]) -> str:
        return header + "\n" + "\n".join(row_lines)

    # Simulated Open-Meteo state shared between Playwright route & Python mock http_get
    meteo_state = {"mode": "ok"}

    def make_meteo_payload(past_days: int, forecast_days: int) -> Tuple[int, Optional[dict]]:
        if meteo_state["mode"] == "down":
            return 500, None
        ds = [today_dhaka + dt.timedelta(days=k) for k in range(-past_days, forecast_days)]
        pr = [round(3.5 + (k % 5) * 1.2, 2) for k in range(len(ds))]
        if meteo_state["mode"] == "gap":
            pr[20] = None
        return 200, {"daily": {"time": [str(d) for d in ds], "precipitation_sum": pr}}

    def py_http_get(url: str, timeout: int = 8) -> _MockResponse:
        qs = dict(x.split("=") for x in url.split("?")[1].split("&"))
        code, payload = make_meteo_payload(int(qs["past_days"]), int(qs["forecast_days"]))
        return _MockResponse(code, payload)

    def pw_route(route) -> None:
        url = route.request.url
        if "api.open-meteo.com" not in url:
            route.abort()
            return
        qs = dict(x.split("=") for x in url.split("?")[1].split("&"))
        code, payload = make_meteo_payload(int(qs["past_days"]), int(qs["forecast_days"]))
        if code >= 400:
            route.fulfill(status=code, body="")
        else:
            route.fulfill(
                status=200,
                content_type="application/json",
                headers={"Access-Control-Allow-Origin": "*"},
                body=json.dumps(payload),
            )

    with sync_playwright() as p:
        browser = p.chromium.launch()
        pg = browser.new_page(viewport={"width": 1366, "height": 950})
        page_errors: List[str] = []
        pg.on("pageerror", lambda e: page_errors.append(str(e)))
        pg.route(re.compile(r"^https?://"), pw_route)
        pg.goto(html_uri)
        pg.wait_for_timeout(500)

        def js_state() -> dict:
            return pg.evaluate(
                """() => {
                  const main = document.getElementById('controlsPanel').nextElementSibling;
                  const hidden = main.classList.contains('invisible');
                  const noteEl = document.getElementById('inputNotice');
                  const notes = noteEl.classList.contains('hidden')
                    ? []
                    : Array.from(noteEl.children).map(c => c.textContent);
                  return {
                    hidden,
                    pred: state.lastPred,
                    notes,
                    csvStatus: document.getElementById('csvStatus').textContent,
                    liveStatus: document.getElementById('liveStatus').textContent,
                    tauLabel: document.getElementById('tauLabel').textContent,
                  };
                }"""
            )

        def set_window(win: int) -> None:
            pg.click("#win30Btn" if win == 30 else "#win15Btn")
            pg.wait_for_timeout(120)

        def load_csv_browser(csv_text: str) -> dict:
            pg.set_input_files(
                "#csvFileInput",
                files=[{"name": "synth.csv", "mimeType": "text/csv", "buffer": csv_text.encode("utf-8")}],
            )
            pg.wait_for_timeout(200)
            return js_state()

        def set_manual_pass(enable: bool, p_date: str = "", sensor: str = "SWOT_Raster", obs_val: float = 1.10) -> None:
            pg.evaluate(
                """([en, d, s, v]) => {
                  state.enableSat = true;
                  document.getElementById('enableSatChk').checked = true;
                  state.useManualPass = en;
                  document.getElementById('useManualPassChk').checked = en;
                  document.getElementById('manualPassFields').classList.toggle('hidden', !en);
                  if (d) document.getElementById('manPassDate').value = d;
                  document.getElementById('manPassSensor').value = s;
                  document.getElementById('manPassObs').value = String(v);
                  updateAll();
                }""",
                [enable, p_date, sensor, obs_val],
            )
            pg.wait_for_timeout(120)

        # ------------------------------------------------------------------
        # 1. All 4 Open-Data Demos x (30d, 15d)
        # ------------------------------------------------------------------
        preset_dates = {
            "peak_2026_06_04": pd.Timestamp("2026-06-04"),
            "sev_2024_04_23": pd.Timestamp("2024-04-23"),
            "dry_2025_05_03": pd.Timestamp("2025-05-03"),
            "mon_2025_10_17": pd.Timestamp("2025-10-17"),
        }
        pg.select_option("#dataModeSelect", "demo")
        for preset_key, end_dt in preset_dates.items():
            pg.select_option("#presetSelect", preset_key)
            for win in (30, 15):
                set_window(win)
                js_s = js_state()
                py_op, py_sat = build_synthetic_open_demo_window(demo_df, end_dt, window_days=win)
                py_res = run_operational_advisory(
                    py_op,
                    bundle,
                    data_mode="demo",
                    window_days=win,
                    use_combined_rain=False,
                    sat_passes=py_sat,
                    basin_cfg=basin_cfg,
                )
                compare_series(f"demo {preset_key} ({win}d)", py_res["pred"], js_s["pred"])
                check(
                    f"demo {preset_key} ({win}d) notices match",
                    py_res["notices"] == js_s["notes"],
                    f"PY={py_res['notices']} vs JS={js_s['notes']}",
                )

        # ------------------------------------------------------------------
        # 2. CSV Operational Matrix: (30d, 15d) x (no dam rain, with dam rain)
        #    x (no satellite pass, with satellite pass)
        # ------------------------------------------------------------------
        pg.select_option("#dataModeSelect", "csv")
        js_empty = js_state()
        py_empty = run_operational_advisory(None, bundle, data_mode="csv", basin_cfg=basin_cfg)
        check(
            "csv mode without file: hidden & notice match",
            js_empty["hidden"] and len(js_empty["pred"]) == 0 and py_empty["pred"].empty and py_empty["notices"] == js_empty["notes"],
            str(py_empty["notices"]),
        )

        in_window_pass_date = str(days[-6])
        for has_dam in (False, True):
            csv_txt = build_csv(hdr_with_dam if has_dam else hdr_no_dam, rows_with_dam if has_dam else rows_no_dam)
            parsed = parse_csv_text(csv_txt, basin_cfg=basin_cfg)
            assert "error" not in parsed, f"Unexpected parse error: {parsed}"
            load_csv_browser(csv_txt)
            for win in (30, 15):
                set_window(win)
                for use_sat in (False, True):
                    sat_list = (
                        [{"date": in_window_pass_date, "sensor": "SWOT_Raster", "obs_val": 1.15, "n_seg_min": 50.0}]
                        if use_sat
                        else []
                    )
                    set_manual_pass(use_sat, in_window_pass_date, "SWOT_Raster", 1.15)
                    js_s = js_state()
                    py_res = run_operational_advisory(
                        parsed["df"],
                        bundle,
                        data_mode="csv",
                        window_days=win,
                        use_combined_rain=parsed["has_dam_rain"],
                        sat_passes=sat_list,
                        basin_cfg=basin_cfg,
                        csv_notes=parsed["notes"],
                    )
                    tag = f"csv {win}d dam_rain={has_dam} sat={use_sat}"
                    compare_series(tag, py_res["pred"], js_s["pred"])
                    check(f"{tag} notices match", py_res["notices"] == js_s["notes"], str(py_res["notices"]))

        # Verify newest-first row order & full-history calculation parity
        set_window(30)
        set_manual_pass(False)
        rev_txt = build_csv(hdr_no_dam, rows_no_dam[::-1])
        js_rev = load_csv_browser(rev_txt)
        py_rev_parsed = parse_csv_text(rev_txt, basin_cfg=basin_cfg)
        py_rev = run_operational_advisory(
            py_rev_parsed["df"], bundle, data_mode="csv", window_days=30, basin_cfg=basin_cfg, csv_notes=py_rev_parsed["notes"]
        )
        compare_series("csv newest-first order (90d history -> 30d view)", py_rev["pred"], js_rev["pred"])
        # Confirm first displayed day reflects full 90-day history (differs from 30-day-only slice)
        py_30_only = predict_operational_series(py_rev_parsed["df"].tail(30).reset_index(drop=True), bundle, window_days=30)
        check(
            "full history used before slicing to 30d",
            abs(float(py_rev["pred"].iloc[0]["w2_excess_ft"]) - float(py_30_only.iloc[0]["w2_excess_ft"])) > 1e-4,
            f"full_first={py_rev['pred'].iloc[0]['w2_excess_ft']:+.4f} vs slice30_first={py_30_only.iloc[0]['w2_excess_ft']:+.4f}",
        )

        # ------------------------------------------------------------------
        # 3. Warning / Notice Cases (Accepted CSVs + Satellite Pass Edge Cases)
        # ------------------------------------------------------------------
        notice_cases = [
            ("blank middle stage (1 day filled)", build_csv(hdr_no_dam, edit_row(rows_no_dam, 80, f"{days[80]},,{cat_rain[80]}"))),
            ("blank middle stage (3 consecutive days filled)", build_csv(hdr_no_dam, [
                f"{d},,{r}" if 75 <= i <= 77 else row for i, (d, r, row) in enumerate(zip(days, cat_rain, rows_no_dam))
            ])),
            ("old date gap >30d ago (earlier rows dropped)", build_csv(hdr_no_dam, rows_no_dam[:20] + rows_no_dam[25:])),
            ("short history (20 days)", build_csv(hdr_no_dam, rows_no_dam[-20:])),
            ("3 ft single-day stage jump", build_csv(hdr_no_dam, edit_row(rows_no_dam, 60, f"{days[60]},{stages[60] + 4.5:.2f},{cat_rain[60]}"))),
        ]
        for label, txt in notice_cases:
            js_s = load_csv_browser(txt)
            parsed = parse_csv_text(txt, basin_cfg=basin_cfg)
            if "error" in parsed:
                check(f"notice case [{label}]", False, f"unexpected PY error: {parsed['error']}")
                continue
            py_res = run_operational_advisory(
                parsed["df"], bundle, data_mode="csv", window_days=30, basin_cfg=basin_cfg, csv_notes=parsed["notes"]
            )
            compare_series(f"notice case [{label}] values", py_res["pred"], js_s["pred"])
            check(
                f"notice case [{label}] text match",
                py_res["notices"] == js_s["notes"],
                f"PY={py_res['notices']} vs JS={js_s['notes']}",
            )

        # Future satellite pass (ignored + reported) & Pre-window satellite pass (approximate + reported)
        base_csv = build_csv(hdr_no_dam, rows_no_dam)
        base_parsed = parse_csv_text(base_csv, basin_cfg=basin_cfg)
        load_csv_browser(base_csv)
        fut_date = str(yesterday_dhaka + dt.timedelta(days=4))
        set_manual_pass(True, fut_date, "SWOT_Raster", 1.80)
        js_fut = js_state()
        py_fut = run_operational_advisory(
            base_parsed["df"],
            bundle,
            data_mode="csv",
            window_days=30,
            sat_passes=[{"date": fut_date, "sensor": "SWOT_Raster", "obs_val": 1.80, "n_seg_min": 50.0}],
            basin_cfg=basin_cfg,
            csv_notes=base_parsed["notes"],
        )
        compare_series("future satellite pass ignored (values + prior PI)", py_fut["pred"], js_fut["pred"])
        check(
            "future satellite pass notice match",
            py_fut["notices"] == js_fut["notes"] and len(py_fut["ignored_future_passes"]) == 1,
            str(py_fut["notices"]),
        )

        pre_date = str(days[0] - dt.timedelta(days=5))
        set_manual_pass(True, pre_date, "ATL13_v007", 0.95)
        js_pre = js_state()
        py_pre = run_operational_advisory(
            base_parsed["df"],
            bundle,
            data_mode="csv",
            window_days=30,
            sat_passes=[{"date": pre_date, "sensor": "ATL13_v007", "obs_val": 0.95, "n_seg_min": 50.0}],
            basin_cfg=basin_cfg,
            csv_notes=base_parsed["notes"],
        )
        compare_series("pre-window ATL13 satellite pass", py_pre["pred"], js_pre["pred"])
        check(
            "pre-window satellite pass notice match",
            py_pre["notices"] == js_pre["notes"],
            str(py_pre["notices"]),
        )
        set_manual_pass(False)

        # ------------------------------------------------------------------
        # 4. Every Rejected Case (Identical Rejections: Browser vs Python)
        # ------------------------------------------------------------------
        rejected_cases = {
            "header only": hdr_no_dam + "\n",
            "missing required column": "date,dam_stage_ft\n" + "\n".join(f"{d},{s}" for d, s in zip(days, stages)),
            "short line": build_csv(hdr_no_dam, edit_row(rows_no_dam, 85, f"{days[85]},{stages[85]}")),
            "DD/MM/YYYY dates": build_csv(hdr_no_dam, [f"{d:%d/%m/%Y},{s},{r}" for d, s, r in zip(days, stages, cat_rain)]),
            "impossible date 2026-02-30": build_csv(hdr_no_dam, edit_row(rows_no_dam, 85, "2026-02-30,85.0,1.0")),
            "duplicate date": build_csv(hdr_no_dam, rows_no_dam + [rows_no_dam[-1]]),
            "missing recent date (gap in last 30d)": build_csv(hdr_no_dam, rows_no_dam[:80] + rows_no_dam[81:]),
            "blank last stage": build_csv(hdr_no_dam, edit_row(rows_no_dam, n_days - 1, f"{days[-1]},,{cat_rain[-1]}")),
            "leading blank stage": build_csv(hdr_no_dam, edit_row(rows_no_dam, 0, f"{days[0]},,{cat_rain[0]}")),
            "four consecutive blank stages": build_csv(
                hdr_no_dam,
                [f"{d},{'' if 70 <= i < 74 else s},{r}" for i, (d, s, r) in enumerate(zip(days, stages, cat_rain))],
            ),
            "non-numeric stage": build_csv(hdr_no_dam, edit_row(rows_no_dam, 85, f"{days[85]},abc,1.0")),
            "stage below 78 ft (metres)": build_csv(hdr_no_dam, [f"{d},{s * 0.3048:.2f},{r}" for d, s, r in zip(days, stages, cat_rain)]),
            "stage above 118 ft": build_csv(hdr_no_dam, edit_row(rows_no_dam, 85, f"{days[85]},119.50,1.0")),
            "blank catchment rain": build_csv(hdr_no_dam, edit_row(rows_no_dam, 85, f"{days[85]},{stages[85]},")),
            "negative catchment rain": build_csv(hdr_no_dam, edit_row(rows_no_dam, 85, f"{days[85]},{stages[85]},-2")),
            "blank dam rain": build_csv(hdr_with_dam, edit_row(rows_with_dam, 88, f"{days[88]},{stages[88]},{cat_rain[88]},")),
            "negative dam rain": build_csv(hdr_with_dam, edit_row(rows_with_dam, 88, f"{days[88]},{stages[88]},{cat_rain[88]},-0.5")),
        }

        for label, bad_csv in rejected_cases.items():
            # Seed browser with a valid CSV first to confirm rejection clears old numbers
            load_csv_browser(base_csv)
            js_bad = load_csv_browser(bad_csv)
            py_bad = parse_csv_text(bad_csv, basin_cfg=basin_cfg)
            js_rejected = js_bad["hidden"] and len(js_bad["pred"]) == 0
            py_rejected = "error" in py_bad
            msg_match = py_rejected and (py_bad["error"] == js_bad["csvStatus"])
            check(
                f"reject [{label}]",
                js_rejected and py_rejected and msg_match,
                f"msg={py_bad.get('error', 'NOT REJECTED')[:90]}",
            )

        # Confirm validate_operational_dataframe rejects direct DataFrame violations too
        bad_df_neg_rain = pd.DataFrame(
            {"date": [str(d) for d in days], "dam_stage_ft": stages, "catchment_rain_mm": [-1.0 if i == 5 else r for i, r in enumerate(cat_rain)]}
        )
        check("validate_operational_dataframe rejects negative rain", "error" in validate_operational_dataframe(bad_df_neg_rain))
        bad_df_nan_rain = pd.DataFrame(
            {"date": [str(d) for d in days], "dam_stage_ft": stages, "catchment_rain_mm": [None if i == 5 else r for i, r in enumerate(cat_rain)]}
        )
        check("validate_operational_dataframe rejects NaN rain", "error" in validate_operational_dataframe(bad_df_nan_rain))
        bad_df_dup = pd.DataFrame({"date": [str(d) for d in days] + [str(days[-1])], "dam_stage_ft": stages + [stages[-1]], "catchment_rain_mm": cat_rain + [cat_rain[-1]]})
        check("validate_operational_dataframe rejects duplicate date", "error" in validate_operational_dataframe(bad_df_dup))

        # ------------------------------------------------------------------
        # 4b. Training-Range Warning & Low-Water Testing-Error Notice Parity
        #     (dry low, very wet low, dry high, very wet high, normal high/low; 30d & 15d)
        # ------------------------------------------------------------------
        range_msg = (
            "Recent rainfall is outside the range used to train the model for this water level. "
            "Treat this result with extra caution."
        )
        lw_cfg = basin_cfg.raw["training_applicability"]["low_water_testing_error"]
        low_water_msg = (
            f"At low water, the typical error in testing was about {float(lw_cfg['rmse_ft']):.1f} ft "
            f"({int(lw_cfg['n_dates'])} dates)."
        )
        range_days = [yesterday_dhaka - dt.timedelta(days=44 - i) for i in range(45)]
        range_cases = [
            ("dry low water", 85.0, 0.0, True, True),
            ("very wet low water", 85.0, 35.0, True, True),
            ("dry high water", 102.0, 0.0, True, False),
            ("very wet high water", 102.0, 60.0, True, False),
            ("normal high water (no range warning)", 102.0, 3.0, False, False),
            ("normal low water (no range warning)", 85.0, 3.0, False, True),
        ]
        pg.select_option("#dataModeSelect", "csv")
        set_manual_pass(False)
        for label, st_val, rn_val, expect_range, expect_low in range_cases:
            csv_txt = "date,dam_stage_ft,catchment_rain_mm\n" + "\n".join(
                f"{d},{st_val:.2f},{rn_val:.2f}" for d in range_days
            )
            parsed_r = parse_csv_text(csv_txt, basin_cfg=basin_cfg)
            assert "error" not in parsed_r, f"Unexpected parse error in {label}: {parsed_r}"
            for win in (30, 15):
                set_window(win)
                js_r = load_csv_browser(csv_txt)
                py_r = run_operational_advisory(
                    parsed_r["df"],
                    bundle,
                    data_mode="csv",
                    window_days=win,
                    use_combined_rain=False,
                    basin_cfg=basin_cfg,
                    csv_notes=parsed_r["notes"],
                )
                compare_series(f"range case [{label}] ({win}d) values", py_r["pred"], js_r["pred"])
                has_range_py = range_msg in py_r["notices"]
                has_low_py = low_water_msg in py_r["notices"]
                ok_notes = (
                    (not js_r["hidden"])
                    and (py_r["notices"] == js_r["notes"])
                    and (has_range_py == expect_range)
                    and (has_low_py == expect_low)
                )
                check(
                    f"range case [{label}] ({win}d) notices",
                    ok_notes,
                    f"range={has_range_py}/{expect_range} low={has_low_py}/{expect_low} notes={py_r['notices']}",
                )
        set_window(30)

        # ------------------------------------------------------------------
        # 5. Simulator Mode (30d & 15d)
        # ------------------------------------------------------------------
        pg.select_option("#dataModeSelect", "sim")
        for win in (30, 15):
            set_window(win)
            js_sim = js_state()
            py_sim_in = build_simulator_input_df(
                latest_stage_ft=84.5,
                stage_change_15d_ft=-2.5,
                rain_30d_mm=220.0,
                recent_7d_share=0.55,
                window_days=win,
                tz_name="Asia/Dhaka",
            )
            py_sim = run_operational_advisory(
                py_sim_in, bundle, data_mode="sim", window_days=win, use_combined_rain=False, basin_cfg=basin_cfg
            )
            compare_series(f"simulator ({win}d)", py_sim["pred"], js_sim["pred"])
            check(
                f"simulator ({win}d) date=yesterday & notice match",
                str(pd.Timestamp(py_sim["pred"].iloc[-1]["date"]).date()) == str(yesterday_dhaka)
                and py_sim["notices"] == js_sim["notes"],
                f"date={py_sim['pred'].iloc[-1]['date'].strftime('%Y-%m-%d')} notes={py_sim['notices']}",
            )

        # ------------------------------------------------------------------
        # 6. Live Open-Meteo Mode (before fetch, ok 30d/15d, gap, HTTP 500)
        # ------------------------------------------------------------------
        pg.select_option("#dataModeSelect", "live")
        js_live_init = js_state()
        py_live_init = run_operational_advisory(None, bundle, data_mode="live", basin_cfg=basin_cfg)
        check(
            "live mode before fetch: hidden & notice match",
            js_live_init["hidden"]
            and len(js_live_init["pred"]) == 0
            and py_live_init["pred"].empty
            and py_live_init["notices"] == js_live_init["notes"],
            str(py_live_init["notices"]),
        )

        meteo_state["mode"] = "ok"
        pg.click("#fetchLiveBtn")
        pg.wait_for_timeout(600)
        py_om_df, py_om_msg = fetch_open_meteo_catchment_rainfall(
            past_days=60, forecast_days=1, basin_cfg=basin_cfg, http_get=py_http_get
        )
        assert py_om_df is not None, f"Unexpected live fetch failure: {py_om_msg}"
        py_live_in = build_live_input_df(py_om_df, latest_stage_ft=86.0, stage_change_15d_ft=-1.5)
        for win in (30, 15):
            set_window(win)
            js_live = js_state()
            py_live = run_operational_advisory(
                py_live_in,
                bundle,
                data_mode="live",
                window_days=win,
                use_combined_rain=True,
                basin_cfg=basin_cfg,
            )
            compare_series(f"live mode ok ({win}d)", py_live["pred"], js_live["pred"])
            check(
                f"live mode ok ({win}d) yesterday cutoff, no forecast, status & notice match",
                str(pd.Timestamp(py_live["pred"].iloc[-1]["date"]).date()) == str(yesterday_dhaka)
                and py_live["notices"] == js_live["notes"]
                and py_om_msg == js_live["liveStatus"],
                f"newest={py_live['pred'].iloc[-1]['date'].strftime('%Y-%m-%d')} status={py_om_msg}",
            )

        for err_mode in ("gap", "down"):
            meteo_state["mode"] = err_mode
            pg.click("#fetchLiveBtn")
            pg.wait_for_timeout(500)
            js_err = js_state()
            py_err_df, py_err_msg = fetch_open_meteo_catchment_rainfall(
                past_days=60, forecast_days=1, basin_cfg=basin_cfg, http_get=py_http_get
            )
            py_err_res = run_operational_advisory(None, bundle, data_mode="live", basin_cfg=basin_cfg)
            check(
                f"live mode weather {err_mode}: rejected & no demo numbers",
                js_err["hidden"]
                and len(js_err["pred"]) == 0
                and py_err_df is None
                and py_err_res["pred"].empty
                and py_err_msg == js_err["liveStatus"]
                and py_err_res["notices"] == js_err["notes"],
                f"status={py_err_msg}",
            )

        check("zero browser page errors", len(page_errors) == 0, str(page_errors[:2]))
        browser.close()

    # ------------------------------------------------------------------
    # 7. Headless Streamlit AppTest Verification (No-Fallback & Notices)
    # ------------------------------------------------------------------
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=20)
    at.run()
    check("streamlit demo mode renders without exception", not at.exception and len(at.metric) >= 5, str(at.exception))
    demo_warnings = " ".join(w.value for w in at.warning)
    check(
        "streamlit demo shows exact demo, same-day pass & low-water notices",
        "Demonstration with synthetic stages." in demo_warnings
        and "Without it:" in demo_warnings
        and low_water_msg in demo_warnings,
    )

    mode_sb = [sb for sb in at.sidebar.selectbox if sb.label == "Input Data Mode"][0]
    mode_sb.select("Operator CSV Upload (Local Session Only)").run()
    check(
        "streamlit CSV mode without file shows no metrics and exact notice",
        not at.exception
        and len(at.metric) == 0
        and any("No result: load a valid CSV file." in e.value for e in at.error),
    )

    mode_sb = [sb for sb in at.sidebar.selectbox if sb.label == "Input Data Mode"][0]
    mode_sb.select("Recent Weather (Open-Meteo) + Manual Stage").run()
    check(
        "streamlit live mode before fetch shows no metrics and exact notice",
        not at.exception
        and len(at.metric) == 0
        and any("No result: fetch the Open-Meteo rainfall first." in e.value for e in at.error),
    )

    mode_sb = [sb for sb in at.sidebar.selectbox if sb.label == "Input Data Mode"][0]
    mode_sb.select("Interactive 30-Day Scenario Simulator").run()
    sim_warnings = " ".join(w.value for w in at.warning)
    check(
        "streamlit simulator mode renders with notice",
        not at.exception and len(at.metric) >= 5 and "Simulated inputs, not observations." in sim_warnings,
    )

    print("\nFAILED:" if FAILS else "\nALL PASSED", FAILS or "")
    return 1 if FAILS else 0


def test_python_vs_browser_parity() -> None:
    """Pytest entry point."""
    assert run_parity_suite() == 0


if __name__ == "__main__":
    sys.exit(run_parity_suite())

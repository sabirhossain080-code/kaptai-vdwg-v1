#!/usr/bin/env python3
"""
Portable Inference & Assimilation Engine for Kaptai Lake Virtual Dual-Wing Gauge (kaptai-vdwg).

Zero dependency on raw BPDB files or Streamlit; loads only trained public parameters
from results/trained_operational_model.json.

Strict Guardrails:
- Displays all operational water-level outputs in native ft PWD (relative excess above
  normal flat-lake baseline; NO absolute PWD-EGM2008 geodetic tie).
- Strictly advisory decision support only.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from basin_config import BasinConfig, DEFAULT_BASIN_CONFIG, load_basin_config

FT_TO_M = 0.3048
M_TO_FT = 1.0 / FT_TO_M
CM_KM_TO_FT_KM = 0.01 * M_TO_FT

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT / "results" / "trained_operational_model.json"

# Default Kaptai Lake upstream catchment points (overridden when a BasinConfig is provided)
KAPTAI_CATCHMENT_POINTS = [
    ("Kasalong_North", 23.10, 92.22),
    ("Maini_Northeast", 23.02, 92.34),
    ("Chengi_Northwest", 22.92, 92.08),
    ("Karnaphuli_East", 22.74, 92.35),
    ("Kaptai_Dam", 22.495, 92.226),
]

_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_NULL_TOKEN_RE = re.compile(r"^(na|nan|null)$", re.IGNORECASE)


def load_model_bundle(path: Path = DEFAULT_MODEL_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def head_model_key(window_days: int, use_combined_rain: bool) -> str:
    """Return the active head model key matching kaptai_vdwg_app.html::headKey."""
    prefix = "combined_" if use_combined_rain else "catchment_ens_"
    suffix = "30d" if int(window_days) == 30 else "15d"
    return prefix + suffix


def parse_iso_date(value: Any) -> Optional[str]:
    """Validate strict YYYY-MM-DD real calendar date string (mirrors HTML parseIsoDate)."""
    if value is None:
        return None
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None
        return value.strftime("%Y-%m-%d")
    if isinstance(value, dt.datetime):
        return value.date().isoformat()
    if isinstance(value, dt.date):
        return value.isoformat()
    s = str(value).strip()
    m = _ISO_DATE_RE.match(s)
    if not m:
        return None
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    try:
        parsed = dt.date(y, mo, d)
    except ValueError:
        return None
    if parsed.year != y or parsed.month != mo or parsed.day != d:
        return None
    return parsed.isoformat()


def today_dhaka_str(tz_name: str = "Asia/Dhaka") -> str:
    """Return today's calendar date in the basin timezone (Asia/Dhaka) as YYYY-MM-DD."""
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = dt.timezone(dt.timedelta(hours=6))
    return dt.datetime.now(tz).date().isoformat()


def last_day_str(tz_name: str = "Asia/Dhaka", *, today_override: Optional[str] = None) -> str:
    """Return yesterday's calendar date in Asia/Dhaka (YYYY-MM-DD).

    BPDB's 12 AM level is the midnight at the END of its date, so the newest
    completed operational day is yesterday.
    """
    today_iso = parse_iso_date(today_override) if today_override is not None else today_dhaka_str(tz_name)
    if today_iso is None:
        raise ValueError(f"Invalid today_override date: {today_override!r}")
    return (dt.date.fromisoformat(today_iso) - dt.timedelta(days=1)).isoformat()


def _fmt_js_number(val: float) -> str:
    """Format finite float matching JavaScript String(number) for error messages."""
    v = float(val)
    if v.is_integer():
        return str(int(v))
    return str(v)


def _stage_bounds_native(basin_cfg: Optional[BasinConfig] = None) -> Tuple[float, float]:
    """Return accepted [min, max] native stage bounds (78.0–118.0 ft PWD for Kaptai)."""
    cfg = basin_cfg or load_basin_config(DEFAULT_BASIN_CONFIG)
    du = cfg.raw["datum_and_units"]
    s_min = float(du["operating_stage_min_native"])
    s_max = float(du["operating_stage_max_native"])
    if cfg.basin_id == "kaptai_lake_bgd":
        return 78.0, 118.0
    return math.floor(s_min), s_max


def _parse_rain_token(raw: str) -> float:
    if raw == "":
        return math.nan
    try:
        val = float(raw)
    except ValueError:
        return math.nan
    return val if math.isfinite(val) else math.nan


def _validate_sorted_rows(
    rows_sorted: List[dict],
    has_dam: bool,
    basin_cfg: Optional[BasinConfig] = None,
) -> dict:
    """Apply continuity, blank-stage fill (<=3 days), stage range, and notice rules.

    Exact Python equivalent of the post-parse validation in kaptai_vdwg_app.html::parseCsvText.
    """
    if not rows_sorted:
        return {"error": "No data rows found."}

    rows = [dict(r) for r in rows_sorted]
    notes: List[str] = []

    # Rolling features count rows as days, so dates must be continuous.
    day_nums = [dt.date.fromisoformat(r["date"]).toordinal() for r in rows]
    for i in range(len(rows) - 1, 0, -1):
        if day_nums[i] - day_nums[i - 1] != 1:
            if len(rows) - i < 30:
                return {
                    "error": (
                        f"Dates are missing between {rows[i - 1]['date']} and {rows[i]['date']}. "
                        "The last 30 days must have one row each."
                    )
                }
            notes.append(f"Rows before {rows[i]['date']} were not used because dates are missing.")
            rows = rows[i:]
            break

    if len(rows) < 30:
        notes.append(
            f"Only {len(rows)} days of data. At least 30 are needed for reliable drawdown and rainfall memory."
        )

    if rows[-1]["dam_stage_ft"] is None:
        return {
            "error": (
                f"The latest row ({rows[-1]['date']}) has no stage. "
                "Enter that day's stage before running."
            )
        }

    last_val: Optional[float] = None
    gap = 0
    for r in rows:
        if r["dam_stage_ft"] is None:
            gap += 1
            if last_val is None or gap > 3:
                return {"error": f"Stage is missing for more than 3 consecutive days around {r['date']}."}
            r["dam_stage_ft"] = last_val
            r["stage_filled"] = True
        else:
            last_val = float(r["dam_stage_ft"])
            gap = 0

    s_lo, s_hi = _stage_bounds_native(basin_cfg)
    for r in rows:
        st = float(r["dam_stage_ft"])
        if st < s_lo or st > s_hi:
            return {
                "error": (
                    f"Stage {_fmt_js_number(st)} on {r['date']} is outside 78–118 ft PWD. "
                    "Metres or other datums are not accepted; convert to ft PWD."
                )
            }

    filled = sum(1 for r in rows if r.get("stage_filled"))
    if filled:
        notes.append(f"{filled} blank stage value(s) were filled from the day before.")

    jump = next(
        (rows[i] for i in range(1, len(rows)) if abs(rows[i]["dam_stage_ft"] - rows[i - 1]["dam_stage_ft"]) > 3.0),
        None,
    )
    if jump is not None:
        notes.append(f"Stage changes by more than 3 ft in one day at {jump['date']}. Check for a typing error.")

    cols = ["date", "dam_stage_ft", "catchment_rain_mm"] + (["dam_rain_mm"] if has_dam else [])
    df = pd.DataFrame([{k: r[k] for k in cols} for r in rows])
    return {"rows": rows, "df": df, "has_dam_rain": has_dam, "notes": notes}


def parse_csv_text(text: str, basin_cfg: Optional[BasinConfig] = None) -> dict:
    """Validate and order raw operational CSV text identically to kaptai_vdwg_app.html::parseCsvText.

    Returns either:
      - {"error": "<rejection message>"}
      - {"rows": [...], "df": pd.DataFrame, "has_dam_rain": bool, "notes": [str, ...]}
    """
    cleaned = text.lstrip("\ufeff").strip()
    lines = [ln for ln in re.split(r"\r?\n", cleaned) if ln.strip()]
    if len(lines) < 2:
        return {"error": "CSV must have a header row and at least one data row."}

    headers = [re.sub(r'^"|"$', "", h.strip()) for h in lines[0].split(",")]
    req = ["date", "dam_stage_ft", "catchment_rain_mm"]
    missing = [c for c in req if c not in headers]
    if missing:
        return {"error": "Missing required columns: " + ", ".join(missing)}

    idx = {h: i for i, h in enumerate(headers)}
    has_dam = "dam_rain_mm" in headers
    by_date: Dict[str, dict] = {}
    errs: List[str] = []

    for i in range(1, len(lines)):
        cols = [re.sub(r'^"|"$', "", c.strip()) for c in lines[i].split(",")]
        where = f"line {i + 1}"
        if len(cols) != len(headers):
            errs.append(f"{where}: expected {len(headers)} columns, found {len(cols)}")
            continue

        raw_date = cols[idx["date"]]
        date_iso = parse_iso_date(raw_date)
        if not date_iso:
            errs.append(f'{where}: date must be YYYY-MM-DD (got "{raw_date}")')
            continue

        st_raw = cols[idx["dam_stage_ft"]]
        if st_raw == "" or _NULL_TOKEN_RE.match(st_raw):
            st: Optional[float] = None
        else:
            try:
                st_f = float(st_raw)
            except ValueError:
                st_f = math.nan
            if not math.isfinite(st_f):
                errs.append(f"{where}: stage is not a number")
                continue
            st = st_f

        rn = _parse_rain_token(cols[idx["catchment_rain_mm"]])
        if not (math.isfinite(rn) and rn >= 0.0):
            errs.append(
                f"{where}: catchment_rain_mm is blank, negative or not a number (enter 0 for a dry day)"
            )
            continue

        dm: Optional[float] = None
        if has_dam:
            dm = _parse_rain_token(cols[idx["dam_rain_mm"]])
            if not (math.isfinite(dm) and dm >= 0.0):
                errs.append(
                    f"{where}: dam_rain_mm is blank, negative or not a number (enter 0 for a dry day)"
                )
                continue

        if date_iso in by_date:
            errs.append(f"{where}: duplicate date {date_iso}")
            continue

        row: dict = {"date": date_iso, "dam_stage_ft": st, "catchment_rain_mm": rn}
        if has_dam:
            row["dam_rain_mm"] = dm
        by_date[date_iso] = row

    if errs:
        extra = f" (+{len(errs) - 5} more)" if len(errs) > 5 else ""
        return {"error": "Input rejected: " + "; ".join(errs[:5]) + extra}

    rows_sorted = sorted(by_date.values(), key=lambda r: r["date"])
    return _validate_sorted_rows(rows_sorted, has_dam=has_dam, basin_cfg=basin_cfg)


def validate_operational_dataframe(
    df_in: pd.DataFrame,
    basin_cfg: Optional[BasinConfig] = None,
) -> dict:
    """Validate an operational DataFrame using the exact same rules as parse_csv_text."""
    if df_in is None or len(df_in) == 0:
        return {"error": "No data rows found."}

    headers = list(df_in.columns)
    req = ["date", "dam_stage_ft", "catchment_rain_mm"]
    missing = [c for c in req if c not in headers]
    if missing:
        return {"error": "Missing required columns: " + ", ".join(missing)}

    has_dam = "dam_rain_mm" in headers
    by_date: Dict[str, dict] = {}
    errs: List[str] = []

    for row_idx, (_, rec) in enumerate(df_in.iterrows(), start=2):
        where = f"line {row_idx}"
        raw_date = rec["date"]
        date_iso = parse_iso_date(raw_date)
        if not date_iso:
            errs.append(f'{where}: date must be YYYY-MM-DD (got "{raw_date}")')
            continue

        st_raw = rec["dam_stage_ft"]
        if st_raw is None or (isinstance(st_raw, float) and math.isnan(st_raw)) or pd.isna(st_raw):
            st: Optional[float] = None
        elif isinstance(st_raw, str) and (st_raw.strip() == "" or _NULL_TOKEN_RE.match(st_raw.strip())):
            st = None
        else:
            try:
                st_f = float(st_raw)
            except (TypeError, ValueError):
                st_f = math.nan
            if not math.isfinite(st_f):
                errs.append(f"{where}: stage is not a number")
                continue
            st = st_f

        def _parse_val(v: Any) -> float:
            if v is None or pd.isna(v):
                return math.nan
            if isinstance(v, str) and v.strip() == "":
                return math.nan
            try:
                vf = float(v)
            except (TypeError, ValueError):
                return math.nan
            return vf if math.isfinite(vf) else math.nan

        rn = _parse_val(rec["catchment_rain_mm"])
        if not (math.isfinite(rn) and rn >= 0.0):
            errs.append(
                f"{where}: catchment_rain_mm is blank, negative or not a number (enter 0 for a dry day)"
            )
            continue

        dm: Optional[float] = None
        if has_dam:
            dm = _parse_val(rec["dam_rain_mm"])
            if not (math.isfinite(dm) and dm >= 0.0):
                errs.append(
                    f"{where}: dam_rain_mm is blank, negative or not a number (enter 0 for a dry day)"
                )
                continue

        if date_iso in by_date:
            errs.append(f"{where}: duplicate date {date_iso}")
            continue

        row: dict = {"date": date_iso, "dam_stage_ft": st, "catchment_rain_mm": rn}
        if has_dam:
            row["dam_rain_mm"] = dm
        by_date[date_iso] = row

    if errs:
        extra = f" (+{len(errs) - 5} more)" if len(errs) > 5 else ""
        return {"error": "Input rejected: " + "; ".join(errs[:5]) + extra}

    rows_sorted = sorted(by_date.values(), key=lambda r: r["date"])
    return _validate_sorted_rows(rows_sorted, has_dam=has_dam, basin_cfg=basin_cfg)


def filter_satellite_passes(
    sat_passes: Optional[Sequence[dict]],
    first_date: Optional[str],
    last_date: Optional[str],
) -> Tuple[List[dict], List[dict], bool]:
    """Filter satellite passes causally against the newest operational date.

    Returns (used_passes, ignored_future_passes, has_pre_window_pass).
    """
    if not sat_passes or not last_date:
        return [], [], False
    last_iso = parse_iso_date(last_date)
    first_iso = parse_iso_date(first_date) if first_date else None
    used: List[dict] = []
    ignored_future: List[dict] = []
    for p in sat_passes:
        p_iso = parse_iso_date(p.get("date"))
        if not p_iso or last_iso is None:
            continue
        if p_iso <= last_iso:
            item = dict(p)
            item["date"] = p_iso
            used.append(item)
        else:
            item = dict(p)
            item["date"] = p_iso
            ignored_future.append(item)
    has_pre = bool(first_iso and any(p["date"] < first_iso for p in used))
    return used, ignored_future, has_pre


def build_simulator_input_df(
    latest_stage_ft: float,
    stage_change_15d_ft: float,
    rain_30d_mm: float,
    recent_7d_share: float,
    window_days: int = 30,
    tz_name: str = "Asia/Dhaka",
    *,
    last_day: Optional[str] = None,
) -> pd.DataFrame:
    """Build synthetic 15-/30-day simulator timeline ending yesterday (Asia/Dhaka), matching HTML."""
    win = int(window_days)
    end_iso = last_day or last_day_str(tz_name)
    end_d = dt.date.fromisoformat(end_iso)
    slope_day = float(stage_change_15d_ft) / 15.0
    n_recent = min(7, win)
    rows = []
    for i in range(win):
        d = end_d - dt.timedelta(days=win - 1 - i)
        st = min(118.0, max(78.0, float(latest_stage_ft) - slope_day * (win - 1 - i)))
        if i >= win - n_recent:
            rain = (float(rain_30d_mm) * float(recent_7d_share)) / n_recent
        else:
            rain = (float(rain_30d_mm) * (1.0 - float(recent_7d_share))) / (win - n_recent) if win > n_recent else 0.0
        rows.append({"date": d.isoformat(), "dam_stage_ft": st, "catchment_rain_mm": rain})
    return pd.DataFrame(rows)


def build_live_input_df(
    live_rain_df: pd.DataFrame,
    latest_stage_ft: float,
    stage_change_15d_ft: float,
) -> pd.DataFrame:
    """Combine fetched Open-Meteo past rainfall with linear stage ramp held level beyond 30 days.

    Exact Python equivalent of kaptai_vdwg_app.html::buildScenarioInput() live branch.
    """
    n_tot = len(live_rain_df)
    slope_day = float(stage_change_15d_ft) / 15.0
    stages = [
        min(118.0, max(78.0, float(latest_stage_ft) - slope_day * min(29, n_tot - 1 - i)))
        for i in range(n_tot)
    ]
    dates = [parse_iso_date(v) or str(v)[:10] for v in live_rain_df["date"]]
    return pd.DataFrame(
        {
            "date": dates,
            "dam_stage_ft": stages,
            "catchment_rain_mm": live_rain_df["catchment_rain_mm"].to_numpy(dtype=float),
            "dam_rain_mm": live_rain_df["dam_rain_mm"].to_numpy(dtype=float),
        }
    )


def compute_api_array(values: np.ndarray, decay: float, window: int) -> np.ndarray:
    n = len(values)
    out = np.zeros(n, dtype=float)
    w = np.array([decay**k for k in range(window)], dtype=float)[::-1]
    for i in range(n):
        start = max(0, i - window + 1)
        seg = values[start : i + 1]
        out[i] = float(np.dot(seg, w[-len(seg):]))
    return out


def engineer_operational_features(
    df_in: pd.DataFrame,
    window_days: int = 30,
    basin_cfg: Optional[BasinConfig] = None,
    *,
    strict_validation: bool = False,
) -> pd.DataFrame:
    """Compute strictly causal 15-day or 30-day operational features from daily operator inputs.

    Required columns in df_in:
      - date: daily timestamp (YYYY-MM-DD)
      - dam_stage_ft: daily dam-site gauge stage in native basin units (78–118 ft PWD for Kaptai)
      - catchment_rain_mm: daily upstream catchment rainfall in mm/day (non-negative, non-blank)
    Optional column:
      - dam_rain_mm: daily dam-station rainfall in mm/day (non-negative, non-blank if supplied)
    """
    cfg = basin_cfg or load_basin_config(DEFAULT_BASIN_CONFIG)
    thr_low = cfg.low_stage_threshold_native
    sig_ctr = cfg.low_stage_sigmoid_center_native
    sig_wid = cfg.low_stage_sigmoid_width_native
    dec15 = float(cfg.raw["hydraulic_regime"]["api_decay_15d"])
    dec30 = float(cfg.raw["hydraulic_regime"]["api_decay_30d"])

    if strict_validation:
        vres = validate_operational_dataframe(df_in, basin_cfg=cfg)
        if "error" in vres:
            raise ValueError(vres["error"])
        df = vres["df"].copy()
        df["date"] = pd.to_datetime(df["date"])
        has_dam = bool(vres["has_dam_rain"])
    else:
        df = df_in.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
        has_dam = "dam_rain_mm" in df.columns

    if len(df) == 0:
        return pd.DataFrame()

    s_raw = pd.to_numeric(df["dam_stage_ft"], errors="coerce")
    if pd.isna(s_raw.iloc[-1]):
        last_dt_s = pd.Timestamp(df["date"].iloc[-1]).strftime("%Y-%m-%d")
        raise ValueError(
            f"The latest row ({last_dt_s}) has no stage. Enter that day's stage before running."
        )
    s = s_raw.ffill(limit=3)
    if s.isna().any():
        bad_idx = int(s.isna().idxmax())
        bad_dt = pd.Timestamp(df["date"].iloc[bad_idx]).strftime("%Y-%m-%d")
        raise ValueError(f"Stage is missing for more than 3 consecutive days around {bad_dt}.")

    s_lo, s_hi = _stage_bounds_native(cfg)
    oob = (s < s_lo) | (s > s_hi)
    if oob.any():
        bad_idx = int(oob.idxmax())
        bad_val = float(s.iloc[bad_idx])
        bad_dt = pd.Timestamp(df["date"].iloc[bad_idx]).strftime("%Y-%m-%d")
        raise ValueError(
            f"Stage {_fmt_js_number(bad_val)} on {bad_dt} is outside 78–118 ft PWD. "
            "Metres or other datums are not accepted; convert to ft PWD."
        )
    df["stage_ft"] = s

    r_cat = pd.to_numeric(df["catchment_rain_mm"], errors="coerce")
    if r_cat.isna().any() or not np.isfinite(r_cat.to_numpy(dtype=float)).all() or (r_cat < 0.0).any():
        raise ValueError("catchment_rain_mm is blank, negative or not a number (enter 0 for a dry day)")
    df["catchment_rain_mm_clean"] = r_cat

    if has_dam:
        r_dam = pd.to_numeric(df["dam_rain_mm"], errors="coerce")
        if r_dam.isna().any() or not np.isfinite(r_dam.to_numpy(dtype=float)).all() or (r_dam < 0.0).any():
            raise ValueError("dam_rain_mm is blank, negative or not a number (enter 0 for a dry day)")
    else:
        r_dam = r_cat.copy()
    df["dam_rain_mm_clean"] = r_dam

    doy = df["date"].dt.day_of_year.astype(float)
    df["sin1"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["cos1"] = np.cos(2.0 * np.pi * doy / 365.25)

    hinge_93_5 = np.maximum(0.0, thr_low - s)
    df["log_hinge_93_5"] = np.log1p(hinge_93_5)
    df["low_stage_sig"] = 1.0 / (1.0 + np.exp((s - sig_ctr) / sig_wid))
    df["dH_15d_ft"] = (s - s.shift(15)).fillna(s - s.iloc[0])
    df["dd_days_15d"] = (s < thr_low).astype(float).rolling(15, min_periods=1).sum()
    df["dd_days_30d"] = (s < thr_low).astype(float).rolling(30, min_periods=1).sum()

    # Map catchment rainfall onto ens_* / era5_* keys and dam rainfall onto dam_* keys
    for prefix, r_ser in [("ens", r_cat), ("era5", r_cat), ("dam", r_dam)]:
        arr = r_ser.to_numpy(dtype=float)
        api15 = compute_api_array(arr, decay=dec15, window=15)
        api30 = compute_api_array(arr, decay=dec30, window=30)
        df[f"{prefix}_rain_7d"] = r_ser.rolling(7, min_periods=1).sum()
        df[f"{prefix}_rain_15d"] = r_ser.rolling(15, min_periods=1).sum()
        df[f"{prefix}_rain_30d"] = r_ser.rolling(30, min_periods=1).sum()
        df[f"{prefix}_api_15d"] = api15
        df[f"{prefix}_api_30d"] = api30
        df[f"{prefix}_log_api_15d"] = np.log1p(api15)
        df[f"{prefix}_log_api_30d"] = np.log1p(api30)
        df[f"{prefix}_loghinge_x_logapi15"] = df["log_hinge_93_5"] * df[f"{prefix}_log_api_15d"]
        df[f"{prefix}_loghinge_x_logapi30"] = df["log_hinge_93_5"] * df[f"{prefix}_log_api_30d"]
        df[f"{prefix}_sig_x_logapi15"] = df["low_stage_sig"] * df[f"{prefix}_log_api_15d"]
        df[f"{prefix}_sig_x_logapi30"] = df["low_stage_sig"] * df[f"{prefix}_log_api_30d"]

    return df


def _predict_linear_model(
    feat_df: pd.DataFrame, mcfg: dict, basin_cfg: Optional[BasinConfig] = None
) -> Tuple[np.ndarray, np.ndarray]:
    cfg = basin_cfg or load_basin_config(DEFAULT_BASIN_CONFIG)
    thr_low = cfg.low_stage_threshold_native
    cols = mcfg["features"]
    X = feat_df[cols].to_numpy(dtype=float)
    mean = np.array(mcfg["scaler_mean"], dtype=float)
    scale = np.array(mcfg["scaler_scale"], dtype=float)
    coef = np.array(mcfg["coef"], dtype=float)
    Z = (X - mean) / scale
    y_prior = Z @ coef + float(mcfg["intercept"])

    st = feat_df["stage_ft"].to_numpy(dtype=float)
    sig_prior = np.where(st < thr_low, float(mcfg["s_lo"]), float(mcfg["s_hi"]))
    return y_prior, sig_prior


def _sensor_obs_var(p: dict, mcfg: dict) -> float:
    sens = str(p.get("sensor", "SWOT")).upper()
    if "SWOT" in sens:
        return float(mcfg["r_swot"])
    nseg = float(p.get("n_seg_min", 25.0))
    return float(mcfg["r_atl13_base"]) * max(1.0, 30.0 / max(nseg, 5.0))


def _apply_daily_kalman(
    dates: pd.Series,
    y_prior: np.ndarray,
    sig_prior: np.ndarray,
    mcfg: dict,
    sat_passes: Optional[List[dict]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Propagate daily exponentially damped Kalman bias filter through the operating timeline.

    Supports both:
      - In-window passes (date inside [dates.min, dates.max]), strictly causal (future passes ignored).
      - Pre-window recent passes (date < dates.min, e.g. SWOT pass 18 days ago inside a 15-day window),
        propagated forward via exponential decay phi^dt to warm-start the window cleanly.
    """
    tau_b = float(mcfg["kalman_tau_b_days"])
    phi_1d = math.exp(-1.0 / tau_b)
    n = len(dates)
    first_dt = pd.Timestamp(dates.iloc[0]).normalize()
    last_dt = pd.Timestamp(dates.iloc[-1]).normalize()

    pass_map: Dict[pd.Timestamp, dict] = {}
    pre_passes: List[Tuple[pd.Timestamp, dict]] = []
    if sat_passes:
        for p in sat_passes:
            dt_ts = pd.Timestamp(p["date"]).normalize()
            if dt_ts < first_dt:
                pre_passes.append((dt_ts, p))
            elif dt_ts <= last_dt:
                pass_map[dt_ts] = p
            # Passes dated > last_dt are strictly ignored to prevent future leakage

    y_post = np.zeros(n, dtype=float)
    sd_post = np.zeros(n, dtype=float)
    bias_arr = np.zeros(n, dtype=float)
    gain_arr = np.full(n, np.nan, dtype=float)
    innov_arr = np.full(n, np.nan, dtype=float)

    b = 0.0
    P = float(sig_prior[0] ** 2)
    prev_dt: Optional[pd.Timestamp] = None

    # Warm-start causally from any pre-window pass(es) in chronological order
    if pre_passes:
        pre_passes.sort(key=lambda x: x[0])
        q0 = float(sig_prior[0] ** 2)
        for pdt, p in pre_passes:
            if prev_dt is not None:
                dd = max(0.0, float((pdt - prev_dt).days))
                phi = math.exp(-dd / tau_b)
                b = phi * b
                P = (phi**2) * P + q0 * (1.0 - phi**2)
            R_s = _sensor_obs_var(p, mcfg)
            K = P / (P + R_s)
            # Anchor pre-window innovation against start-of-window prior
            nu = float(p["obs_val"]) - (float(y_prior[0]) + b)
            b = b + K * nu
            P = (1.0 - K) * P
            prev_dt = pdt

    for i in range(n):
        dt_ts = pd.Timestamp(dates.iloc[i]).normalize()
        q_var = float(sig_prior[i] ** 2)
        if prev_dt is None:
            b_pred = 0.0
            P_pred = q_var
        else:
            dd = max(0.0, float((dt_ts - prev_dt).days))
            phi = math.exp(-dd / tau_b) if dd != 1.0 else phi_1d
            b_pred = phi * b
            P_pred = (phi**2) * P + q_var * (1.0 - phi**2)

        # If a satellite pass arrives on day dt, assimilate it for today's posterior advisory
        if dt_ts in pass_map:
            p = pass_map[dt_ts]
            R_s = _sensor_obs_var(p, mcfg)
            K = P_pred / (P_pred + R_s)
            nu = float(p["obs_val"]) - (float(y_prior[i]) + b_pred)
            b = b_pred + K * nu
            P = (1.0 - K) * P_pred
            gain_arr[i] = K
            innov_arr[i] = nu
        else:
            b = b_pred
            P = P_pred

        y_post[i] = float(y_prior[i]) + b
        sd_post[i] = math.sqrt(max(1e-6, P))
        bias_arr[i] = b
        prev_dt = dt_ts

    return y_post, sd_post, bias_arr, gain_arr, innov_arr


def predict_operational_series(
    df_in: pd.DataFrame,
    bundle: dict,
    window_days: int = 30,
    use_combined_rain: bool = False,
    sat_passes: Optional[List[dict]] = None,
    hyps_mode: str = "midpoint",
    watch_ft: float = 1.0,
    advisory_ft: float = 2.0,
    basin_cfg: Optional[BasinConfig] = None,
    *,
    strict_validation: bool = False,
    slice_window: bool = False,
) -> pd.DataFrame:
    """Run complete daily advisory prediction for Wing 2 level (ft PWD), dynamic slopes (cm/km & ft/km),
    calibrated 90%/95% prediction intervals, alert tiers, and dual-wing live-storage adjustments (Mm^3)."""
    cfg = basin_cfg or load_basin_config(DEFAULT_BASIN_CONFIG)
    feat = engineer_operational_features(
        df_in,
        window_days=window_days,
        basin_cfg=cfg,
        strict_validation=strict_validation,
    )
    if len(feat) == 0:
        return pd.DataFrame()

    h_key = head_model_key(window_days, use_combined_rain)
    if use_combined_rain:
        sub_key = "subalong_grad_combined_30d"
        w2s_key = "wing2_slope_combined_30d"
    else:
        sub_key = "subalong_grad_ens_30d"
        w2s_key = "wing2_slope_ens_30d"

    m_head = bundle["head_models"][h_key]
    m_sub = bundle["slope_models"][sub_key]
    m_cor = bundle["slope_models"]["corridor_slope_ens_30d"]
    m_w2s = bundle["slope_models"][w2s_key]

    # Filter satellite passes causally (passes > latest date ignored before enabling Kalman scaling)
    first_dt_iso = pd.Timestamp(feat["date"].iloc[0]).strftime("%Y-%m-%d")
    last_dt_iso = pd.Timestamp(feat["date"].iloc[-1]).strftime("%Y-%m-%d")
    used_passes, _, _ = filter_satellite_passes(sat_passes, first_dt_iso, last_dt_iso)

    # 1. Wing 2 inter-wing head prediction + optional Kalman satellite assimilation
    y_pr, sig_pr = _predict_linear_model(feat, m_head, basin_cfg=cfg)
    has_sat = bool(used_passes)
    if has_sat:
        y_hat, sd_hat, b_arr, k_arr, nu_arr = _apply_daily_kalman(feat["date"], y_pr, sig_pr, m_head, used_passes)
        q90, q95 = float(m_head["q90_kalman"]), float(m_head["q95_kalman"])
    else:
        y_hat, sd_hat = y_pr, sig_pr
        b_arr = np.zeros_like(y_pr)
        k_arr = np.full_like(y_pr, np.nan)
        nu_arr = np.full_like(y_pr, np.nan)
        q90, q95 = float(m_head["q90_prior"]), float(m_head["q95_prior"])

    dh0 = float(m_head["y0_static_baseline"])
    exc_m = y_hat - dh0
    exc_ft = exc_m * M_TO_FT
    lo90_exc_ft = (y_hat - q90 * sd_hat - dh0) * M_TO_FT
    hi90_exc_ft = (y_hat + q90 * sd_hat - dh0) * M_TO_FT
    lo95_exc_ft = (y_hat - q95 * sd_hat - dh0) * M_TO_FT
    hi95_exc_ft = (y_hat + q95 * sd_hat - dh0) * M_TO_FT

    stage_ft = feat["stage_ft"].to_numpy(dtype=float)
    w2_stage_ft = stage_ft + exc_ft
    w2_lo90_ft = stage_ft + lo90_exc_ft
    w2_hi90_ft = stage_ft + hi90_exc_ft
    w2_lo95_ft = stage_ft + lo95_exc_ft
    w2_hi95_ft = stage_ft + hi95_exc_ft

    # 2. Dynamic water-surface slopes (static non-drawdown EGM2008 tilt subtracted cleanly)
    sub_raw, _ = _predict_linear_model(feat, m_sub, basin_cfg=cfg)
    cor_raw, _ = _predict_linear_model(feat, m_cor, basin_cfg=cfg)
    w2s_raw, _ = _predict_linear_model(feat, m_w2s, basin_cfg=cfg)

    sub_dyn_cm_km = np.maximum(0.0, sub_raw - float(m_sub["y0_static_baseline"]))
    cor_dyn_cm_km = np.maximum(0.0, cor_raw - float(m_cor["y0_static_baseline"]))
    w2s_dyn_cm_km = np.maximum(0.0, w2s_raw - float(m_w2s["y0_static_baseline"]))

    # Physically consistent additive slope update when Kalman updates head bias b_arr (m)
    if has_sat:
        c_len_km = float(cfg.raw["geometry"]["constriction_reach"]["length_km"])
        cor_rng = cfg.raw["geometry"]["corridor_km_range"]
        cor_len_km = max(1.0, float(cor_rng[1]) - float(cor_rng[0]))
        sub_dyn_cm_km = np.maximum(0.0, sub_dyn_cm_km + (b_arr / c_len_km) * 100.0)
        cor_dyn_cm_km = np.maximum(0.0, cor_dyn_cm_km + (b_arr / cor_len_km) * 100.0)

    # 3. Dual-wing live-storage adjustment (Mm^3) using audited Sentinel-1/2 upstream-arm hypsometry
    du = cfg.raw["datum_and_units"]
    hy_cfg = cfg.raw["hypsometry_upstream_arm"]
    s_min = float(du["operating_stage_min_native"])
    s_max = float(du["operating_stage_max_native"])
    h_min = float(hy_cfg["hypsometry_stage_min_m"])
    h_max = float(hy_cfg["hypsometry_stage_max_m"])
    a_min = float(hy_cfg["valid_area_min_km2"])
    a_max = float(hy_cfg["valid_area_max_km2"])

    hyps = bundle["hypsometry"]
    h_rel_m = np.clip((stage_ft - s_min) / max(s_max - s_min, 1e-6) * (h_max - h_min) + h_min, h_min, h_max)
    a_s2 = np.clip(hyps["wing2_s2_mndwi"]["slope_km2_per_m"] * h_rel_m + hyps["wing2_s2_mndwi"]["intercept_km2"], a_min, a_max)
    a_s1 = np.clip(hyps["wing2_s1_vv"]["slope_km2_per_m"] * h_rel_m + hyps["wing2_s1_vv"]["intercept_km2"], a_min, a_max)
    if hyps_mode == "s2":
        a_use = a_s2
    elif hyps_mode == "s1":
        a_use = a_s1
    else:
        a_use = 0.5 * (a_s1 + a_s2)

    stor_adj_Mm3 = np.maximum(0.0, exc_m) * a_use
    stor_adj_s1_Mm3 = np.maximum(0.0, exc_m) * a_s1
    stor_adj_s2_Mm3 = np.maximum(0.0, exc_m) * a_s2

    # 4. Operational Advisory Tier
    tiers = []
    for ef in exc_ft:
        if ef >= advisory_ft:
            tiers.append("ADVISORY (Elevated Decoupling)")
        elif ef >= watch_ft:
            tiers.append("WATCH (Moderate Decoupling)")
        else:
            tiers.append("NORMAL (Near-Flat Regime)")

    out = pd.DataFrame(
        {
            "date": feat["date"],
            "dam_stage_ft": stage_ft,
            "catchment_rain_mm": feat["catchment_rain_mm_clean"].to_numpy(dtype=float),
            "catchment_rain_30d_mm": feat["ens_rain_30d"].to_numpy(),
            "catchment_api_30d_mm": feat["ens_api_30d"].to_numpy(),
            "w2_excess_ft": exc_ft,
            "w2_excess_m": exc_m,
            "w2_excess_lo90_ft": lo90_exc_ft,
            "w2_excess_hi90_ft": hi90_exc_ft,
            "w2_excess_lo95_ft": lo95_exc_ft,
            "w2_excess_hi95_ft": hi95_exc_ft,
            "w2_advisory_stage_ft": w2_stage_ft,
            "w2_advisory_lo90_ft": w2_lo90_ft,
            "w2_advisory_hi90_ft": w2_hi90_ft,
            "w2_advisory_lo95_ft": w2_lo95_ft,
            "w2_advisory_hi95_ft": w2_hi95_ft,
            "subalong_grad_cm_km": sub_dyn_cm_km,
            "subalong_grad_ft_km": sub_dyn_cm_km * CM_KM_TO_FT_KM,
            "corridor_slope_cm_km": cor_dyn_cm_km,
            "corridor_slope_ft_km": cor_dyn_cm_km * CM_KM_TO_FT_KM,
            "wing2_backwater_slope_cm_km": w2s_dyn_cm_km,
            "kalman_bias_ft": b_arr * M_TO_FT,
            "kalman_gain": k_arr,
            "kalman_innovation_ft": nu_arr * M_TO_FT,
            "storage_adj_Mm3": stor_adj_Mm3,
            "storage_adj_s1_Mm3": stor_adj_s1_Mm3,
            "storage_adj_s2_Mm3": stor_adj_s2_Mm3,
            "advisory_tier": tiers,
        }
    )
    if slice_window and len(out) > int(window_days):
        out = out.iloc[-int(window_days) :].reset_index(drop=True)
    return out


def build_input_notices(
    data_mode: str,
    rows_df: Optional[pd.DataFrame],
    all_sat_passes: Optional[Sequence[dict]],
    used_sat_passes: Sequence[dict],
    pred_df: Optional[pd.DataFrame],
    *,
    bundle: Optional[dict] = None,
    window_days: int = 30,
    use_combined_rain: bool = False,
    hyps_mode: str = "midpoint",
    watch_ft: float = 1.0,
    advisory_ft: float = 2.0,
    basin_cfg: Optional[BasinConfig] = None,
    csv_notes: Optional[Sequence[str]] = None,
) -> Tuple[List[str], bool]:
    """Build exact operational notice lines mirroring kaptai_vdwg_app.html::showNotice.

    Returns (notes, is_error).
    """
    notes: List[str] = []
    bad = False
    has_pred = pred_df is not None and len(pred_df) > 0

    if not has_pred:
        bad = True
        notes.append(
            "No result: load a valid CSV file."
            if data_mode == "csv"
            else "No result: fetch the Open-Meteo rainfall first."
        )
    elif data_mode == "demo":
        last_dt = pd.Timestamp(pred_df.iloc[-1]["date"]).strftime("%Y-%m-%d")
        notes.append(
            "Demonstration with synthetic stages. These dates were also used to train the model, "
            "so this is not a test of accuracy."
        )
        if any(p["date"] == last_dt for p in used_sat_passes) and bundle is not None and rows_df is not None:
            passes_without = [p for p in used_sat_passes if p["date"] != last_dt]
            w_df = predict_operational_series(
                rows_df,
                bundle=bundle,
                window_days=window_days,
                use_combined_rain=use_combined_rain,
                sat_passes=passes_without,
                hyps_mode=hyps_mode,
                watch_ft=watch_ft,
                advisory_ft=advisory_ft,
                basin_cfg=basin_cfg,
            )
            w_last = w_df.iloc[-1]
            exc_s = f"{float(w_last['w2_excess_ft']):+.2f} ft"
            tier_short = str(w_last["advisory_tier"]).split(" ")[0]
            notes.append(f"This result uses a satellite pass from the same day. Without it: {exc_s} ({tier_short}).")
    elif data_mode == "sim":
        notes.append("Simulated inputs, not observations.")
    elif data_mode == "live":
        notes.append(
            "Only the latest stage and its 15-day change are entered, so the earlier stages are an "
            "estimated straight line. For a real stage history, use CSV upload."
        )
    else:
        notes.extend(list(csv_notes or []))

    if has_pred and data_mode != "demo" and rows_df is not None and len(rows_df) > 0:
        all_valid_passes = [p for p in (all_sat_passes or []) if parse_iso_date(p.get("date")) is not None]
        first_dt = parse_iso_date(rows_df["date"].iloc[0])
        if len(all_valid_passes) > len(used_sat_passes):
            notes.append("The satellite pass is after the latest day, so it was not used.")
        elif first_dt and any(p["date"] < first_dt for p in used_sat_passes):
            notes.append(
                "The satellite pass is before the first day of data, so its correction is approximate."
            )

    if has_pred and rows_df is not None and len(rows_df) > 0:
        cfg_use = basin_cfg or load_basin_config(DEFAULT_BASIN_CONFIG)
        ta = cfg_use.raw.get("training_applicability") or {}
        thr_low = cfg_use.low_stage_threshold_native
        latest_stage = float(pred_df["dam_stage_ft"].iloc[-1])
        is_low = latest_stage < thr_low
        win_key = "30d" if int(window_days) == 30 else "15d"
        rng_map = (ta.get("ens_log_api_ranges") or {}).get(win_key) or {}
        rng = rng_map.get("low_stage" if is_low else "high_stage")
        if rng is not None:
            feat_chk = engineer_operational_features(rows_df, window_days=int(window_days), basin_cfg=cfg_use)
            if len(feat_chk) > 0:
                api_col = f"ens_log_api_{win_key}"
                latest_api = float(feat_chk[api_col].iloc[-1])
                if latest_api < float(rng["min"]) or latest_api > float(rng["max"]):
                    notes.append(
                        "Recent rainfall is outside the range used to train the model for this water level. "
                        "Treat this result with extra caution."
                    )
        lw = ta.get("low_water_testing_error")
        if is_low and lw is not None:
            notes.append(
                f"At low water, the typical error in testing was about {float(lw['rmse_ft']):.1f} ft "
                f"({int(lw['n_dates'])} dates)."
            )

    return notes, bad


def run_operational_advisory(
    df_in: Optional[pd.DataFrame],
    bundle: dict,
    *,
    data_mode: str = "csv",
    window_days: int = 30,
    use_combined_rain: bool = False,
    sat_passes: Optional[Sequence[dict]] = None,
    hyps_mode: str = "midpoint",
    watch_ft: float = 1.0,
    advisory_ft: float = 2.0,
    basin_cfg: Optional[BasinConfig] = None,
    csv_notes: Optional[Sequence[str]] = None,
    strict_validation: bool = False,
) -> dict:
    """High-level operational runner matching kaptai_vdwg_app.html::updateAll + showNotice.

    Calculates on the full input history, filters future satellite passes (> newest day),
    slices the display output to the last `window_days` (30 or 15), and builds exact notices.
    """
    cfg = basin_cfg or load_basin_config(DEFAULT_BASIN_CONFIG)
    if df_in is None or len(df_in) == 0:
        notes, bad = build_input_notices(
            data_mode, None, sat_passes, [], None, csv_notes=csv_notes
        )
        return {
            "pred": pd.DataFrame(),
            "full_pred": pd.DataFrame(),
            "used_passes": [],
            "ignored_future_passes": [],
            "notices": notes,
            "is_error": bad,
            "error": None,
        }

    notes_in = list(csv_notes or [])
    work_df = df_in
    if strict_validation:
        vres = validate_operational_dataframe(df_in, basin_cfg=cfg)
        if "error" in vres:
            err_notices, bad = build_input_notices(data_mode, None, sat_passes, [], None)
            return {
                "pred": pd.DataFrame(),
                "full_pred": pd.DataFrame(),
                "used_passes": [],
                "ignored_future_passes": [],
                "notices": err_notices,
                "is_error": bad,
                "error": vres["error"],
            }
        work_df = vres["df"]
        if not notes_in:
            notes_in = list(vres["notes"])

    first_dt = parse_iso_date(work_df["date"].iloc[0])
    last_dt = parse_iso_date(work_df["date"].iloc[-1])
    used_passes, ignored_future, _ = filter_satellite_passes(sat_passes, first_dt, last_dt)

    full_pred = predict_operational_series(
        work_df,
        bundle=bundle,
        window_days=window_days,
        use_combined_rain=use_combined_rain,
        sat_passes=used_passes,
        hyps_mode=hyps_mode,
        watch_ft=watch_ft,
        advisory_ft=advisory_ft,
        basin_cfg=cfg,
    )
    disp_pred = full_pred.iloc[-int(window_days) :].reset_index(drop=True)
    notices, bad = build_input_notices(
        data_mode,
        work_df,
        sat_passes,
        used_passes,
        disp_pred,
        bundle=bundle,
        window_days=window_days,
        use_combined_rain=use_combined_rain,
        hyps_mode=hyps_mode,
        watch_ft=watch_ft,
        advisory_ft=advisory_ft,
        basin_cfg=cfg,
        csv_notes=notes_in,
    )
    return {
        "pred": disp_pred,
        "full_pred": full_pred,
        "used_passes": used_passes,
        "ignored_future_passes": ignored_future,
        "notices": notices,
        "is_error": bad,
        "error": None,
    }


def reconstruct_longitudinal_profile(
    bundle: dict, w2_excess_ft: float, dam_stage_ft: float, basin_cfg: Optional[BasinConfig] = None
) -> pd.DataFrame:
    """Reconstruct dynamic longitudinal water-surface profile north of the dam up to profile_max_km."""
    cfg = basin_cfg or load_basin_config(DEFAULT_BASIN_CONFIG)
    max_km = int(cfg.profile_max_km)
    shape = bundle["longitudinal_dynamic_shape_norm"]
    kms = sorted(int(k) for k in shape.keys() if 0 <= int(k) <= max_km)
    norms = np.array([shape[str(k)] for k in kms], dtype=float)
    exc_ft_prof = np.maximum(0.0, w2_excess_ft) * norms
    return pd.DataFrame(
        {
            "km_north_of_dam": kms,
            "dynamic_excess_ft": exc_ft_prof,
            "advisory_stage_ft_pwd": dam_stage_ft + exc_ft_prof,
        }
    )


def fetch_open_meteo_catchment_rainfall(
    past_days: int = 60,
    forecast_days: int = 1,
    basin_cfg: Optional[BasinConfig] = None,
    *,
    last_day: Optional[str] = None,
    http_get: Any = None,
) -> Tuple[Optional[pd.DataFrame], str]:
    """Fetch recent daily catchment rainfall from Open-Meteo API across all configured basin points.

    Mirrors kaptai_vdwg_app.html::fetchLiveOpenMeteo strictly:
      - Queries past_days=60, forecast_days=1 in the basin timezone (Asia/Dhaka).
      - Keeps ONLY completed days <= yesterday (Asia/Dhaka); zero forecast days used.
      - Rejects any day where any point has missing/non-finite/negative rainfall (never treats missing as 0).
      - Requires at least 30 completed days; returns (None, status_msg) on any error.
    """
    if http_get is None:
        try:
            import requests
        except ImportError:
            return None, "Open-Meteo unavailable (requests package unavailable). No result is shown."
        http_get = requests.get

    cfg = basin_cfg or load_basin_config(DEFAULT_BASIN_CONFIG)
    pts = cfg.rainfall_points
    tz_raw = str(cfg.raw.get("timezone", "Asia/Dhaka"))
    tz_enc = quote(tz_raw, safe="")
    cutoff_day = parse_iso_date(last_day) if last_day is not None else last_day_str(tz_raw)
    if cutoff_day is None:
        return None, f"Open-Meteo unavailable (invalid cutoff date {last_day!r}). No result is shown."

    results = []
    try:
        for name, lat, lon in pts:
            url = (
                "https://api.open-meteo.com/v1/forecast"
                f"?latitude={lat}&longitude={lon}&daily=precipitation_sum"
                f"&past_days={int(past_days)}&forecast_days={int(forecast_days)}&timezone={tz_enc}"
            )
            r = http_get(url, timeout=8)
            status_code = getattr(r, "status_code", 200)
            if status_code >= 400:
                raise RuntimeError(f"HTTP {status_code}")
            js = r.json()["daily"]
            results.append({"name": name, "time": list(js["time"]), "precip": list(js["precipitation_sum"])})

        n_pts = len(results)
        past_rows: List[dict] = []
        for i, d_raw in enumerate(results[0]["time"]):
            d_iso = parse_iso_date(d_raw)
            if not d_iso or d_iso > cutoff_day:
                continue
            vals: List[float] = []
            for res in results:
                if i >= len(res["time"]) or parse_iso_date(res["time"][i]) != d_iso:
                    raise ValueError(f"rainfall is missing for {d_iso}")
                v = res["precip"][i] if i < len(res["precip"]) else None
                if v is None or isinstance(v, bool):
                    raise ValueError(f"rainfall is missing for {d_iso}")
                try:
                    vf = float(v)
                except (TypeError, ValueError):
                    raise ValueError(f"rainfall is missing for {d_iso}")
                if not math.isfinite(vf) or vf < 0.0:
                    raise ValueError(f"rainfall is missing for {d_iso}")
                vals.append(vf)

            cat_mm = sum(vals[:-1]) / (n_pts - 1) if n_pts > 1 else vals[0]
            dam_mm = vals[-1]
            row = {"date": d_iso, "catchment_rain_mm": cat_mm, "dam_rain_mm": dam_mm}
            for (pt_name, _, _), vf in zip(pts, vals):
                row[pt_name] = vf
            past_rows.append(row)

        if len(past_rows) < 30:
            raise ValueError("fewer than 30 days returned")

        # Verify daily continuity over the returned past window
        past_rows.sort(key=lambda r: r["date"])
        day_nums = [dt.date.fromisoformat(r["date"]).toordinal() for r in past_rows]
        for i in range(len(past_rows) - 1, 0, -1):
            if day_nums[i] - day_nums[i - 1] != 1:
                if len(past_rows) - i < 30:
                    raise ValueError(
                        f"dates are missing between {past_rows[i - 1]['date']} and {past_rows[i]['date']}"
                    )
                past_rows = past_rows[i:]
                break

        out_df = pd.DataFrame(past_rows)
        return (
            out_df,
            f"Loaded {len(past_rows)} days up to {cutoff_day} ({tz_raw}) from Open-Meteo. No forecast is used.",
        )
    except Exception as exc:
        return None, f"Open-Meteo unavailable ({exc}). No result is shown."


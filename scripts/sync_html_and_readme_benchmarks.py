#!/usr/bin/env python3
"""
Rebuild embedded benchmark tables in kaptai_vdwg_app.html (bench_loyo,
bench_alert, bench_s1s2) and the Out-of-Sample Validation Summary table in
README.md directly from results/table_*.csv.

Does NOT touch model weights, features, thresholds, demo presets, or JS logic.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CONFIG_PATH = ROOT / "configs" / "kaptai_lake.json"
HTML_PATH = ROOT / "kaptai_vdwg_app.html"
README_PATH = ROOT / "README.md"
M_TO_FT = 3.280839895013123


def _num_or_none(val: Any, digits: int = 6) -> Any:
    if pd.isna(val):
        return None
    return round(float(val), digits)


def _extract_n_from_cv_mode(cv_mode: str, fallback: int) -> int:
    m = re.search(r"n(\d+)", str(cv_mode))
    return int(m.group(1)) if m else int(fallback)


def refresh_low_water_error_in_config() -> Dict[str, Any]:
    """Update training_applicability.low_water_testing_error directly from M3b LOYO OOF results."""
    cfg_raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    oof = pd.read_csv(RESULTS / "oof_loyo_wing2_head.csv")
    m3b_lo = oof[(oof["model"] == "M3b_CatchmentEns_30d_Kalman") & (oof["is_low_stage"].astype(bool))]
    err = (m3b_lo["y_pred"].to_numpy(dtype=float) - m3b_lo["y_true"].to_numpy(dtype=float))
    rmse_ft = float((err ** 2).mean() ** 0.5) * M_TO_FT
    ta = cfg_raw.setdefault("training_applicability", {})
    ta["low_water_testing_error"] = {
        "source_model": "M3b_CatchmentEns_30d_Kalman",
        "source_cv": "LOYO",
        "rmse_ft": round(rmse_ft, 6),
        "n_dates": int(len(m3b_lo)),
    }
    CONFIG_PATH.write_text(json.dumps(cfg_raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return cfg_raw


def build_html_benchmarks() -> Dict[str, List[Dict[str, Any]]]:
    loyo_df = pd.read_csv(RESULTS / "table_loyo_wing2_head.csv")
    n_loyo = int(loyo_df["n"].iloc[0])

    bench_loyo = [
        {
            "model": str(r["model"]),
            "n": int(r["n"]),
            "rmse": _num_or_none(r["rmse"]),
            "rmse_ft": _num_or_none(r["rmse_ft"]),
            "mae": _num_or_none(r["mae"]),
            "r2": _num_or_none(r["r2"]),
            "rmse_dd": _num_or_none(r["rmse_dd"]),
            "cov90": _num_or_none(r["cov90"]),
            "cov95": _num_or_none(r["cov95"]),
            "width90_ft": _num_or_none(r["width90_ft"]),
        }
        for _, r in loyo_df.iterrows()
    ]

    alert_df = pd.read_csv(RESULTS / "table_alert_skill_and_storage.csv")
    alert_l = alert_df[alert_df["cv_mode"].astype(str).str.startswith("LOYO")].copy()
    n_alert = _extract_n_from_cv_mode(alert_l["cv_mode"].iloc[0], n_loyo)
    bench_alert = [
        {
            "model": str(r["model"]),
            "n": n_alert,
            "watch_1ft_pod": _num_or_none(r["watch_1ft_pod"]),
            "watch_1ft_far": _num_or_none(r["watch_1ft_far"]),
            "watch_1ft_csi": _num_or_none(r["watch_1ft_csi"]),
            "advisory_2ft_pod": _num_or_none(r["advisory_2ft_pod"]),
            "advisory_2ft_far": _num_or_none(r["advisory_2ft_far"]),
            "storage_mae_dd_Mm3": _num_or_none(r["storage_mae_dd_Mm3"]),
            "storage_err_red_dd_pct": _num_or_none(r["storage_err_red_dd_pct"]),
        }
        for _, r in alert_l.iterrows()
    ]

    s1s2_df = pd.read_csv(RESULTS / "table_s1s2_assimilation_sensitivity.csv")
    s1s2_l = s1s2_df[s1s2_df["cv_mode"].astype(str).str.startswith("LOYO")].copy()
    bench_s1s2 = [
        {
            "scenario": str(r["scenario"]),
            "n": int(r["n"]),
            "rmse": _num_or_none(r["rmse"]),
            "rmse_ft": _num_or_none(r["rmse_ft"]),
            "r2": _num_or_none(r["r2"]),
            "cov90": _num_or_none(r["cov90"]),
            "cov95": _num_or_none(r["cov95"]),
            "mean_r_s1s2_sd_m": _num_or_none(r["mean_r_s1s2_sd_m"]),
        }
        for _, r in s1s2_l.iterrows()
    ]

    return {
        "bench_loyo": bench_loyo,
        "bench_alert": bench_alert,
        "bench_s1s2": bench_s1s2,
    }


def update_html(benchmarks: Dict[str, List[Dict[str, Any]]], basin_cfg: Dict[str, Any]) -> None:
    html = HTML_PATH.read_text(encoding="utf-8")
    m = re.search(r"const APP_DATA = (\{.*?\});\n", html, re.S)
    if not m:
        raise RuntimeError("Could not find const APP_DATA in kaptai_vdwg_app.html")
    app_data = json.loads(m.group(1))
    app_data["basin_cfg"] = basin_cfg
    app_data["bench_loyo"] = benchmarks["bench_loyo"]
    app_data["bench_alert"] = benchmarks["bench_alert"]
    app_data["bench_s1s2"] = benchmarks["bench_s1s2"]
    new_line = "const APP_DATA = " + json.dumps(app_data, separators=(",", ":")) + ";\n"
    HTML_PATH.write_text(html[: m.start()] + new_line + html[m.end() :], encoding="utf-8")
    print(
        f"Updated {HTML_PATH.name}: basin_cfg synced from {CONFIG_PATH.name}, "
        f"bench_loyo={len(benchmarks['bench_loyo'])} rows (n={benchmarks['bench_loyo'][0]['n']}), "
        f"bench_alert={len(benchmarks['bench_alert'])} rows (n={benchmarks['bench_alert'][0]['n']}), "
        f"bench_s1s2={len(benchmarks['bench_s1s2'])} rows (n={benchmarks['bench_s1s2'][0]['n']})."
    )


def _fmt_signed(v: float, d: int = 3) -> str:
    s = f"{abs(v):.{d}f}"
    return f"−{s}" if v < 0 else s


def update_readme_table() -> None:
    loyo = pd.read_csv(RESULTS / "table_loyo_wing2_head.csv").set_index("model")
    roll = pd.read_csv(RESULTS / "table_rolling_wing2_head.csv").set_index("model")
    sens = pd.read_csv(RESULTS / "table_loyo_wing2_head_sens.csv")
    alert = pd.read_csv(RESULTS / "table_alert_skill_and_storage.csv")
    al_l = alert[alert["cv_mode"].astype(str).str.startswith("LOYO")].set_index("model")
    al_r = alert[alert["cv_mode"].astype(str).str.startswith("Rolling")].set_index("model")

    n_loyo = int(loyo["n"].iloc[0])
    n_roll = int(roll["n"].iloc[0])
    n_sens = int(sens["n"].iloc[0])

    specs = [
        ("B0: Flat Lake (Status Quo)", "B0_FlatLake", False),
        ("M1: Seasonal Harmonic (DOY)", "M1_Harmonic_DOY", False),
        ("M1b: Dam Stage Only (No Rain)", "M1b_StageOnly", False),
        ("M2a: Dam Gauge + Dam Rain (30d)", "M2a_DamRain_30d", False),
        ("M2b: Dam Gauge + ERA5 Catch. (30d)", "M2b_ERA5_Catchment_30d", False),
        ("M2d: Catchment Ensemble (30d)", "M2d_CatchmentEns_30d", False),
        ("M3: Stage Only + SWOT/ATL13 Kalman", "M3_StageOnly_Kalman", False),
        ("M3a: ERA5 (30d) + SWOT/ATL13 Kalman", "M3a_ERA5_30d_Kalman", True),
        ("M3b: Catch. Ens. (30d) + Kalman", "M3b_CatchmentEns_30d_Kalman", True),
    ]

    lines = [
        f"Evaluated strictly out-of-sample under Leave-One-Year-Out (`LOYO`, *n* = {n_loyo} across 2020–2026; expanded sensitivity *n* = {n_sens}) and chronological Rolling-Forward CV (`2024–2026`, *n* = {n_roll}):",
        "",
        "| Model Tier | LOYO RMSE (m / ft) | LOYO *R*² | LOYO 90% / 95% Cov. | Rolling RMSE (m / ft) | Rolling *R*² | Drawdown Storage MAE Red. (LOYO / Rolling) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, model, bold in specs:
        rl = loyo.loc[model]
        rr = roll.loc[model]
        cov_str = "—" if pd.isna(rl["cov90"]) else f"{rl['cov90'] * 100:.1f}% / {rl['cov95'] * 100:.1f}%"
        c1 = f"{rl['rmse']:.3f} / {rl['rmse_ft']:.2f}"
        c2 = _fmt_signed(float(rl["r2"]), 3)
        c3 = cov_str
        c4 = f"{rr['rmse']:.3f} / {rr['rmse_ft']:.2f}"
        c5 = _fmt_signed(float(rr["r2"]), 3)
        c6 = f"{al_l.loc[model, 'storage_err_red_dd_pct']:.1f}% / {al_r.loc[model, 'storage_err_red_dd_pct']:.1f}%"
        if bold:
            c1, c2, c3, c4, c5, c6 = (f"**{x}**" for x in (c1, c2, c3, c4, c5, c6))
        lines.append(f"| **{label}** | {c1} | {c2} | {c3} | {c4} | {c5} | {c6} |")

    new_block = "\n".join(lines) + "\n"
    readme = README_PATH.read_text(encoding="utf-8")
    pat = re.compile(
        r"Evaluated strictly out-of-sample under Leave-One-Year-Out.*?\n\n\| Model Tier \|.*?(?=\n- \*\*Skill Decomposition:\*\*)",
        re.S,
    )
    if not pat.search(readme):
        raise RuntimeError("Could not locate Out-of-Sample Validation table block in README.md")
    README_PATH.write_text(pat.sub(new_block, readme, count=1), encoding="utf-8")
    print(f"Updated {README_PATH.name} validation table (LOYO n={n_loyo}, sens n={n_sens}, Rolling n={n_roll}).")


def main() -> None:
    basin_cfg = refresh_low_water_error_in_config()
    benchmarks = build_html_benchmarks()
    update_html(benchmarks, basin_cfg)
    update_readme_table()


if __name__ == "__main__":
    main()

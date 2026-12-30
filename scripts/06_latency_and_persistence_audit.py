#!/usr/bin/env python3
"""Reproduce Tables 7, 8, and 9 (Stratified LOYO diagnostics & stage-stratified coverage,
year-block bootstrap CIs & Wilcoxon tests, latency-aware causal M3b / M2d / Persistence
benchmarks, and post-hoc fixed-tau_b sensitivity) strictly from public repository files:
  - results/oof_loyo_wing2_head.csv
  - results/trained_operational_model.json
Zero dependency on private BPDB spreadsheets.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

M_TO_FT = 1.0 / 0.3048
ROOT = Path(__file__).resolve().parents[1]
OOF_PATH = ROOT / "results" / "oof_loyo_wing2_head.csv"
MOD_PATH = ROOT / "results" / "trained_operational_model.json"

FALLBACK_PER_FOLD_TAU = {2020: 45.0, 2022: 45.0, 2023: 21.0, 2024: 45.0, 2025: 45.0, 2026: 45.0}


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[int, float, float, float, float]:
    e = y_pred - y_true
    rmse = float(np.sqrt(np.mean(e ** 2)))
    bias = float(np.mean(e))
    ss_res = float(np.sum(e ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return len(y_true), rmse, rmse * M_TO_FT, bias, r2


def sensor_obs_var(sensor: str, n_seg_min: float, r_swot: float, r_atl13: float) -> float:
    """Match scripts/02_models_and_validation.py sensor variance scaling identically."""
    if "SWOT" in str(sensor).upper():
        return float(r_swot)
    nseg = float(n_seg_min) if pd.notna(n_seg_min) else 10.0
    return float(r_atl13) * max(1.0, 30.0 / max(nseg, 5.0))


def _fold_tau_map(m3b: pd.DataFrame) -> Dict[int, float]:
    if "tau_b_fold" in m3b.columns and m3b["tau_b_fold"].notna().any():
        return {int(yr): float(g["tau_b_fold"].iloc[0]) for yr, g in m3b.groupby("year")}
    return dict(FALLBACK_PER_FOLD_TAU)


def replay_m3b_with_delay(
    m3b: pd.DataFrame,
    m2d: pd.DataFrame,
    r_swot: float,
    r_atl13: float,
    d_swot: int,
    d_atl13: int,
) -> np.ndarray:
    tau_map = _fold_tau_map(m3b)
    preds = np.zeros(len(m3b))
    for yr, g in m3b.groupby("year"):
        g = g.sort_values("date")
        tb = tau_map[int(yr)]
        obs_hist = []
        for idx_r, row in g.iterrows():
            dt = pd.Timestamp(row["date"])
            avail = [o for o in obs_hist if o["avail_dt"] <= dt]
            b, P, prev_dt = 0.0, None, None
            for o in avail:
                odt, q_v = o["obs_dt"], o["q_var"]
                if prev_dt is None:
                    b_p, P_p = 0.0, q_v
                else:
                    phi = math.exp(-max(0.0, float((odt - prev_dt).days)) / tb)
                    b_p = phi * b
                    P_p = (phi ** 2) * P + q_v * (1.0 - phi ** 2)
                K = P_p / (P_p + o["R_s"])
                b = b_p + K * (o["y_true"] - (o["y_prior"] + b_p))
                P = (1.0 - K) * P_p
                prev_dt = odt
            if prev_dt is None:
                b_now = 0.0
            else:
                b_now = math.exp(-max(0.0, float((dt - prev_dt).days)) / tb) * b
            preds[idx_r] = float(row["y_prior"]) + b_now
            is_swot = "SWOT" in str(row["sensor"]).upper()
            nseg = row["n_seg_min"] if "n_seg_min" in g.columns else np.nan
            obs_hist.append(
                {
                    "obs_dt": dt,
                    "avail_dt": dt + pd.Timedelta(days=d_swot if is_swot else d_atl13),
                    "y_true": float(row["y_true"]),
                    "y_prior": float(row["y_prior"]),
                    "R_s": sensor_obs_var(row["sensor"], nseg, r_swot, r_atl13),
                    "q_var": float(m2d.loc[idx_r, "sd_pred"]) ** 2,
                }
            )
    return preds


def replay_persistence(m3b: pd.DataFrame, d_swot: int, d_atl13: int) -> np.ndarray:
    preds = np.zeros(len(m3b))
    for yr, g in m3b.groupby("year"):
        g = g.sort_values("date")
        obs_hist = []
        for idx_r, row in g.iterrows():
            dt = pd.Timestamp(row["date"])
            avail = [o for o in obs_hist if o["avail_dt"] <= dt]
            preds[idx_r] = float(row["y0_fold"]) if not avail else avail[-1]["y_true"]
            is_swot = "SWOT" in str(row["sensor"]).upper()
            obs_hist.append(
                {
                    "avail_dt": dt + pd.Timedelta(days=d_swot if is_swot else d_atl13),
                    "y_true": float(row["y_true"]),
                }
            )
    return preds


def replay_fixed_tau(
    m3b: pd.DataFrame, m2d: pd.DataFrame, r_swot: float, r_atl13: float, tb: float
) -> np.ndarray:
    preds = np.zeros(len(m3b))
    for yr, g in m3b.groupby("year"):
        g = g.sort_values("date")
        b, P, prev_dt = 0.0, None, None
        for idx_r, row in g.iterrows():
            dt = pd.Timestamp(row["date"])
            q_v = float(m2d.loc[idx_r, "sd_pred"]) ** 2
            if prev_dt is None:
                b_p, P_p = 0.0, q_v
            elif math.isinf(tb):
                b_p, P_p = b, P
            else:
                phi = math.exp(-max(0.0, float((dt - prev_dt).days)) / tb)
                b_p = phi * b
                P_p = (phi ** 2) * P + q_v * (1.0 - phi ** 2)
            preds[idx_r] = float(row["y_prior"]) + b_p
            nseg = row["n_seg_min"] if "n_seg_min" in g.columns else np.nan
            R_s = sensor_obs_var(row["sensor"], nseg, r_swot, r_atl13)
            K = P_p / (P_p + R_s)
            b = b_p + K * (float(row["y_true"]) - (float(row["y_prior"]) + b_p))
            P = (1.0 - K) * P_p
            prev_dt = dt
    return preds


def compute_audit_tables(oof_path: Path = OOF_PATH, mod_path: Path = MOD_PATH) -> dict:
    oof = pd.read_csv(oof_path)
    with open(mod_path, encoding="utf-8") as f:
        mod = json.load(f)

    m3b = oof[oof["model"] == "M3b_CatchmentEns_30d_Kalman"].sort_values("date").reset_index(drop=True)
    m2d = oof[oof["model"] == "M2d_CatchmentEns_30d"].sort_values("date").reset_index(drop=True)
    m2a = oof[oof["model"] == "M2a_DamRain_30d"].sort_values("date").reset_index(drop=True)
    m1b = oof[oof["model"] == "M1b_StageOnly"].sort_values("date").reset_index(drop=True)

    r_swot = float(mod["head_models"]["catchment_ens_30d"]["r_swot"])
    r_atl13 = float(mod["head_models"]["catchment_ens_30d"]["r_atl13_base"])

    # --- Table 7: Stratified LOYO Diagnostics & Coverage ---
    t7_strata = []
    for label, mask in [
        ("Sensor: SWOT_Raster", m3b["sensor"] == "SWOT_Raster"),
        ("Sensor: ATL13_v007", m3b["sensor"] == "ATL13_v007"),
        ("SWOT CRID: PGD0", m3b["crid"] == "PGD0"),
        ("SWOT CRID: PID0", m3b["crid"] == "PID0"),
    ]:
        sub = m3b[mask]
        n, rm, rft, b, r2 = calc_metrics(sub["y_true"].to_numpy(), sub["y_pred"].to_numpy())
        t7_strata.append({"stratum": label, "n": n, "rmse_m": rm, "rmse_ft": rft, "bias_m": b, "r2": r2})

    for yr, sub in m3b.groupby("year"):
        n, rm, rft, b, r2 = calc_metrics(sub["y_true"].to_numpy(), sub["y_pred"].to_numpy())
        t7_strata.append({"stratum": f"Year {int(yr)}", "n": n, "rmse_m": rm, "rmse_ft": rft, "bias_m": b, "r2": r2})

    dt_series = pd.to_datetime(m3b["date"])
    gap_d = dt_series.groupby(m3b["year"]).diff().dt.days
    t7_gaps = []
    for label, mask in [
        ("Gap <= 15 d", gap_d <= 15),
        ("Gap 16-30 d", (gap_d > 15) & (gap_d <= 30)),
        ("Gap > 30 d", gap_d > 30),
    ]:
        sub = m3b[mask]
        n, rm, rft, _, _ = calc_metrics(sub["y_true"].to_numpy(), sub["y_pred"].to_numpy())
        t7_gaps.append({"stratum": label, "n": n, "rmse_m": rm, "rmse_ft": rft})

    lo = m3b["is_low_stage"].astype(bool)
    t7_cov = []
    for label, mask in [("Low-stage PI cov.", lo), ("High-stage PI cov.", ~lo)]:
        sub = m3b[mask]
        n = len(sub)
        c90 = int(((sub["y_true"] >= sub["lo90"]) & (sub["y_true"] <= sub["hi90"])).sum())
        c95 = int(((sub["y_true"] >= sub["lo95"]) & (sub["y_true"] <= sub["hi95"])).sum())
        t7_cov.append(
            {
                "stratum": label,
                "n": n,
                "cov90_n": c90,
                "cov90_pct": 100.0 * c90 / n,
                "cov95_n": c95,
                "cov95_pct": 100.0 * c95 / n,
            }
        )

    rng = np.random.default_rng(42)
    years = sorted(m3b["year"].unique())
    yr_arr = m3b["year"].to_numpy()
    idx_by_yr = {y: np.where(yr_arr == y)[0] for y in years}
    pairs: List[Tuple[str, pd.DataFrame, pd.DataFrame]] = [("M2a -> M2d", m2a, m2d), ("M2d -> M3b", m2d, m3b)]
    if len(m1b) == len(m3b):
        pairs = [("M1b -> M2d", m1b, m2d), ("M1b -> M3b", m1b, m3b)] + pairs

    t7_boot = []
    for label, a, b in pairs:
        ea = a["y_pred"].to_numpy() - a["y_true"].to_numpy()
        eb = b["y_pred"].to_numpy() - b["y_true"].to_numpy()
        d_rmse = float(np.sqrt(np.mean(ea ** 2)) - np.sqrt(np.mean(eb ** 2)))
        w_stat, p_val = wilcoxon(ea ** 2, eb ** 2)
        boots = []
        for _ in range(10000):
            samp = rng.choice(years, size=len(years), replace=True)
            idx = np.concatenate([idx_by_yr[y] for y in samp])
            boots.append(np.sqrt(np.mean(ea[idx] ** 2)) - np.sqrt(np.mean(eb[idx] ** 2)))
        lo_ci, hi_ci = np.percentile(boots, [2.5, 97.5])
        t7_boot.append(
            {
                "comparison": label,
                "d_rmse_m": d_rmse,
                "ci_lo_m": float(lo_ci),
                "ci_hi_m": float(hi_ci),
                "wilcoxon_w": float(w_stat),
                "wilcoxon_p": float(p_val),
            }
        )

    # --- Table 8: Latency-Aware Causal LOYO Replay ---
    y_true = m3b["y_true"].to_numpy()
    y0 = m3b["y0_fold"].to_numpy()
    obs_exc_ft = (y_true - y0) * M_TO_FT
    lo_arr = lo.to_numpy()
    sw = (m3b["year"] >= 2024).to_numpy()
    pre = ~sw
    n_adv = int((obs_exc_ft >= 2.0).sum())

    t8_rows = []
    replay_list = [
        ("M3b (0 / 0 d)", replay_m3b_with_delay(m3b, m2d, r_swot, r_atl13, 0, 0)),
        ("M3b (3 / 45 d)", replay_m3b_with_delay(m3b, m2d, r_swot, r_atl13, 3, 45)),
        ("M3b (10 / 45 d)", replay_m3b_with_delay(m3b, m2d, r_swot, r_atl13, 10, 45)),
        ("M3b (30 / 60 d)", replay_m3b_with_delay(m3b, m2d, r_swot, r_atl13, 30, 60)),
        ("M2d Prior Only", m2d["y_pred"].to_numpy()),
        ("Persistence (0 / 0 d)", replay_persistence(m3b, 0, 0)),
        ("Persistence (3 / 45 d)", replay_persistence(m3b, 3, 45)),
    ]
    for label, pr in replay_list:
        e = pr - y_true
        pe = (pr - y0) * M_TO_FT
        tp = int(((obs_exc_ft >= 2.0) & (pe >= 2.0)).sum())
        fp = int(((obs_exc_ft < 2.0) & (pe >= 2.0)).sum())
        t8_rows.append(
            {
                "regime": label,
                "rmse_all_m": float(np.sqrt(np.mean(e ** 2))),
                "rmse_low_m": float(np.sqrt(np.mean(e[lo_arr] ** 2))),
                "rmse_2020_23_m": float(np.sqrt(np.mean(e[pre] ** 2))),
                "rmse_2024_26_m": float(np.sqrt(np.mean(e[sw] ** 2))),
                "adv_tp": tp,
                "adv_n": n_adv,
                "adv_fp": fp,
            }
        )

    # Verify exact parity between M3b (0 / 0 d) replay and saved M3b OOF y_pred
    max_replay_diff = float(np.max(np.abs(replay_list[0][1] - m3b["y_pred"].to_numpy())))

    # --- Table 9: Post-Hoc Fixed-tau_b Sensitivity ---
    t9_rows = []
    for tb in [5.0, 15.0, 30.0, 45.0, 60.0, 90.0, 120.0, 180.0, float("inf")]:
        pr = replay_fixed_tau(m3b, m2d, r_swot, r_atl13, tb)
        _, rm, rft, _, r2 = calc_metrics(y_true, pr)
        lbl = "inf (random walk)" if math.isinf(tb) else f"{int(tb)} d"
        t9_rows.append({"tau_b_label": lbl, "rmse_m": rm, "rmse_ft": rft, "r2": r2})

    return {
        "n_loyo": int(len(m3b)),
        "fold_tau_b": _fold_tau_map(m3b),
        "max_zero_delay_replay_diff_m": max_replay_diff,
        "table_7_strata": t7_strata,
        "table_7_gaps": t7_gaps,
        "table_7_coverage": t7_cov,
        "table_7_bootstrap": t7_boot,
        "table_8_latency": t8_rows,
        "table_9_fixed_tau": t9_rows,
    }


def print_audit_tables(res: dict) -> None:
    print("=" * 78)
    print(f"TABLE 7: Stratified LOYO (n = {res['n_loyo']}) Diagnostics & Coverage (M3b)")
    print("=" * 78)
    for r in res["table_7_strata"]:
        print(
            f"  {r['stratum']:22s} | n={r['n']:2d} | RMSE={r['rmse_m']:.3f} m ({r['rmse_ft']:.2f} ft) | "
            f"Bias={r['bias_m']:+.3f} m | R2={r['r2']:+.3f}"
        )
    for r in res["table_7_gaps"]:
        print(f"  {r['stratum']:22s} | n={r['n']:2d} | RMSE={r['rmse_m']:.3f} m ({r['rmse_ft']:.2f} ft)")
    for r in res["table_7_coverage"]:
        print(
            f"  {r['stratum']:22s} | n={r['n']:2d} | "
            f"90%={r['cov90_pct']:.1f}% ({r['cov90_n']}/{r['n']}) | "
            f"95%={r['cov95_pct']:.1f}% ({r['cov95_n']}/{r['n']})"
        )

    print("\nYear-Block Bootstrap (10,000 resamples) & Paired Wilcoxon (squared error):")
    for r in res["table_7_bootstrap"]:
        print(
            f"  {r['comparison']:12s}: dRMSE={r['d_rmse_m']:+.4f} m | "
            f"95% CI=[{r['ci_lo_m']:+.4f}, {r['ci_hi_m']:+.4f}] m | "
            f"W={r['wilcoxon_w']:.1f}, p={r['wilcoxon_p']:.4f}"
        )

    print("\n" + "=" * 78)
    print("TABLE 8: Latency-Aware Causal LOYO Replay, M2d Prior, & Persistence")
    print("=" * 78)
    for r in res["table_8_latency"]:
        print(
            f"  {r['regime']:24s} | All={r['rmse_all_m']:.4f} m | "
            f"Low={r['rmse_low_m']:.4f} m | "
            f"2020-23={r['rmse_2020_23_m']:.4f} m | "
            f"2024-26={r['rmse_2024_26_m']:.4f} m | Adv={r['adv_tp']}/{r['adv_n']} (FP={r['adv_fp']})"
        )
    print(f"  [Replay parity check] max |M3b(0/0 d) - saved OOF y_pred| = {res['max_zero_delay_replay_diff_m']:.2e} m")

    print("\n" + "=" * 78)
    print(f"TABLE 9: Post-Hoc Fixed-tau_b Sensitivity Replay (n = {res['n_loyo']})")
    print("=" * 78)
    for r in res["table_9_fixed_tau"]:
        print(f"  tau_b = {r['tau_b_label']:18s} | RMSE={r['rmse_m']:.4f} m ({r['rmse_ft']:.3f} ft) | R2={r['r2']:.3f}")


def export_audit_csvs(res: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(res["table_7_strata"]).to_csv(out_dir / "table_7_stratified_loyo_diagnostics.csv", index=False)
    pd.DataFrame(res["table_8_latency"]).to_csv(out_dir / "table_8_latency_and_persistence.csv", index=False)
    pd.DataFrame(res["table_9_fixed_tau"]).to_csv(out_dir / "table_9_posthoc_kalman_tau_sensitivity.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce public Tables 7-9 from OOF CSV and model JSON.")
    ap.add_argument("--json-out", default=None, help="Optional path to save machine-readable JSON audit summary.")
    ap.add_argument("--export-csv-dir", default=None, help="Optional directory to export public Tables 7-9 as CSVs.")
    args = ap.parse_args()
    res = compute_audit_tables()
    print_audit_tables(res)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    if args.export_csv_dir:
        export_audit_csvs(res, Path(args.export_csv_dir))


if __name__ == "__main__":
    main()

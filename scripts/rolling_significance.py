#!/usr/bin/env python3
"""Paired significance tests (year-block bootstrap 95% CIs + paired Wilcoxon signed-rank)
for strictly chronological Rolling-Forward CV (2024-2026, n = 47, 3 calendar-year blocks).

Uses the exact same statistical method and RNG seed (42) as
scripts/06_latency_and_persistence_audit.py, applied to results/oof_rolling_wing2_head.csv.
Zero dependency on private BPDB spreadsheets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
OOF_ROLL_PATH = ROOT / "results" / "oof_rolling_wing2_head.csv"
OOF_LOYO_PATH = ROOT / "results" / "oof_loyo_wing2_head.csv"

COMPARISONS: List[Tuple[str, str, str]] = [
    ("M1b -> M2d", "M1b_StageOnly", "M2d_CatchmentEns_30d"),
    ("M2d -> M3b", "M2d_CatchmentEns_30d", "M3b_CatchmentEns_30d_Kalman"),
    ("M1b -> M3", "M1b_StageOnly", "M3_StageOnly_Kalman"),
    ("M3 -> M3b", "M3_StageOnly_Kalman", "M3b_CatchmentEns_30d_Kalman"),
]

EXPLORATORY_COMPARISON: Tuple[str, str, str] = (
    "M2e -> M3c",
    "M2e_Combined_30d",
    "M3c_Combined_30d_Kalman",
)


def _eval_pair(
    oof: pd.DataFrame,
    label: str,
    ma: str,
    mb: str,
    rng: np.random.Generator,
    n_boot: int,
) -> Tuple[dict, int, List[int]]:
    a = oof[oof["model"] == ma].sort_values("date").reset_index(drop=True)
    b = oof[oof["model"] == mb].sort_values("date").reset_index(drop=True)
    if len(a) == 0 or len(b) == 0:
        raise ValueError(f"Missing model(s) {ma} / {mb}")
    if len(a) != len(b) or not (a["date"].to_numpy() == b["date"].to_numpy()).all():
        raise ValueError(f"Date alignment mismatch for {ma} vs {mb}")

    years = sorted(int(y) for y in a["year"].unique())
    yr_arr = a["year"].to_numpy()
    idx_by_yr = {y: np.where(yr_arr == y)[0] for y in years}

    ea = a["y_pred"].to_numpy() - a["y_true"].to_numpy()
    eb = b["y_pred"].to_numpy() - b["y_true"].to_numpy()
    rmse_a = float(np.sqrt(np.mean(ea ** 2)))
    rmse_b = float(np.sqrt(np.mean(eb ** 2)))
    d_rmse = rmse_a - rmse_b
    w_stat, p_val = wilcoxon(ea ** 2, eb ** 2)
    boots = []
    for _ in range(n_boot):
        samp = rng.choice(years, size=len(years), replace=True)
        idx = np.concatenate([idx_by_yr[int(y)] for y in samp])
        boots.append(np.sqrt(np.mean(ea[idx] ** 2)) - np.sqrt(np.mean(eb[idx] ** 2)))
    lo_ci, hi_ci = np.percentile(boots, [2.5, 97.5])
    row = {
        "comparison": label,
        "model_a": ma,
        "model_b": mb,
        "n": int(len(a)),
        "n_year_blocks": int(len(years)),
        "years": years,
        "rmse_a_m": rmse_a,
        "rmse_b_m": rmse_b,
        "d_rmse_m": float(d_rmse),
        "ci_lo_m": float(lo_ci),
        "ci_hi_m": float(hi_ci),
        "wilcoxon_w": float(w_stat),
        "wilcoxon_p": float(p_val),
    }
    return row, int(len(a)), years


def compute_rolling_significance(
    oof_path: Path = OOF_ROLL_PATH,
    oof_loyo_path: Path = OOF_LOYO_PATH,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    oof_roll = pd.read_csv(oof_path)
    rng = np.random.default_rng(seed)

    rows = []
    n_roll = 0
    years: List[int] = []
    for label, ma, mb in COMPARISONS:
        row, n_roll, years = _eval_pair(oof_roll, label, ma, mb, rng, n_boot)
        rows.append(row)

    # Exploratory combined-model contrast (M2e -> M3c) across both LOYO and Rolling-Forward.
    # Not the pre-chosen primary model; p-values are uncorrected for multiple comparisons.
    expl_label, expl_a, expl_b = EXPLORATORY_COMPARISON
    expl_rows = []
    if oof_loyo_path.exists():
        oof_loyo = pd.read_csv(oof_loyo_path)
        loyo_row, _, _ = _eval_pair(oof_loyo, f"{expl_label} (LOYO)", expl_a, expl_b, np.random.default_rng(seed), n_boot)
        loyo_row["cv_scheme"] = "LOYO"
        expl_rows.append(loyo_row)
    roll_expl_row, _, _ = _eval_pair(oof_roll, f"{expl_label} (Rolling)", expl_a, expl_b, np.random.default_rng(seed), n_boot)
    roll_expl_row["cv_scheme"] = "Rolling"
    expl_rows.append(roll_expl_row)

    return {
        "n_rolling": int(n_roll),
        "n_year_blocks": int(len(years)),
        "years": years,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "note": (
            f"Only {len(years)} calendar-year blocks ({', '.join(str(y) for y in years)}) exist in "
            "Rolling-Forward CV; year-block bootstrap CIs are therefore low-power and indicative only."
        ),
        "exploratory_note": (
            "M2e -> M3c is an exploratory combined-model contrast (not the pre-chosen primary catchment-rain model); "
            "p-values are not corrected for multiple comparisons."
        ),
        "comparisons": rows,
        "exploratory_combined": expl_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Rolling-Forward & exploratory combined-model paired significance tests.")
    ap.add_argument("--oof", type=Path, default=OOF_ROLL_PATH, help="Path to oof_rolling_wing2_head.csv")
    ap.add_argument("--oof-loyo", type=Path, default=OOF_LOYO_PATH, help="Path to oof_loyo_wing2_head.csv")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    res = compute_rolling_significance(args.oof, args.oof_loyo)
    print(
        f"=== Rolling-Forward Significance Audit (n = {res['n_rolling']}, "
        f"{res['n_year_blocks']} calendar-year blocks: {res['years']}, "
        f"seed = {res['seed']}, B = {res['n_boot']}) ==="
    )
    print(f"NOTE: {res['note']}\n")
    print(f"{'Comparison':<22} {'RMSE_A':>8} {'RMSE_B':>8} {'dRMSE':>9} {'95% Year-Block CI':>22} {'W':>8} {'p-value':>9}")
    print("-" * 94)
    for r in res["comparisons"]:
        ci_str = f"[{r['ci_lo_m']:+.4f}, {r['ci_hi_m']:+.4f}]"
        print(
            f"{r['comparison']:<22} {r['rmse_a_m']:8.4f} {r['rmse_b_m']:8.4f} "
            f"{r['d_rmse_m']:+9.4f} {ci_str:>22} {r['wilcoxon_w']:8.1f} {r['wilcoxon_p']:9.4f}"
        )

    print(f"\n=== Exploratory Combined-Model Contrast: M2e -> M3c (seed = {res['seed']}, B = {res['n_boot']}) ===")
    print(f"NOTE: {res['exploratory_note']}\n")
    print(f"{'Comparison':<22} {'RMSE_A':>8} {'RMSE_B':>8} {'dRMSE':>9} {'95% Year-Block CI':>22} {'W':>8} {'p-value':>9}")
    print("-" * 94)
    for r in res["exploratory_combined"]:
        ci_str = f"[{r['ci_lo_m']:+.4f}, {r['ci_hi_m']:+.4f}]"
        print(
            f"{r['comparison']:<22} {r['rmse_a_m']:8.4f} {r['rmse_b_m']:8.4f} "
            f"{r['d_rmse_m']:+9.4f} {ci_str:>22} {r['wilcoxon_w']:8.1f} {r['wilcoxon_p']:9.4f}"
        )

    if args.json_out is not None:
        args.json_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

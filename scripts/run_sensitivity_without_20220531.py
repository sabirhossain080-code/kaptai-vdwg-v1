#!/usr/bin/env python3
"""
Rebuild sensitivity tables excluding ONLY the 2022-05-31 ICESat-2 ATL13 row.

Runs scripts/01_ingest_and_features.py, scripts/02_models_and_validation.py,
scripts/06_latency_and_persistence_audit.py, and scripts/07_retrain_operational_ablation.py
inside an isolated temporary scratch directory with identical code, features,
model settings, thresholds, and quality rules, changing ONLY data/raw/Test2_ICESat2_ATL13.csv
by dropping date == 2022-05-31.

Exports ONLY public, BPDB-free aggregate tables and the fitted model JSON into
results/sensitivity_without_20220531/ (zero raw BPDB stage values).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = ROOT.parent / "data" / "raw"
DEFAULT_OUT_DIR = ROOT / "results" / "sensitivity_without_20220531"
DROP_DATE = "2022-05-31"


def _run(cmd: List[str], cwd: Path, log_path: Path) -> None:
    proc = subprocess.run(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log_path.write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit={proc.returncode}): {' '.join(cmd)}\n{proc.stdout[-2000:]}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Rebuild sensitivity tables without the 2022-05-31 ATL13 observation.")
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="Directory containing raw inputs (including Test2_ICESat2_ATL13.csv).")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for public sensitivity tables.")
    ap.add_argument("--openmeteo-cache-dir", type=Path, default=None, help="Optional cached Open-Meteo JSON directory for script 07.")
    ap.add_argument("--skip-openmeteo", action="store_true", help="Run script 07 without --fetch-openmeteo.")
    ap.add_argument("--log-dir", type=Path, default=None, help="Optional directory outside repo to store full step logs.")
    args = ap.parse_args()

    raw_dir = args.raw_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    if not (raw_dir / "Test2_ICESat2_ATL13.csv").is_file():
        raise FileNotFoundError(f"Missing {raw_dir / 'Test2_ICESat2_ATL13.csv'}")

    with tempfile.TemporaryDirectory(prefix="kaptai_sens_no_20220531_") as tmp_str:
        scratch = Path(tmp_str)
        for sub in ("scripts", "configs", "app"):
            shutil.copytree(ROOT / sub, scratch / sub)
        shutil.copytree(raw_dir, scratch / "data" / "raw")
        (scratch / "data" / "processed").mkdir(parents=True, exist_ok=True)
        (scratch / "results").mkdir(parents=True, exist_ok=True)

        # Remove ONLY 2022-05-31 from scratch copy of Test2_ICESat2_ATL13.csv
        atl_path = scratch / "data" / "raw" / "Test2_ICESat2_ATL13.csv"
        atl_path.chmod(0o644)
        df = pd.read_csv(atl_path)
        n_before = len(df)
        df_filtered = df[df["date"].astype(str).str.slice(0, 10) != DROP_DATE].copy()
        if len(df_filtered) != n_before - 1:
            raise ValueError(f"Expected removing {DROP_DATE} to drop exactly 1 row ({n_before} -> {n_before - 1}), got {len(df_filtered)}.")
        df_filtered.to_csv(atl_path, index=False)
        print(f"Prepared scratch ATL13 CSV: {n_before} -> {len(df_filtered)} rows (removed only {DROP_DATE}).")

        log_dir = args.log_dir.expanduser().resolve() if args.log_dir else (scratch / "logs")
        log_dir.mkdir(parents=True, exist_ok=True)

        _run([sys.executable, "scripts/01_ingest_and_features.py"], scratch, log_dir / "sens_01.log")
        _run([sys.executable, "scripts/02_models_and_validation.py"], scratch, log_dir / "sens_02.log")
        _run([sys.executable, "scripts/06_latency_and_persistence_audit.py", "--export-csv-dir", "results"], scratch, log_dir / "sens_06.log")

        cmd07 = [
            sys.executable,
            "scripts/07_retrain_operational_ablation.py",
            "--daily-csv",
            "data/processed/private_bpdb_daily_features.csv",
            "--obs-csv",
            "data/processed/private_bpdb_overpass_targets.csv",
            "--out-dir",
            "results/retrain_v1_6",
        ]
        if not args.skip_openmeteo:
            cmd07.append("--fetch-openmeteo")
            if args.openmeteo_cache_dir is not None:
                cmd07.extend(["--openmeteo-cache-dir", str(args.openmeteo_cache_dir.expanduser().resolve())])
        _run(cmd07, scratch, log_dir / "sens_07.log")

        # Export ONLY public, BPDB-free summary tables & model JSON
        out_dir.mkdir(parents=True, exist_ok=True)
        for p in sorted((scratch / "results").glob("table_*.csv")):
            shutil.copy2(p, out_dir / p.name)
        for p in (
            scratch / "results" / "retrain_v1_6" / "retrain_v1_6_tables.csv",
            scratch / "results" / "retrain_v1_6" / "retrain_v1_6_summary.json",
            scratch / "results" / "trained_operational_model.json",
        ):
            if p.is_file():
                shutil.copy2(p, out_dir / p.name)

    # Print hyperparameter comparison (with vs without 2022-05-31)
    main_mod_path = ROOT / "results" / "trained_operational_model.json"
    sens_mod_path = out_dir / "trained_operational_model.json"
    if main_mod_path.is_file() and sens_mod_path.is_file():
        m_main = json.loads(main_mod_path.read_text(encoding="utf-8"))
        m_sens = json.loads(sens_mod_path.read_text(encoding="utf-8"))
        print("\n=== Hyperparameters With vs. Without 2022-05-31 ===")
        for key in ("catchment_ens_30d", "combined_30d"):
            a = m_main["head_models"][key]
            b = m_sens["head_models"][key]
            print(
                f"  {key:20s} | WITH 2022-05-31 (n={a['n_train']}): alpha={a['alpha']}, tau_b={a['kalman_tau_b_days']} d "
                f"| WITHOUT 2022-05-31 (n={b['n_train']}): alpha={b['alpha']}, tau_b={b['kalman_tau_b_days']} d"
            )

    exported = sorted(p.name for p in out_dir.iterdir() if p.is_file())
    print(f"\nExported {len(exported)} public sensitivity files to {out_dir}:")
    for name in exported:
        print(f"  - {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

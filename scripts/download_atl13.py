#!/usr/bin/env python3
r"""
Download ICESat-2 ATL13 v007 HDF5 granules for Kaptai Lake using the exact
spatial and temporal search parameters from Paper 1's v12_0 notebook (Cell 8):
  notebooks/Kaptai_Deciding_Tests_1_and_2_Longitudinal_Profile_and_ICESat2_v12_0.ipynb

Authentication uses earthaccess.login(strategy="interactive") and stores no
credentials on disk. Downloaded .h5 files are always saved OUTSIDE the git
repository (default: ../atl13_v007_h5 relative to the repo root).

Usage:
  python3 scripts/download_atl13.py --dates-from data/raw/Test2_ICESat2_ATL13.csv
  python3 scripts/download_atl13.py --out-dir /path/outside/repo/atl13_v007_h5

Needs: pip install earthaccess
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Optional, Set

import earthaccess

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT.parent / "atl13_v007_h5"

# Exact search parameters from Kaptai_Deciding_Tests_1_and_2_Longitudinal_Profile_and_ICESat2_v12_0.ipynb (Cell 8)
SHORT_NAME = "ATL13"
VERSION = "007"
KAPTAI_BBOX = (92.04, 22.48, 92.32, 23.08)  # (lon_min, lat_min, lon_max, lat_max)
TEMPORAL = ("2020-01-01", "2026-10-31")
GRANULE_DATE_RE = re.compile(r"ATL13_(\d{8})\d{6}_")


def _is_inside_repo(target: Path) -> bool:
    resolved_target = target.resolve()
    resolved_repo = REPO_ROOT.resolve()
    return resolved_target == resolved_repo or resolved_repo in resolved_target.parents


def _load_target_dates(csv_path: Path) -> Set[str]:
    dates: Set[str] = set()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "date" not in reader.fieldnames:
            raise ValueError(f"{csv_path} must have a 'date' column.")
        for row in reader:
            val = (row.get("date") or "").strip()[:10]
            if val:
                dates.add(val)
    return dates


def _granule_date(granule: object) -> Optional[str]:
    candidates = []
    if isinstance(granule, dict):
        umm = granule.get("umm")
        if isinstance(umm, dict) and umm.get("GranuleUR"):
            candidates.append(str(umm["GranuleUR"]))
    if hasattr(granule, "data_links"):
        try:
            candidates.extend(str(u) for u in granule.data_links())
        except Exception:
            pass
    candidates.append(str(granule))
    for text in candidates:
        m = GRANULE_DATE_RE.search(text)
        if m:
            ymd = m.group(1)
            return f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Interactively download ICESat-2 ATL13 v007 granules for Kaptai Lake outside the repository."
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Destination directory outside the repository (default: {DEFAULT_OUT_DIR}).",
    )
    ap.add_argument(
        "--dates-from",
        type=Path,
        default=None,
        help="Optional CSV with a 'date' column (e.g. Test2_ICESat2_ATL13.csv) to download only matching dates.",
    )
    args = ap.parse_args()

    out_dir = args.out_dir.expanduser().resolve()
    if _is_inside_repo(out_dir):
        print(
            f"ERROR: --out-dir ({out_dir}) is inside the repository ({REPO_ROOT}). "
            "Choose a folder outside the repository.",
            file=sys.stderr,
        )
        return 2

    target_dates: Optional[Set[str]] = None
    if args.dates_from is not None:
        target_dates = _load_target_dates(args.dates_from.expanduser().resolve())
        print(f"Loaded {len(target_dates)} unique target dates from {args.dates_from}.")

    out_dir.mkdir(parents=True, exist_ok=True)

    auth = earthaccess.login(strategy="interactive")
    if not auth or not auth.authenticated:
        print("ERROR: Earthdata interactive login did not succeed.", file=sys.stderr)
        return 1

    results = earthaccess.search_data(
        short_name=SHORT_NAME,
        version=VERSION,
        bounding_box=KAPTAI_BBOX,
        temporal=TEMPORAL,
    )
    print(f"Found {len(results)} {SHORT_NAME} v{VERSION} granules for {KAPTAI_BBOX} ({TEMPORAL[0]} to {TEMPORAL[1]}).")

    if target_dates is not None:
        results = [g for g in results if _granule_date(g) in target_dates]
        print(f"Filtered to {len(results)} granules matching dates in {args.dates_from}.")

    if not results:
        return 0

    downloaded = earthaccess.download(results, str(out_dir))
    h5_files = sorted(p for p in out_dir.glob("*.h5") if p.is_file())
    total_mb = sum(p.stat().st_size for p in h5_files) / (1024 * 1024)
    print(f"Downloaded {len(downloaded)} items; {len(h5_files)} .h5 files in {out_dir} ({total_mb:.2f} MB).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

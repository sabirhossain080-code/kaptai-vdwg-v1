#!/usr/bin/env python3
r"""
Reproduce ICESat-2 ATL13 v007 Wing 2 minus Wing 1 observations from local HDF5 granules
using the SWOT PLD polygon-masked workflow documented in Paper 1's companion notebook:
  notebooks/Kaptai_Deciding_Tests_1_and_2_Longitudinal_Profile_and_ICESat2_v12_0.ipynb
  (Cells 3, 8, and 9; Zenodo companion archive 10.5281/zenodo.25653008).

Reconciliation with the companion paper's archived ATL13 table:
  - Companion paper (Paper 1): used latitude/longitude limits inside KAPTAI_BBOX
    (Wing 1: lat < 22.73 N; Wing 2: lat > 22.76 N, lon > 92.15 E), with no MAD filter,
    yielding 28 robust passes (>=10 segments per wing) and an April-June step of +0.579 m.
  - This paper (Paper 2, this script): uses the exact SWOT PLD lake polygons
    (Wing 1: 4510009103; Wing 2: 4510007803) to match the SWOT wing definitions, plus a
    per-granule, per-zone MAD filter, yielding 24 robust passes and a step of +0.651 m.
  - The spatial boundary explains essentially all of the difference; applying the
    companion latitude/longitude limits without MAD filtering to the same 46 HDF5 files
    reproduces all 28 companion passes (matching both values and segment counts).
  - Granule scope: 98 ATL13 v007 granules were found in NASA CMR over 2020-01-01 to
    2026-10-31; the 46 granules with points inside the companion limits were re-extracted
    here. The other 52 granules were not screened with the polygons. Because the companion
    limits cover 99.6% of the Wing 2 polygon, a missed dual-wing pass is unlikely.

Every parameter below is taken verbatim from v12_0.ipynb (Cells 3, 8, and 9):
  1. Product & version (Cell 8): short_name="ATL13", version="007"
  2. Temporal window (Cell 8): 2020-01-01 to 2026-10-31
  3. Bounding box (Cell 8): KAPTAI_BBOX = (92.04, 22.48, 92.32, 23.08) [lon_min, lat_min, lon_max, lat_max]
  4. Beams (Cell 8): ['gt1l', 'gt1r', 'gt2l', 'gt2r', 'gt3l', 'gt3r']
  5. HDF5 fields (Cell 8): segment_lat, segment_lon, ht_ortho (EGM2008 orthometric height), optional stdev_water_surf
  6. Physical height + bbox filter (Cell 8):
       (lon >= 92.04) & (lon <= 92.32) & (lat >= 22.48) & (lat <= 23.08)
       & np.isfinite(ht) & (ht > 15.0) & (ht < 45.0)
  7. Polygons (Cells 3 & 8): Wing 1 (lake_id='4510009103'), Wing 2 (lake_id='4510007803'),
       Constriction (lake_id='4510008023'), tested via point.within(polygon) in EPSG:4326.
  8. Per-granule, per-zone MAD outlier filter (Cell 8):
       med0 = median(ht_ortho)
       mad0 = median(|ht_ortho - med0|)
       keep |ht_ortho - med0| <= max(1.0, 3.0 * 1.4826 * mad0)
  9. Minimum segments per zone per granule (Cell 8): len(zg_qc) >= 3
 10. Drawdown flag (Cell 8): is_dd = month in (4, 5, 6)
 11. Date extraction regex (Cell 8): r'ATL13_(\d{8})\d{6}_'
 12. Same-day Wing 2 minus Wing 1 pivot (Cell 9):
       median across granules per (date, zone), then W2_minus_W1 = W2 - W1.

This script NEVER downloads data and NEVER modifies the reference Test2_ICESat2_ATL13.csv.
Run against a local directory of ATL13 v007 .h5 files:
  python3 scripts/reproduce_atl13_wing_diff.py \
      --atl13-dir /path/to/atl13_h5_folder \
      --polygons /path/to/LakeSP_057_161.shp \
      --out-csv /tmp/Test2_ICESat2_ATL13_reproduced.csv \
      --compare-csv /path/to/Test2_ICESat2_ATL13.csv
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Exact constants from Kaptai_Deciding_Tests_1_and_2_Longitudinal_Profile_and_ICESat2_v12_0.ipynb (Cell 8)
KAPTAI_BBOX = (92.04, 22.48, 92.32, 23.08)  # (lon_min, lat_min, lon_max, lat_max)
BEAMS = ["gt1l", "gt1r", "gt2l", "gt2r", "gt3l", "gt3r"]
HT_MIN_M = 15.0
HT_MAX_M = 45.0
MAD_SCALE = 1.4826
MAD_MULT = 3.0
MAD_FLOOR_M = 1.0
MIN_SEGMENTS_CELL8 = 3
DRAWDOWN_MONTHS = (4, 5, 6)
GRANULE_DATE_RE = re.compile(r"ATL13_(\d{8})\d{6}_")
LAKE_IDS = {
    "Wing1": "4510009103",
    "Wing2": "4510007803",
    "Constriction": "4510008023",
}


def load_zone_polygons_wgs84(poly_path: Path) -> Dict[str, object]:
    """Load Wing1, Wing2, and optional Constriction polygons in EPSG:4326 (Cells 3 & 8)."""
    if poly_path.suffix.lower() == ".json":
        import shapely
        from pyproj import Transformer
        from shapely.ops import transform

        raw = json.loads(poly_path.read_text(encoding="utf-8"))
        tr = Transformer.from_crs(raw.get("crs", "EPSG:32646"), "EPSG:4326", always_xy=True)
        w1 = transform(tr.transform, shapely.from_wkb(raw["wing1"]))
        w2 = transform(tr.transform, shapely.from_wkb(raw["wing2"]))
        out = {"Wing1": w1, "Wing2": w2}
        if "constriction" in raw:
            out["Constriction"] = transform(tr.transform, shapely.from_wkb(raw["constriction"]))
        return out

    import geopandas as gpd
    from shapely.geometry import box

    gdf_raw = gpd.read_file(poly_path)
    if gdf_raw.crs is None:
        gdf_raw = gdf_raw.set_crs(epsg=4326)
    gdf_utm = gdf_raw.to_crs(epsg=32646)
    id_col = [c for c in gdf_utm.columns if "lake_id" in c.lower()][0]

    w1_utm = gdf_utm[gdf_utm[id_col].astype(str) == LAKE_IDS["Wing1"]].geometry.unary_union
    w2_utm = gdf_utm[gdf_utm[id_col].astype(str) == LAKE_IDS["Wing2"]].geometry.unary_union
    conn_sub = gdf_utm[gdf_utm[id_col].astype(str) == LAKE_IDS["Constriction"]]
    if len(conn_sub) > 0:
        conn_utm = conn_sub.geometry.unary_union
    else:
        conn_utm = gpd.GeoSeries([box(92.235, 22.715, 92.275, 22.770)], crs="EPSG:4326").to_crs(epsg=32646).iloc[0]

    return {
        "Wing1": gpd.GeoSeries([w1_utm], crs="EPSG:32646").to_crs(epsg=4326).iloc[0],
        "Wing2": gpd.GeoSeries([w2_utm], crs="EPSG:32646").to_crs(epsg=4326).iloc[0],
        "Constriction": gpd.GeoSeries([conn_utm], crs="EPSG:32646").to_crs(epsg=4326).iloc[0],
    }


def extract_atl13_zone_medians(atl13_dir: Path, zones_wgs84: Dict[str, object]) -> pd.DataFrame:
    """Extract per-granule, per-zone ATL13 medians following v12_0 Cell 8 verbatim."""
    import h5py
    import shapely

    files = sorted(p for p in atl13_dir.rglob("*.h5") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No .h5 ATL13 files found under {atl13_dir}")

    w1_wgs = zones_wgs84["Wing1"]
    w2_wgs = zones_wgs84["Wing2"]
    conn_wgs = zones_wgs84.get("Constriction")
    lon_min, lat_min, lon_max, lat_max = KAPTAI_BBOX

    atl_rows: List[dict] = []
    for fp in files:
        bn = fp.name
        m = GRANULE_DATE_RE.search(bn)
        if not m:
            continue
        dt_str = f"{m.group(1)[:4]}-{m.group(1)[4:6]}-{m.group(1)[6:8]}"
        month = int(dt_str[5:7])
        pts_list: List[Tuple[float, float, float, float, str]] = []

        with h5py.File(fp, "r") as h5:
            for beam in BEAMS:
                if beam not in h5:
                    continue
                g = h5[beam]
                if "ht_ortho" not in g or "segment_lat" not in g or "segment_lon" not in g:
                    continue
                lat = g["segment_lat"][:]
                lon = g["segment_lon"][:]
                ht = g["ht_ortho"][:]
                sd = g["stdev_water_surf"][:] if "stdev_water_surf" in g else np.full_like(ht, np.nan)
                mask = (
                    (lon >= lon_min)
                    & (lon <= lon_max)
                    & (lat >= lat_min)
                    & (lat <= lat_max)
                    & np.isfinite(ht)
                    & (ht > HT_MIN_M)
                    & (ht < HT_MAX_M)
                )
                if not np.any(mask):
                    continue
                for la, lo, h, s in zip(lat[mask], lon[mask], ht[mask], sd[mask]):
                    pts_list.append((float(lo), float(la), float(h), float(s), beam))

        if not pts_list:
            continue

        dfa = pd.DataFrame(pts_list, columns=["lon", "lat", "ht_ortho", "stdev", "beam"])
        pts = shapely.points(dfa["lon"].to_numpy(), dfa["lat"].to_numpy())
        in_w1 = shapely.within(pts, w1_wgs)
        in_w2 = shapely.within(pts, w2_wgs)
        in_conn = shapely.within(pts, conn_wgs) if conn_wgs is not None else np.zeros(len(dfa), dtype=bool)
        dfa["zone"] = np.where(in_w1, "Wing1", np.where(in_w2, "Wing2", np.where(in_conn, "Constriction", "Outside")))
        dfa = dfa[dfa["zone"] != "Outside"]
        if len(dfa) == 0:
            continue

        for z, zg in dfa.groupby("zone"):
            med0 = float(zg["ht_ortho"].median())
            mad0 = float(np.median(np.abs(zg["ht_ortho"] - med0)))
            zg_qc = zg[np.abs(zg["ht_ortho"] - med0) <= max(MAD_FLOOR_M, MAD_MULT * MAD_SCALE * mad0)]
            if len(zg_qc) < MIN_SEGMENTS_CELL8:
                continue
            atl_rows.append(
                {
                    "date": dt_str,
                    "month": month,
                    "is_dd": month in DRAWDOWN_MONTHS,
                    "is_swot_era": dt_str >= "2023-09-01",
                    "zone": z,
                    "n_seg": int(len(zg_qc)),
                    "atl13_wse_med": float(zg_qc["ht_ortho"].median()),
                    "atl13_wse_iqr": float(zg_qc["ht_ortho"].quantile(0.75) - zg_qc["ht_ortho"].quantile(0.25)),
                    "atl13_stdev_med": float(zg_qc["stdev"].median()),
                    "granule": bn,
                }
            )

    return pd.DataFrame(atl_rows).sort_values(["date", "zone"]).reset_index(drop=True)


def build_wide_table(df_long: pd.DataFrame) -> pd.DataFrame:
    """Pivot Cell 8 zone medians into wide format matching Test2_ICESat2_ATL13.csv columns."""
    if df_long.empty:
        return pd.DataFrame(columns=["date", "is_dd", "W1", "n1", "W2", "n2", "W2_minus_W1", "granule_ids"])

    rows = []
    for dt_str, g in df_long.groupby("date"):
        g1 = g[g["zone"] == "Wing1"]
        g2 = g[g["zone"] == "Wing2"]
        if g1.empty and g2.empty:
            continue
        w1 = float(g1["atl13_wse_med"].median()) if not g1.empty else np.nan
        w2 = float(g2["atl13_wse_med"].median()) if not g2.empty else np.nan
        n1 = int(g1["n_seg"].sum()) if not g1.empty else 0
        n2 = int(g2["n_seg"].sum()) if not g2.empty else 0
        diff = float(w2 - w1) if (np.isfinite(w1) and np.isfinite(w2)) else np.nan
        grans = ";".join(sorted(set(g["granule"].astype(str))))
        month = int(dt_str[5:7])
        rows.append(
            {
                "date": dt_str,
                "is_dd": month in DRAWDOWN_MONTHS,
                "W1": w1,
                "n1": n1,
                "W2": w2,
                "n2": n2,
                "W2_minus_W1": diff,
                "granule_ids": grans,
            }
        )
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def _print_comparison_section(title: str, dates: List[str], o_map: pd.DataFrame, r_map: pd.DataFrame) -> Tuple[int, List[float]]:
    print(f"\n=== {title} (n={len(dates)}) ===")
    print(
        f"{'date':10s}  {'status':12s}  {'orig_n1/n2':10s}  {'rep_n1/n2':10s}  "
        f"{'orig_dW(m)':10s}  {'rep_dW(m)':10s}  {'err_dW(m)':10s}"
    )
    diffs: List[float] = []
    n_diff_rows = 0
    for d in dates:
        in_o = d in o_map.index
        in_r = d in r_map.index
        if in_o and not in_r:
            ro = o_map.loc[d]
            odw = f"{ro['W2_minus_W1']:10.5f}" if pd.notna(ro["W2_minus_W1"]) else f"{'NA':>10s}"
            print(f"{d:10s}  {'ONLY_ORIG':12s}  {int(ro['n1']):4d}/{int(ro['n2']):<5d}  {'---':10s}  {odw}  {'---':>10s}  {'---':>10s}")
            n_diff_rows += 1
            continue
        if in_r and not in_o:
            rr = r_map.loc[d]
            rdw = f"{rr['W2_minus_W1']:10.5f}" if pd.notna(rr["W2_minus_W1"]) else f"{'NA':>10s}"
            print(f"{d:10s}  {'ONLY_REPRO':12s}  {'---':10s}  {int(rr['n1']):4d}/{int(rr['n2']):<5d}  {'---':>10s}  {rdw}  {'---':>10s}")
            n_diff_rows += 1
            continue

        ro, rr = o_map.loc[d], r_map.loc[d]
        on1, on2 = int(ro["n1"]), int(ro["n2"])
        rn1, rn2 = int(rr["n1"]), int(rr["n2"])
        odw_v = float(ro["W2_minus_W1"]) if pd.notna(ro["W2_minus_W1"]) else np.nan
        rdw_v = float(rr["W2_minus_W1"]) if pd.notna(rr["W2_minus_W1"]) else np.nan
        odw_s = f"{odw_v:10.5f}" if np.isfinite(odw_v) else f"{'NA':>10s}"
        rdw_s = f"{rdw_v:10.5f}" if np.isfinite(rdw_v) else f"{'NA':>10s}"
        if np.isfinite(odw_v) and np.isfinite(rdw_v):
            err = rdw_v - odw_v
            diffs.append(abs(err))
            err_s = f"{err:+10.5f}"
            same = (on1 == rn1) and (on2 == rn2) and (abs(err) < 1e-5)
        else:
            err_s = f"{'NA':>10s}"
            same = (on1 == rn1) and (on2 == rn2) and (np.isnan(odw_v) and np.isnan(rdw_v))
        status = "MATCH" if same else "DIFF"
        if not same:
            n_diff_rows += 1
        print(f"{d:10s}  {status:12s}  {on1:4d}/{on2:<5d}  {rn1:4d}/{rn2:<5d}  {odw_s}  {rdw_s}  {err_s}")

    if diffs:
        print(
            f"Summary [{title}]: dates={len(dates)} | rows_with_diff={n_diff_rows} | "
            f"paired_dW={len(diffs)} | Mean |err|={np.mean(diffs):.5f} m | Max |err|={np.max(diffs):.5f} m"
        )
    else:
        print(f"Summary [{title}]: dates={len(dates)} | rows_with_diff={n_diff_rows} | paired_dW=0")
    return n_diff_rows, diffs


def compare_date_by_date(repro_df: pd.DataFrame, orig_csv: Path) -> None:
    """Compare reproduced wide CSV date-by-date against the original Test2_ICESat2_ATL13.csv."""
    orig = pd.read_csv(orig_csv)
    orig["date"] = orig["date"].astype(str).str.slice(0, 10)
    repro = repro_df.copy()
    repro["date"] = repro["date"].astype(str).str.slice(0, 10)

    o_map = orig.set_index("date")
    r_map = repro.set_index("date")

    n_min_orig = orig[["n1", "n2"]].min(axis=1)
    dates_ge10 = sorted(orig.loc[n_min_orig >= 10, "date"].tolist())
    dates_lt10 = sorted(orig.loc[n_min_orig < 10, "date"].tolist())
    dates_only_repro = sorted(set(repro["date"]) - set(orig["date"]))

    d1, errs1 = _print_comparison_section("Original CSV dates with >= 10 segments per wing", dates_ge10, o_map, r_map)
    d2, errs2 = _print_comparison_section("Other original CSV dates (< 10 segments in at least one wing)", dates_lt10, o_map, r_map)
    d3 = 0
    if dates_only_repro:
        d3, _ = _print_comparison_section("Additional dates only in reproduced output", dates_only_repro, o_map, r_map)

    all_diffs = errs1 + errs2
    total_dates = len(dates_ge10) + len(dates_lt10) + len(dates_only_repro)
    print(f"\nOverall total dates compared: {total_dates} | Rows with any difference: {d1 + d2 + d3}")
    if all_diffs:
        print(f"Overall paired W2_minus_W1 dates: {len(all_diffs)} | Mean |err|: {np.mean(all_diffs):.5f} m | Max |err|: {np.max(all_diffs):.5f} m")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Reproduce ICESat-2 ATL13 Wing 2 minus Wing 1 from local .h5 files using exact v12_0 notebook settings."
    )
    ap.add_argument("--atl13-dir", required=True, type=Path, help="Local directory containing ATL13 v007 .h5 files.")
    ap.add_argument(
        "--polygons",
        required=True,
        type=Path,
        help="Polygon file (LakeSP_057_161.shp, Kaptai_Wings_GEE.geojson, or scripts/kaptai_wings_utm46.json).",
    )
    ap.add_argument("--out-csv", required=True, type=Path, help="Output path for newly generated CSV (never overwrites --compare-csv).")
    ap.add_argument("--compare-csv", type=Path, default=None, help="Optional original Test2_ICESat2_ATL13.csv for date-by-date comparison.")
    args = ap.parse_args()

    if args.compare_csv is not None and args.out_csv.resolve() == args.compare_csv.resolve():
        print("ERROR: --out-csv must be a new file and must not overwrite --compare-csv.", file=sys.stderr)
        return 2

    zones = load_zone_polygons_wgs84(args.polygons)
    df_long = extract_atl13_zone_medians(args.atl13_dir, zones)
    df_wide = build_wide_table(df_long)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_wide.to_csv(args.out_csv, index=False)
    print(f"Wrote {len(df_wide)} dates to {args.out_csv}")

    if args.compare_csv is not None:
        compare_date_by_date(df_wide, args.compare_csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())

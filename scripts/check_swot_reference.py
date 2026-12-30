#!/usr/bin/env python3
"""
Verify local SWOT 100 m raster NetCDF files (pass 161, tiles 097F and 098F)
against the 47 reference Wing 2 minus Wing 1 observations in swot_reference_47.csv.

Offline verification only: reads local .nc files, applies the exact pixel-level
quality filter from notebooks/Kaptai SWOT Raster.ipynb (Cell 1), and compares
each date against scripts/swot_reference_47.csv. Performs no network access,
authentication, or database writes.

Usage:
  python3 scripts/check_swot_reference.py /path/to/swot_nc_folder

Needs: pip install numpy netCDF4 shapely
"""
import argparse
import csv
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_QUAL = 1            # SWOT flag: 0 good, 1 suspect, 2 degraded, 3 bad
CLIP_M = 0.5            # smallest outlier limit, see quality_filter
LEVEL_M = (15.0, 45.0)  # plausible lake level, m EGM2008
WATER_CLASSES = (3, 4)  # water near land, open water
MIN_PIXELS = 30         # valid pixels needed in each wing
NAME = re.compile(
    r"SWOT_L2_HR_Raster_100m_UTM46Q_N_x_x_x_(\d{3})_(161)_(097F|098F)_"
    r"(\d{8})T\d{6}_\d{8}T\d{6}_(PGD0|PID0)_(\d{2})"
)


def group_passes(items):
    """items: (file name, location). Returns {date: {tile: location}} using, for each tile,
    PID0 before PGD0 and then the highest product counter."""
    best = {}
    for name, loc in items:
        m = NAME.search(name)
        if m:
            _, _, tile, day, crid, counter = m.groups()
            key = (f"{day[:4]}-{day[4:6]}-{day[6:]}", tile)
            rank = (crid, int(counter))
            if key not in best or rank > best[key][0]:
                best[key] = (rank, loc)
    out = {}
    for (day, tile), (_, loc) in best.items():
        out.setdefault(day, {})[tile] = loc
    return out


def load_wings():
    import shapely

    with open(os.path.join(HERE, "kaptai_wings_utm46.json"), encoding="utf-8") as f:
        d = json.load(f)
    wings = [shapely.from_wkb(d[k]) for k in ("wing1", "wing2")]
    for w in wings:
        shapely.prepare(w)
    return wings


def quality_filter(z):
    """Keep pixels within 0.5 m or 3.5 scaled MAD of the wing median, whichever is larger."""
    if len(z) < 10:
        return z
    dev = np.abs(z - np.median(z))
    mad = 1.4826 * np.median(dev)
    return z[dev <= max(3.5 * mad, CLIP_M)] if mad > 0 else z


def wing_difference(paths, wings):
    """Wing 2 minus Wing 1 median water level. Same steps as the original Colab notebook
    'Kaptai SWOT Raster' (Cell 1): merge the tiles keeping the better-quality pixel where they
    overlap, keep plausible levels, wse_qual <= 1 and water classes 3 and 4, then quality_filter."""
    import netCDF4
    from shapely import contains_xy

    bounds = np.array([w.bounds for w in wings])
    x0, y0 = bounds[:, :2].min(axis=0)
    x1, y1 = bounds[:, 2:].max(axis=0)
    parts = []
    for path in paths:
        with netCDF4.Dataset(path) as ds:
            x, y = np.asarray(ds["x"][:], float), np.asarray(ds["y"][:], float)
            ix = np.where((x >= x0) & (x <= x1))[0]
            iy = np.where((y >= y0) & (y <= y1))[0]
            if not len(ix) or not len(iy):
                continue
            window = (slice(iy[0], iy[-1] + 1), slice(ix[0], ix[-1] + 1))
            wse = np.ma.filled(ds["wse"][window].astype(float), np.nan)
            qual = np.ma.filled(ds["wse_qual"][window].astype(int), 99)
            cls = (
                np.ma.filled(ds["classification"][window].astype(int), 0)
                if "classification" in ds.variables
                else np.full(wse.shape, WATER_CLASSES[0])
            )
        xx, yy = np.meshgrid(x[ix], y[iy])
        parts.append(np.column_stack([a.ravel() for a in (xx, yy, wse, qual, cls)]))
    if not parts:
        return None, [0, 0]
    px = np.vstack(parts)
    px = px[np.argsort(px[:, 3], kind="stable")]
    px = px[np.unique(np.round(px[:, :2]), axis=0, return_index=True)[1]]
    z = px[:, 2]
    px = px[
        np.isfinite(z)
        & (z >= LEVEL_M[0])
        & (z <= LEVEL_M[1])
        & (px[:, 3] <= MAX_QUAL)
        & np.isin(px[:, 4], WATER_CLASSES)
    ]
    vals = [quality_filter(px[contains_xy(w, px[:, 0], px[:, 1]), 2]) for w in wings]
    n = [len(v) for v in vals]
    if min(n) < MIN_PIXELS:
        return None, n
    return float(np.median(vals[1]) - np.median(vals[0])), n


def check(folder):
    with open(os.path.join(HERE, "swot_reference_47.csv"), encoding="utf-8") as f:
        ref = {r["date"]: float(r["w2_minus_w1_m"]) for r in csv.DictReader(f)}
    files = [(n, os.path.join(folder, n)) for n in sorted(os.listdir(folder)) if n.endswith(".nc")]
    wings, errs = load_wings(), []
    print("date        original   program    error     pixels W1/W2   tiles")
    for day, tiles in sorted(group_passes(files).items()):
        if day not in ref:
            continue
        diff, n = wing_difference([tiles[t] for t in sorted(tiles)], wings)
        if diff is None:
            print(day, "too few valid pixels", n)
            continue
        errs.append(diff - ref[day])
        print(
            f"{day}  {ref[day]:8.5f}  {diff:8.5f}  {errs[-1]:+.5f}   "
            f"{n[0]}/{n[1]}    {'+'.join(sorted(tiles))}"
        )
    if errs:
        print(
            f"\nDates compared: {len(errs)}. "
            f"Mean error {np.mean(np.abs(errs)):.5f} m, largest {np.max(np.abs(errs)):.5f} m"
        )
        return 0
    print("No matching SWOT files found in", folder)
    return 1


def main():
    ap = argparse.ArgumentParser(
        description="Filter local SWOT 100 m NetCDF files and compare against the 47 reference values."
    )
    ap.add_argument("folder", help="Local directory containing SWOT_L2_HR_Raster_100m_UTM46Q .nc files.")
    args = ap.parse_args()
    return check(args.folder)


if __name__ == "__main__":
    sys.exit(main())

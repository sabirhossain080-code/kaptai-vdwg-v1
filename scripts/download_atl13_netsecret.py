#!/usr/bin/env python3
r"""
Download ICESat-2 ATL13 v007 HDF5 granules for the 46 dates in Test2_ICESat2_ATL13.csv
using the public NASA CMR granule search and requests with Bearer authentication
strictly restricted to data.nsidc.earthdatacloud.nasa.gov.

Uses the exact spatial and temporal search parameters from Paper 1's v12_0 notebook (Cell 8):
  short_name="ATL13", version="007",
  bounding_box=(92.04, 22.48, 92.32, 23.08),
  temporal=("2020-01-01", "2026-10-31")

Reads EARTHDATA_TOKEN from the environment (never printed, logged, or stored) and sends
"Authorization: Bearer <token>" ONLY to https://data.nsidc.earthdatacloud.nasa.gov.
All redirects to other hosts are followed without any Authorization header.
Files are always saved outside the repository (default: ../atl13_v007_h5 relative to the repo root).
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from pathlib import Path
from typing import List, Optional, Set, Tuple
from urllib.parse import urljoin, urlparse

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT.parent / "atl13_v007_h5"
DEFAULT_DATES_CSV = REPO_ROOT / "data/raw/Test2_ICESat2_ATL13.csv"

CMR_URL = "https://cmr.earthdata.nasa.gov/search/granules.json"
AUTH_HOST = "data.nsidc.earthdatacloud.nasa.gov"
SHORT_NAME = "ATL13"
VERSION = "007"
BBOX_STR = "92.04,22.48,92.32,23.08"
TEMPORAL_STR = "2020-01-01T00:00:00Z,2026-10-31T23:59:59Z"
GRANULE_DATE_RE = re.compile(r"ATL13_(\d{8})\d{6}_")
HDF5_MAGIC = b"\x89HDF"
REDIRECT_CODES = {301, 302, 303, 307, 308}


def _is_inside_repo(target: Path) -> bool:
    resolved_target = target.resolve()
    resolved_repo = REPO_ROOT.resolve()
    return resolved_target == resolved_repo or resolved_repo in resolved_target.parents


def load_target_dates(csv_path: Path) -> Set[str]:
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


def search_cmr_granules(target_dates: Set[str]) -> List[Tuple[str, str, str]]:
    """Return sorted (date, filename, https_url) tuples for matching ATL13 v007 granules."""
    entries = []
    page_num = 1
    while True:
        params = {
            "short_name": SHORT_NAME,
            "version": VERSION,
            "bounding_box": BBOX_STR,
            "temporal": TEMPORAL_STR,
            "page_size": 2000,
            "page_num": page_num,
        }
        resp = requests.get(CMR_URL, params=params, timeout=60)
        if resp.status_code != 200:
            raise RuntimeError(f"CMR search failed with HTTP {resp.status_code}")
        batch = resp.json().get("feed", {}).get("entry", [])
        entries.extend(batch)
        if len(batch) < 2000:
            break
        page_num += 1

    matched: List[Tuple[str, str, str]] = []
    for entry in entries:
        title = str(entry.get("title", ""))
        m = GRANULE_DATE_RE.search(title)
        if not m:
            continue
        dt_str = f"{m.group(1)[:4]}-{m.group(1)[4:6]}-{m.group(1)[6:8]}"
        if dt_str not in target_dates:
            continue
        data_url = None
        for link in entry.get("links", []):
            href = str(link.get("href", ""))
            rel = str(link.get("rel", ""))
            if rel.endswith("/data#") and href.startswith("https://") and href.endswith(".h5"):
                data_url = href
                break
        if data_url is None:
            raise RuntimeError(f"No HTTPS .h5 data link found in CMR entry for {dt_str} ({title})")
        filename = Path(urlparse(data_url).path).name
        matched.append((dt_str, filename, data_url))

    matched.sort(key=lambda item: (item[0], item[1]))
    return matched


def is_valid_hdf5(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 4:
        return False
    with path.open("rb") as f:
        return f.read(4) == HDF5_MAGIC


def fetch_with_host_scoped_bearer(url: str, token: str, max_redirects: int = 10) -> requests.Response:
    """Follow redirects manually, sending Authorization: Bearer ONLY to AUTH_HOST over HTTPS."""
    current_url = url
    for _ in range(max_redirects + 1):
        parsed = urlparse(current_url)
        headers = (
            {"Authorization": f"Bearer {token}"}
            if (parsed.scheme == "https" and parsed.hostname == AUTH_HOST)
            else {}
        )
        resp = requests.get(current_url, headers=headers, stream=True, allow_redirects=False, timeout=300)
        if resp.status_code in REDIRECT_CODES and "Location" in resp.headers:
            next_url = urljoin(current_url, resp.headers["Location"])
            resp.close()
            current_url = next_url
            continue
        return resp
    raise RuntimeError("Exceeded maximum redirect hops")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Download ATL13 v007 HDF5 files for target CSV dates using public CMR search and host-scoped Bearer auth."
    )
    ap.add_argument("--dates-from", type=Path, default=DEFAULT_DATES_CSV, help="CSV with a 'date' column.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory outside the repository.")
    ap.add_argument("--limit", type=int, default=None, help="Optional maximum number of files to process.")
    args = ap.parse_args()

    token = os.environ.get("EARTHDATA_TOKEN", "").strip()
    if not token:
        print("ERROR: EARTHDATA_TOKEN environment variable is not set.", file=sys.stderr)
        return 2

    out_dir = args.out_dir.expanduser().resolve()
    if _is_inside_repo(out_dir):
        print(f"ERROR: --out-dir ({out_dir}) is inside the repository ({REPO_ROOT}).", file=sys.stderr)
        return 2

    target_dates = load_target_dates(args.dates_from.expanduser().resolve())
    items = search_cmr_granules(target_dates)
    if args.limit is not None:
        items = items[: args.limit]
    print(f"CMR matched {len(items)} ATL13 v{VERSION} granules to process (from {len(target_dates)} target dates).")
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, (dt_str, filename, url) in enumerate(items, 1):
        dest = out_dir / filename
        if is_valid_hdf5(dest):
            print(f"[{idx:02d}/{len(items)}] SKIP existing valid HDF5: {filename} ({dest.stat().st_size / 1048576:.2f} MB)")
            continue

        part = out_dir / f"{filename}.part"
        if part.exists():
            part.unlink()

        resp: Optional[requests.Response] = None
        try:
            resp = fetch_with_host_scoped_bearer(url, token)
            if resp.status_code != 200:
                print(
                    f"DOWNLOAD FAILED [{idx:02d}/{len(items)}] {dt_str} {filename}: "
                    f"HTTP {resp.status_code} (final host: {urlparse(resp.url).hostname})",
                    file=sys.stderr,
                )
                return 1

            ctype = resp.headers.get("Content-Type", "")
            first_chunk = True
            total_bytes = 0
            with part.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    if not chunk:
                        continue
                    if first_chunk:
                        first_chunk = False
                        if not chunk.startswith(HDF5_MAGIC):
                            f.close()
                            part.unlink(missing_ok=True)
                            print(
                                f"DOWNLOAD FAILED [{idx:02d}/{len(items)}] {dt_str} {filename}: "
                                f"HTTP {resp.status_code} returned non-HDF5 payload "
                                f"(Content-Type={ctype!r}, final host={urlparse(resp.url).hostname})",
                                file=sys.stderr,
                            )
                            return 1
                    f.write(chunk)
                    total_bytes += len(chunk)
        finally:
            if resp is not None:
                resp.close()

        part.replace(dest)
        print(f"[{idx:02d}/{len(items)}] OK {dt_str} {filename} ({total_bytes / 1048576:.2f} MB)")

    h5_files = sorted(p for p in out_dir.glob("*.h5") if is_valid_hdf5(p))
    total_mb = sum(p.stat().st_size for p in h5_files) / 1048576
    print(f"Complete: {len(h5_files)} valid HDF5 files in {out_dir} ({total_mb:.2f} MB).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Basin Configuration Loader, Schema Validator, and Unit-Safety Guard for kaptai-vdwg.

Enables transferring the Virtual Dual-Wing Gauge framework to any constricted or
multi-arm single-gauge reservoir via declarative JSON files in configs/.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = ROOT / "configs"
DEFAULT_BASIN_CONFIG = CONFIGS_DIR / "kaptai_lake.json"

FT_TO_M = 0.3048
VALID_UNITS = {"ft", "m"}

REQUIRED_TOP_KEYS = {
    "schema_version",
    "basin_id",
    "basin_name",
    "geometry",
    "datum_and_units",
    "hydraulic_regime",
    "advisory_thresholds",
    "satellite_assimilation",
    "hypsometry_upstream_arm",
    "advisory_disclaimer",
}


@dataclass(frozen=True)
class BasinConfig:
    raw: dict
    path: Path

    @property
    def basin_id(self) -> str:
        return str(self.raw["basin_id"])

    @property
    def basin_name(self) -> str:
        return str(self.raw["basin_name"])

    @property
    def native_unit(self) -> str:
        return str(self.raw["datum_and_units"]["native_stage_unit"])

    @property
    def datum_name(self) -> str:
        return str(self.raw["datum_and_units"]["datum_name"])

    @property
    def unit_label(self) -> str:
        return f"{self.native_unit} {self.datum_name}".strip()

    @property
    def datum_tie_verified(self) -> bool:
        return bool(self.raw["datum_and_units"]["datum_tie_verified"])

    @property
    def low_stage_threshold_native(self) -> float:
        return float(self.raw["hydraulic_regime"]["low_stage_threshold_native"])

    @property
    def low_stage_sigmoid_center_native(self) -> float:
        return float(self.raw["hydraulic_regime"]["low_stage_sigmoid_center_native"])

    @property
    def low_stage_sigmoid_width_native(self) -> float:
        return float(self.raw["hydraulic_regime"]["low_stage_sigmoid_width_native"])

    @property
    def constriction_km_range(self) -> Tuple[float, float]:
        r = self.raw["geometry"]["constriction_reach"]["distance_from_dam_km_range"]
        return float(r[0]), float(r[1])

    @property
    def profile_max_km(self) -> float:
        return float(self.raw["geometry"]["profile_display_max_km"])

    @property
    def rainfall_points(self) -> List[Tuple[str, float, float]]:
        return [
            (str(p["name"]), float(p["lat"]), float(p["lon"]))
            for p in self.raw["geometry"]["catchment_rainfall_points"]
        ]

    def m_to_native(self, meters: float) -> float:
        return meters / FT_TO_M if self.native_unit == "ft" else meters

    def native_to_m(self, native_val: float) -> float:
        return native_val * FT_TO_M if self.native_unit == "ft" else native_val


def validate_basin_dict(cfg: dict) -> List[str]:
    """Validate declarative basin config dictionary; return list of schema errors (empty = valid)."""
    errors: List[str] = []
    missing = REQUIRED_TOP_KEYS - set(cfg.keys())
    if missing:
        errors.append(f"Missing required top-level keys: {sorted(missing)}")
        return errors

    du = cfg["datum_and_units"]
    unit = du.get("native_stage_unit")
    if unit not in VALID_UNITS:
        errors.append(f"datum_and_units.native_stage_unit must be in {VALID_UNITS}, got {unit!r}")
    if float(du["operating_stage_max_native"]) <= float(du["operating_stage_min_native"]):
        errors.append("operating_stage_max_native must exceed operating_stage_min_native")

    hr = cfg["hydraulic_regime"]
    if not (0.0 < float(hr["api_decay_30d"]) < 1.0 and 0.0 < float(hr["api_decay_15d"]) < 1.0):
        errors.append("API decay constants must lie strictly in (0, 1)")
    if float(hr["low_stage_sigmoid_width_native"]) <= 0.0:
        errors.append("low_stage_sigmoid_width_native must be > 0")

    at = cfg["advisory_thresholds"]
    if float(at["advisory_head_excess_native"]) <= float(at["watch_head_excess_native"]):
        errors.append("advisory_head_excess_native must exceed watch_head_excess_native")

    geom = cfg["geometry"]
    c_rng = geom["constriction_reach"]["distance_from_dam_km_range"]
    if len(c_rng) != 2 or float(c_rng[1]) <= float(c_rng[0]):
        errors.append("constriction_reach.distance_from_dam_km_range must be [km_start, km_end] with km_end > km_start")
    if len(geom.get("catchment_rainfall_points", [])) < 2:
        errors.append("geometry.catchment_rainfall_points must define at least 2 points (upstream + dam)")

    hy = cfg["hypsometry_upstream_arm"]
    if float(hy["optical_slope_km2_per_m"]) <= 0 or float(hy["sar_slope_km2_per_m"]) <= 0:
        errors.append("Upstream arm hypsometry slopes must be positive")

    if "ADVISORY" not in str(cfg.get("advisory_disclaimer", "")).upper():
        errors.append("advisory_disclaimer must explicitly declare ADVISORY status")

    return errors


def load_basin_config(path: Path = DEFAULT_BASIN_CONFIG) -> BasinConfig:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    errs = validate_basin_dict(raw)
    if errs:
        raise ValueError(f"Invalid basin config {path}: " + "; ".join(errs))
    return BasinConfig(raw=raw, path=path)


def list_available_configs(configs_dir: Path = CONFIGS_DIR) -> Dict[str, Path]:
    return {p.stem: p for p in sorted(configs_dir.glob("*.json"))}


if __name__ == "__main__":
    targets = [Path(a) for a in sys.argv[1:]] if len(sys.argv) > 1 else sorted(CONFIGS_DIR.glob("*.json"))
    for tp in targets:
        bc = load_basin_config(tp)
        print(
            f"[VALID] {tp.name} | id={bc.basin_id} | unit={bc.unit_label} | "
            f"datum_tie_verified={bc.datum_tie_verified} | low_stage_thr={bc.low_stage_threshold_native} {bc.native_unit}"
        )

"""Multi-source data ingestion, schema validation, imputation and outlier handling.

The engine consumes six independent data sources:

==============================  =====================================  ==============================
Dataset                         Grain                                  Merge key
==============================  =====================================  ==============================
``soil_metrics``                field                                  field_id
``weather_telemetry``           field (agro-met station reading)       field_id
``satellite_ndvi``              field (Sentinel-2 tile composite)      field_id
``water_table``                 field (observation-well reading)       field_id
``crop_yield``                  region x season x crop                 region, season, crop
``pest_incidence``              region x season x crop                 region, season, crop
==============================  =====================================  ==============================

Four sources are field-level measurements joined on ``field_id``; the yield and
pest logs are regional benchmarks joined on ``(region, season, crop)``.

When the raw CSVs are absent the module synthesises them from documented
regional climate profiles so the project runs end-to-end out of the box. Drop
real exports into ``data/raw`` with the same column names and they are used
instead, with no code changes.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer

from config import (
    CROP_NAMES,
    CROP_PROFILES,
    CROP_YIELD_POTENTIAL,
    FEATURES,
    FEATURE_NAMES,
    IRRIGATION_TYPES,
    RANDOM_SEED,
    RAW_DATA_DIR,
    REGIONS,
    REGION_CLIMATE,
    SEASONS,
    SOIL_TYPES,
)
from utils import get_logger

logger = get_logger(__name__)

MERGE_KEYS: Dict[str, List[str]] = {
    "soil_metrics": ["field_id"],
    "weather_telemetry": ["field_id"],
    "satellite_ndvi": ["field_id"],
    "water_table": ["field_id"],
    "crop_yield": ["region", "season", "crop"],
    "pest_incidence": ["region", "season", "crop"],
}

#: Columns that every field-level source carries for standalone usability; the
#: merge keeps the driving table's copy and cross-checks the others for agreement.
SHARED_FIELD_COLUMNS: List[str] = ["region", "season"]


# ==========================================================================
# Schema registry
# ==========================================================================
@dataclass(frozen=True)
class ColumnSpec:
    """Declarative contract for one column of a source dataset."""

    name: str
    dtype: str = "float"
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    allowed: Optional[Tuple[str, ...]] = None
    nullable: bool = True
    key: bool = False


@dataclass(frozen=True)
class DatasetSpec:
    """Declarative contract for one data source."""

    name: str
    filename: str
    description: str
    columns: Tuple[ColumnSpec, ...]

    @property
    def column_names(self) -> List[str]:
        return [column.name for column in self.columns]

    @property
    def numeric_columns(self) -> List[str]:
        return [c.name for c in self.columns if c.dtype in {"float", "int"}]

    @property
    def categorical_columns(self) -> List[str]:
        return [c.name for c in self.columns if c.dtype == "category"]


DATASET_SPECS: Dict[str, DatasetSpec] = {
    "soil_metrics": DatasetSpec(
        name="soil_metrics",
        filename="soil_metrics.csv",
        description="Laboratory soil test results per field (N, P, K, pH, moisture, organic carbon).",
        columns=(
            ColumnSpec("field_id", "category", key=True),
            ColumnSpec("region", "category", allowed=tuple(REGIONS), key=True),
            ColumnSpec("season", "category", allowed=tuple(SEASONS), key=True),
            ColumnSpec("soil_type", "category", allowed=tuple(SOIL_TYPES)),
            ColumnSpec("irrigation", "category", allowed=tuple(IRRIGATION_TYPES)),
            ColumnSpec("nitrogen", "float", 0, 180),
            ColumnSpec("phosphorus", "float", 0, 140),
            ColumnSpec("potassium", "float", 0, 200),
            ColumnSpec("soil_ph", "float", 3.5, 10.0),
            ColumnSpec("soil_moisture", "float", 5.0, 95.0),
            ColumnSpec("organic_carbon", "float", 0.0, 3.0),
            ColumnSpec("land_area_ha", "float", 0.1, 40.0),
        ),
    ),
    "weather_telemetry": DatasetSpec(
        name="weather_telemetry",
        filename="weather_telemetry.csv",
        description="Agro-met station telemetry: canopy temperature, humidity, rainfall and radiation per field.",
        columns=(
            ColumnSpec("field_id", "category", key=True),
            ColumnSpec("region", "category", allowed=tuple(REGIONS), key=True),
            ColumnSpec("season", "category", allowed=tuple(SEASONS), key=True),
            ColumnSpec("station_id", "category"),
            ColumnSpec("air_temperature", "float", 0, 50),
            ColumnSpec("humidity", "float", 5, 100),
            ColumnSpec("rainfall", "float", 0, 400),
            ColumnSpec("solar_radiation", "float", 5, 35),
            ColumnSpec("wind_speed", "float", 0, 25),
        ),
    ),
    "crop_yield": DatasetSpec(
        name="crop_yield",
        filename="crop_yield.csv",
        description="Historical realised yield and cropped area per region, season and crop.",
        columns=(
            ColumnSpec("region", "category", allowed=tuple(REGIONS), key=True),
            ColumnSpec("season", "category", allowed=tuple(SEASONS), key=True),
            ColumnSpec("crop", "category", allowed=tuple(CROP_NAMES), key=True),
            ColumnSpec("yield_t_ha", "float", 0.0, 90.0),
            ColumnSpec("area_ha", "float", 5.0, 50000.0),
            ColumnSpec("production_t", "float", 0.0, 1000000.0),
        ),
    ),
    "pest_incidence": DatasetSpec(
        name="pest_incidence",
        filename="pest_incidence.csv",
        description="Pest and disease incidence logs with severity scoring.",
        columns=(
            ColumnSpec("region", "category", allowed=tuple(REGIONS), key=True),
            ColumnSpec("season", "category", allowed=tuple(SEASONS), key=True),
            ColumnSpec("crop", "category", allowed=tuple(CROP_NAMES), key=True),
            ColumnSpec("pest", "category"),
            ColumnSpec("incidence_index", "float", 0, 100),
            ColumnSpec("severity", "category", allowed=("Low", "Moderate", "High", "Severe")),
            ColumnSpec("reported_cases", "int", 0, 500),
        ),
    ),
    "satellite_ndvi": DatasetSpec(
        name="satellite_ndvi",
        filename="satellite_ndvi.csv",
        description="Sentinel-2 NDVI composites with cloud screening and tile statistics per field.",
        columns=(
            ColumnSpec("field_id", "category", key=True),
            ColumnSpec("region", "category", allowed=tuple(REGIONS), key=True),
            ColumnSpec("season", "category", allowed=tuple(SEASONS), key=True),
            ColumnSpec("tile_id", "category"),
            ColumnSpec("ndvi", "float", 0.0, 1.0),
            ColumnSpec("ndvi_std", "float", 0.0, 0.4),
            ColumnSpec("cloud_cover", "float", 0.0, 100.0),
            ColumnSpec("acquisition_count", "int", 0, 60),
        ),
    ),
    "water_table": DatasetSpec(
        name="water_table",
        filename="water_table.csv",
        description="Per-field groundwater observation-well records: depth, recharge and quality.",
        columns=(
            ColumnSpec("field_id", "category", key=True),
            ColumnSpec("region", "category", allowed=tuple(REGIONS), key=True),
            ColumnSpec("season", "category", allowed=tuple(SEASONS), key=True),
            ColumnSpec("station_id", "category"),
            ColumnSpec("water_table_depth", "float", 0.0, 25.0),
            ColumnSpec("recharge_rate", "float", 0.0, 300.0),
            ColumnSpec("quality_index", "float", 0.0, 100.0),
        ),
    ),
}

DATASET_ORDER: List[str] = list(DATASET_SPECS.keys())


# ==========================================================================
# Synthetic generators
# ==========================================================================
def _rng(seed: int = RANDOM_SEED) -> np.random.Generator:
    return np.random.default_rng(seed)


#: Relative sampling weight per region so the synthetic field population is not uniform.
_REGION_WEIGHTS: np.ndarray = np.array([1.25, 1.05, 0.95, 1.0, 0.95, 0.7]) / 5.9


def _stable_offset(name: str) -> int:
    """Deterministic per-dataset seed offset.

    Built-in ``hash()`` is salted per interpreter process, so it cannot be used
    anywhere a reproducible result is required.
    """
    return zlib.crc32(name.encode("utf-8")) % 1000


def _field_universe(n_fields: int = 4200, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Canonical field register carrying the 10 agronomic measurements per field.

    Every field-level source generator derives from this same seeded register, so
    the synthetic exports line up on ``field_id`` exactly as real exports joined
    on a shared field identifier would. Values are drawn from the regional
    climate profile plus independent field-level variation; no crop is assigned
    here, because the crop recommendation is a supervised target the models must
    learn from the measurements alone.
    """
    rng = _rng(seed)
    regions = rng.choice(REGIONS, size=n_fields, p=_REGION_WEIGHTS)
    seasons = rng.choice(SEASONS, size=n_fields, p=[0.46, 0.36, 0.18])
    soil_types = rng.choice(SOIL_TYPES, size=n_fields)
    irrigation = rng.choice(IRRIGATION_TYPES, size=n_fields, p=[0.22, 0.28, 0.16, 0.12, 0.22])

    numeric: Dict[str, List[float]] = {feature: [] for feature in FEATURE_NAMES}

    for i in range(n_fields):
        region = regions[i]
        climate = REGION_CLIMATE[region]

        # Soil type nudges texture-driven parameters (nutrient retention, pH shift).
        texture = {
            "Alluvial": (1.06, 0.02),
            "Black": (1.04, 0.35),
            "Red": (0.94, -0.28),
            "Laterite": (0.86, -0.55),
            "Sandy": (0.82, -0.12),
            "Loamy": (1.05, 0.22),
        }[soil_types[i]]
        season_factor = {"Kharif": 1.08, "Rabi": 0.94, "Zaid": 0.88}[seasons[i]]

        numeric["nitrogen"].append(
            max(0.0, rng.normal(climate["nitrogen"] * texture[0] * season_factor, 26.0))
        )
        numeric["phosphorus"].append(max(0.0, rng.normal(climate["phosphorus"] * texture[0], 17.0)))
        numeric["potassium"].append(max(0.0, rng.normal(climate["potassium"] * texture[0], 23.0)))
        numeric["soil_ph"].append(
            float(np.clip(rng.normal(climate["soil_ph"] + texture[1], 0.70), 3.6, 9.8))
        )
        numeric["soil_moisture"].append(
            float(np.clip(rng.normal(climate["soil_moisture"] * season_factor, 13.0), 6.0, 92.0))
        )
        numeric["air_temperature"].append(
            float(np.clip(rng.normal(climate["temperature"], 4.2), 2.0, 48.0))
        )
        numeric["humidity"].append(
            float(np.clip(rng.normal(climate["humidity"], 12.0), 6.0, 98.0))
        )
        numeric["rainfall"].append(
            float(np.clip(rng.normal(climate["rainfall"] * season_factor, 45.0), 0.0, 390.0))
        )
        numeric["ndvi"].append(
            float(np.clip(rng.normal(climate["ndvi"], 0.13), 0.05, 0.98))
        )
        numeric["water_table_depth"].append(
            float(np.clip(rng.normal(climate["water_table_depth"], 1.9), 0.2, 24.0))
        )

    frame = pd.DataFrame({
        "field_id": [f"FLD-{100000 + i}" for i in range(n_fields)],
        "region": list(regions),
        "season": list(seasons),
        "soil_type": list(soil_types),
        "irrigation": list(irrigation),
        **numeric,
    })
    frame["organic_carbon"] = np.clip(
        rng.normal(0.62, 0.28, n_fields) + 0.004 * frame["nitrogen"].to_numpy(), 0.05, 2.9
    )
    frame["land_area_ha"] = np.round(np.clip(rng.lognormal(1.35, 0.62, n_fields), 0.2, 39.0), 2)
    return frame


def generate_soil_metrics(n_fields: int = 4200, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Soil laboratory export: field identity plus the five soil-borne measurements."""
    columns = [
        "field_id", "region", "season", "soil_type", "irrigation",
        "nitrogen", "phosphorus", "potassium", "soil_ph", "soil_moisture",
        "organic_carbon", "land_area_ha",
    ]
    frame = _field_universe(n_fields, seed)[columns].copy()
    logger.info("Generated soil_metrics: %s rows", len(frame))
    return frame


def generate_weather_telemetry(n_fields: int = 4200, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Agro-met station telemetry: one season reading set per field."""
    rng = _rng(seed + 11)
    universe = _field_universe(n_fields, seed)
    n = len(universe)
    station = [f"STN-{str(r)[:3].upper()}-{i}" for r, i in zip(universe["region"], rng.integers(1, 9, size=n))]
    frame = pd.DataFrame({
        "field_id": universe["field_id"].to_numpy(),
        "region": universe["region"].to_numpy(),
        "season": universe["season"].to_numpy(),
        "station_id": station,
        "air_temperature": np.clip(universe["air_temperature"].to_numpy() + rng.normal(0, 0.45, n), 2, 48),
        "humidity": np.clip(universe["humidity"].to_numpy() + rng.normal(0, 1.6, n), 6, 99),
        "rainfall": np.clip(universe["rainfall"].to_numpy() + rng.normal(0, 6.5, n), 0, 395),
        "solar_radiation": np.clip(rng.normal(20.5, 1.6, n), 6, 34),
        "wind_speed": np.clip(rng.normal(9.5, 2.2, n), 0.5, 24),
    })
    logger.info("Generated weather_telemetry: %s rows", len(frame))
    return frame


def generate_crop_yield(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Historical regional yield statistics per crop and season."""
    rng = _rng(seed + 23)
    rows = []
    for region in REGIONS:
        climate = REGION_CLIMATE[region]
        for season in SEASONS:
            for crop in CROP_NAMES:
                optimum = CROP_PROFILES[crop]
                suitability = float(np.exp(
                    -0.5 * (
                        ((climate["temperature"] - optimum["air_temperature"]) / 8.0) ** 2
                        + ((climate["rainfall"] - optimum["rainfall"]) / 90.0) ** 2
                        + ((climate["soil_ph"] - optimum["soil_ph"]) / 1.1) ** 2
                    )
                ))
                potential = CROP_YIELD_POTENTIAL[crop]
                area = float(np.clip(rng.lognormal(7.0, 1.1), 20, 48000))
                productivity = climate.get("productivity", 1.0)
                realisation = (
                    (0.42 + 0.58 * suitability) * productivity * rng.normal(1.0, 0.09)
                )
                yield_value = float(np.clip(potential * realisation, 0.05, potential * 1.4))
                rows.append({
                    "region": region,
                    "season": season,
                    "crop": crop,
                    "yield_t_ha": round(yield_value, 3),
                    "area_ha": round(area, 1),
                    "production_t": round(yield_value * area, 1),
                })
    frame = pd.DataFrame(rows)
    logger.info("Generated crop_yield: %s rows", len(frame))
    return frame


PESTS: Dict[str, str] = {
    "Rice": "Stem borer", "Wheat": "Aphid", "Maize": "Fall armyworm",
    "Cotton": "Pink bollworm", "Sugarcane": "Top borer", "Soybean": "Girdle beetle",
    "Groundnut": "Leaf miner", "Millet": "Shoot fly", "Pulses": "Pod borer",
    "Tomato": "Whitefly",
}


def generate_pest_incidence(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Pest and disease incidence logs; incidence rises with humid, wet seasons."""
    rng = _rng(seed + 37)
    rows = []
    for region in REGIONS:
        climate = REGION_CLIMATE[region]
        for season in SEASONS:
            for crop in CROP_NAMES:
                optimum = CROP_PROFILES[crop]
                wetness = (
                    (climate["humidity"] - 55) / 22.0
                    + (climate["rainfall"] - 110) / 120.0
                    + (optimum["humidity"] - 60) / 60.0
                )
                incidence = float(np.clip(rng.normal(38 + 16 * wetness, 12), 0, 100))
                severity = (
                    "Severe" if incidence >= 72 else
                    "High" if incidence >= 56 else
                    "Moderate" if incidence >= 38 else "Low"
                )
                rows.append({
                    "region": region,
                    "season": season,
                    "crop": crop,
                    "pest": PESTS[crop],
                    "incidence_index": round(incidence, 2),
                    "severity": severity,
                    "reported_cases": int(np.clip(rng.poisson(incidence * 0.6), 0, 480)),
                })
    frame = pd.DataFrame(rows)
    logger.info("Generated pest_incidence: %s rows", len(frame))
    return frame


def generate_satellite_ndvi(n_fields: int = 4200, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Sentinel-2 NDVI composites per field with cloud screening and tile statistics."""
    rng = _rng(seed + 53)
    universe = _field_universe(n_fields, seed)
    n = len(universe)
    monsoon = universe["season"].to_numpy() == "Kharif"
    tiles = [f"T{40 + (i % 6)}{str(region)[:2].upper()}" for i, region in enumerate(universe["region"])]
    frame = pd.DataFrame({
        "field_id": universe["field_id"].to_numpy(),
        "region": universe["region"].to_numpy(),
        "season": universe["season"].to_numpy(),
        "tile_id": tiles,
        "ndvi": np.clip(universe["ndvi"].to_numpy() + rng.normal(0, 0.022, n), 0.04, 0.97),
        "ndvi_std": np.clip(rng.normal(0.11, 0.03, n), 0.005, 0.38),
        "cloud_cover": np.clip(rng.normal(np.where(monsoon, 18.0, 11.0), 6.0, size=n), 0, 98),
        "acquisition_count": np.round(np.clip(rng.normal(22, 5, n), 1, 58)).astype(int),
    })
    logger.info("Generated satellite_ndvi: %s rows", len(frame))
    return frame


def generate_water_table(n_fields: int = 4200, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Groundwater observation-well records per field, with a seasonal drawdown."""
    rng = _rng(seed + 71)
    universe = _field_universe(n_fields, seed)
    n = len(universe)
    seasons = universe["season"].to_numpy()
    offset = np.where(seasons == "Kharif", -0.9, np.where(seasons == "Rabi", 0.35, 1.15))
    depth = np.clip(universe["water_table_depth"].to_numpy() + offset + rng.normal(0, 0.35, n), 0.15, 24.5)
    stations = [f"WL-{str(r)[:3].upper()}-{i}" for r, i in zip(universe["region"], rng.integers(1, 7, size=n))]
    frame = pd.DataFrame({
        "field_id": universe["field_id"].to_numpy(),
        "region": universe["region"].to_numpy(),
        "season": universe["season"].to_numpy(),
        "station_id": stations,
        "water_table_depth": depth,
        "recharge_rate": np.clip(rng.normal(120 - 6 * (depth - 3), 28, n), 0, 290),
        "quality_index": np.clip(rng.normal(78 - 3.5 * (depth - 3), 7, n), 5, 100),
    })
    logger.info("Generated water_table: %s rows", len(frame))
    return frame


GENERATORS = {
    "soil_metrics": generate_soil_metrics,
    "weather_telemetry": generate_weather_telemetry,
    "crop_yield": generate_crop_yield,
    "pest_incidence": generate_pest_incidence,
    "satellite_ndvi": generate_satellite_ndvi,
    "water_table": generate_water_table,
}


def ensure_raw_datasets(raw_dir: Path = RAW_DATA_DIR, overwrite: bool = False) -> Dict[str, Path]:
    """Materialise every raw CSV, generating any that are missing."""
    written: Dict[str, Path] = {}
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, generator in GENERATORS.items():
        destination = raw_dir / DATASET_SPECS[name].filename
        if destination.exists() and not overwrite:
            written[name] = destination
            continue
        frame = generator()
        frame.to_csv(destination, index=False)
        logger.info("Wrote raw dataset %s -> %s", name, destination.name)
        written[name] = destination
    return written


# ==========================================================================
# Validation
# ==========================================================================
@dataclass
class ValidationReport:
    """Outcome of schema validation for one dataset."""

    dataset: str
    rows: int
    columns: int
    missing_columns: List[str] = field(default_factory=list)
    unexpected_columns: List[str] = field(default_factory=list)
    dtype_issues: List[str] = field(default_factory=list)
    range_violations: Dict[str, int] = field(default_factory=dict)
    domain_violations: Dict[str, int] = field(default_factory=dict)
    null_counts: Dict[str, int] = field(default_factory=dict)
    duplicate_keys: int = 0
    passed: bool = True

    def to_dict(self) -> Dict[str, object]:
        total_nulls = sum(self.null_counts.values())
        return {
            "Dataset": self.dataset,
            "Rows": self.rows,
            "Columns": self.columns,
            "Missing columns": len(self.missing_columns),
            "Null cells": total_nulls,
            "Range violations": sum(self.range_violations.values()),
            "Domain violations": sum(self.domain_violations.values()),
            "Duplicate keys": self.duplicate_keys,
            "Status": "PASS" if self.passed else "FAIL",
        }

    def issues(self) -> List[str]:
        """Human-readable issue list for the dashboard."""
        messages: List[str] = []
        if self.missing_columns:
            messages.append(f"Missing required columns: {', '.join(self.missing_columns)}")
        if self.unexpected_columns:
            messages.append(f"Unrecognised columns ignored: {', '.join(self.unexpected_columns)}")
        if self.range_violations:
            detail = ", ".join(f"{k}={v}" for k, v in self.range_violations.items())
            messages.append(f"Out-of-range values: {detail}")
        if self.domain_violations:
            detail = ", ".join(f"{k}={v}" for k, v in self.domain_violations.items())
            messages.append(f"Invalid category values: {detail}")
        if self.duplicate_keys:
            messages.append(f"{self.duplicate_keys} duplicate key rows")
        if not messages:
            messages.append("Schema, ranges and categorical domains all validated.")
        return messages


def validate_schema(frame: pd.DataFrame, spec: DatasetSpec) -> ValidationReport:
    """Validate a dataframe against its declared contract."""
    report = ValidationReport(dataset=spec.name, rows=len(frame), columns=frame.shape[1])
    expected = set(spec.column_names)
    present = set(frame.columns)

    report.missing_columns = sorted(expected - present)
    report.unexpected_columns = sorted(present - expected)

    for column in spec.columns:
        if column.name not in frame.columns:
            continue
        series = frame[column.name]
        if column.dtype in {"float", "int"} and not pd.api.types.is_numeric_dtype(series):
            report.dtype_issues.append(f"{column.name} expected numeric, found {series.dtype}")

        non_null = series.dropna()
        if column.minimum is not None:
            violations = int((non_null < column.minimum).sum())
            if violations:
                report.range_violations[column.name] = violations
        if column.maximum is not None:
            violations = int((non_null > column.maximum).sum())
            if violations:
                report.range_violations[column.name] = report.range_violations.get(column.name, 0) + violations
        if column.allowed is not None:
            invalid = int((~non_null.astype(str).isin(column.allowed)).sum())
            if invalid:
                report.domain_violations[column.name] = invalid
        if int(series.isna().sum()):
            report.null_counts[column.name] = int(series.isna().sum())

    keys = [k for k in MERGE_KEYS.get(spec.name, []) if k in frame.columns]
    if keys:
        report.duplicate_keys = int(frame.duplicated(subset=keys).sum())

    report.passed = not report.missing_columns
    logger.info(
        "Validated %s | rows=%s missing_cols=%s range_violations=%s -> %s",
        spec.name, report.rows, len(report.missing_columns),
        sum(report.range_violations.values()), "PASS" if report.passed else "FAIL",
    )
    return report


def validate_all(datasets: Dict[str, pd.DataFrame]) -> Dict[str, ValidationReport]:
    """Validate every loaded source, returning a report per dataset."""
    return {
        name: validate_schema(frame, DATASET_SPECS[name])
        for name, frame in datasets.items()
        if name in DATASET_SPECS
    }


def validation_summary(reports: Iterable[ValidationReport]) -> pd.DataFrame:
    """Tabular view of validation reports for the dashboard."""
    rows = [report.to_dict() for report in reports]
    return pd.DataFrame(rows)


def coerce_dtypes(frame: pd.DataFrame, spec: DatasetSpec) -> Tuple[pd.DataFrame, List[str]]:
    """Apply declared dtypes, reporting columns that failed coercion."""
    frame = frame.copy()
    issues: List[str] = []
    for column in spec.columns:
        if column.name not in frame.columns:
            continue
        if column.dtype in {"float", "int"}:
            converted = pd.to_numeric(frame[column.name], errors="coerce")
            failed = int(converted.isna().sum() - frame[column.name].isna().sum())
            if failed > 0:
                issues.append(f"{column.name}: {failed} value(s) coerced to NaN")
            if column.dtype == "int":
                converted = converted.round()
            frame[column.name] = converted
        elif column.dtype == "category":
            frame[column.name] = frame[column.name].astype("string").str.strip()
    return frame, issues


# ==========================================================================
# Imputation
# ==========================================================================
def impute_missing(
    frame: pd.DataFrame,
    strategy: str = "group_median",
    group_key: str = "region",
    knn_neighbours: int = 5,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Fill missing values.

    ``group_median`` imputes numeric columns from the regional median (a sound
    agronomic proxy), falling back to the global median. ``knn`` and
    ``iterative`` use the scikit-learn multivariate imputers on the numeric
    block. Categorical nulls always fall back to the modal value.
    """
    frame = frame.copy()
    numeric_columns = [
        column for column in frame.columns
        if pd.api.types.is_numeric_dtype(frame[column])
    ]
    before = int(frame.isna().sum().sum())
    filled: Dict[str, int] = {}

    if strategy == "group_median" and group_key in frame.columns:
        for column in numeric_columns:
            nulls = int(frame[column].isna().sum())
            if not nulls:
                continue
            group_medians = frame.groupby(group_key, observed=True)[column].transform("median")
            frame[column] = frame[column].fillna(group_medians)
            remaining = frame[column].isna()
            if remaining.any():
                frame.loc[remaining, column] = frame[column].median()
            filled[column] = nulls
    elif strategy in {"knn", "iterative"} and numeric_columns:
        nulls_by_column = {c: int(frame[c].isna().sum()) for c in numeric_columns}
        if any(nulls_by_column.values()):
            matrix = frame[numeric_columns].to_numpy(dtype=float)
            imputer = (
                KNNImputer(n_neighbors=knn_neighbours)
                if strategy == "knn"
                else IterativeImputer(random_state=RANDOM_SEED, max_iter=10)
            )
            frame[numeric_columns] = imputer.fit_transform(matrix)
            filled = {c: n for c, n in nulls_by_column.items() if n}
    else:
        for column in numeric_columns:
            nulls = int(frame[column].isna().sum())
            if nulls:
                frame[column] = frame[column].fillna(frame[column].median())
                filled[column] = nulls

    for column in frame.columns:
        if pd.api.types.is_numeric_dtype(frame[column]):
            continue
        nulls = int(frame[column].isna().sum())
        if not nulls:
            continue
        mode = frame[column].mode()
        fallback = mode.iloc[0] if not mode.empty else "Unknown"
        frame[column] = frame[column].fillna(fallback)
        filled[column] = nulls

    after = int(frame.isna().sum().sum())
    logger.info(
        "Imputation (%s): %s cells filled, %s remaining", strategy, before - after, after
    )
    return frame, filled


# ==========================================================================
# Outlier detection
# ==========================================================================
def detect_outliers_iqr(series: pd.Series, factor: float = 1.5) -> pd.Series:
    """Boolean mask of values outside the IQR fences.

    When the interquartile range collapses to zero (a constant column with a
    spike) the fences are undefined, so any value that differs from the constant
    is flagged instead.
    """
    clean = series.dropna()
    if clean.empty:
        return pd.Series(False, index=series.index)
    q1, q3 = clean.quantile(0.25), clean.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        scale = max(abs(float(q1)), 1.0)
        return ((series - q1).abs() > 1e-6 * scale).fillna(False)
    return ((series < q1 - factor * iqr) | (series > q3 + factor * iqr)).fillna(False)


def detect_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """Boolean mask of values beyond ``threshold`` standard deviations."""
    clean = series.dropna()
    if clean.empty or clean.std(ddof=0) == 0:
        return pd.Series(False, index=series.index)
    z_scores = (series - clean.mean()) / clean.std(ddof=0)
    return z_scores.abs() > threshold


def detect_outliers_isolation_forest(
    frame: pd.DataFrame, columns: Sequence[str], contamination: float = 0.03
) -> pd.Series:
    """Multivariate outlier mask via Isolation Forest."""
    usable = [c for c in columns if c in frame.columns]
    if len(usable) < 2 or len(frame) < 50:
        return pd.Series(False, index=frame.index)
    model = IsolationForest(
        contamination=contamination, random_state=RANDOM_SEED, n_estimators=150
    )
    predictions = model.fit_predict(frame[usable].to_numpy(dtype=float))
    return pd.Series(predictions == -1, index=frame.index)


def treat_outliers(
    frame: pd.DataFrame,
    columns: Sequence[str],
    strategy: str = "winsorize",
    multiplier: float = 1.5,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Flag outliers and optionally winsorize them to the IQR fences."""
    frame = frame.copy()
    summary: Dict[str, int] = {}
    flag_total = pd.Series(0, index=frame.index, dtype="int64")

    for column in columns:
        if column not in frame.columns:
            continue
        mask_iqr = detect_outliers_iqr(frame[column], multiplier)
        mask_z = detect_outliers_zscore(frame[column])
        combined = mask_iqr | mask_z
        count = int(combined.sum())
        if not count:
            continue
        summary[column] = count
        flag_total = flag_total + combined.astype("int64")

        if strategy == "winsorize":
            clean = frame.loc[~combined, column].dropna()
            q1, q3 = clean.quantile(0.25), clean.quantile(0.75)
            iqr = q3 - q1
            lower, upper = q1 - multiplier * iqr, q3 + multiplier * iqr
            frame[column] = frame[column].clip(lower, upper)
        elif strategy == "clip_range":
            spec = FEATURES.get(column)
            if spec:
                frame[column] = frame[column].clip(spec["minimum"], spec["maximum"])

    frame["outlier_flags"] = flag_total
    total_flagged = int((flag_total > 0).sum())
    logger.info(
        "Outlier treatment (%s): %s column(s) affected, %s row(s) flagged",
        strategy, len(summary), total_flagged,
    )
    return frame, summary


# ==========================================================================
# Cleaning pipeline
# ==========================================================================
@dataclass
class CleaningReport:
    """Audit trail for the cleaning of one dataset."""

    dataset: str
    rows_in: int
    rows_out: int
    duplicates_removed: int
    imputed_cells: Dict[str, int] = field(default_factory=dict)
    outliers_handled: Dict[str, int] = field(default_factory=dict)
    dtype_issues: List[str] = field(default_factory=list)
    validation: Optional[ValidationReport] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "Dataset": self.dataset,
            "Rows in": self.rows_in,
            "Rows out": self.rows_out,
            "Duplicates removed": self.duplicates_removed,
            "Cells imputed": sum(self.imputed_cells.values()),
            "Outliers handled": sum(self.outliers_handled.values()),
            "Type issues": len(self.dtype_issues),
            "Schema": "PASS" if (self.validation and self.validation.passed) else "FAIL",
        }


def clean_dataset(
    name: str,
    frame: pd.DataFrame,
    imputation: str = "group_median",
    outlier_strategy: str = "winsorize",
) -> Tuple[pd.DataFrame, CleaningReport]:
    """Validate, coerce, deduplicate, impute and treat outliers for one source."""
    spec = DATASET_SPECS[name]
    validation = validate_schema(frame, spec)
    rows_in = len(frame)

    cleaned, dtype_issues = coerce_dtypes(frame, spec)

    keys = [k for k in MERGE_KEYS.get(name, []) if k in cleaned.columns]
    duplicates_removed = 0
    if keys:
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates(subset=keys, keep="first").reset_index(drop=True)
        duplicates_removed = before - len(cleaned)

    imputed: Dict[str, int] = {}
    outlier_summary: Dict[str, int] = {}
    numeric_columns = [c.name for c in spec.columns if c.dtype in {"float", "int"}]

    if imputation != "none":
        cleaned, imputed = impute_missing(cleaned, strategy=imputation)
    if outlier_strategy != "none":
        cleaned, outlier_summary = treat_outliers(cleaned, numeric_columns, strategy=outlier_strategy)
        cleaned = cleaned.rename(columns={"outlier_flags": f"outlier_flags_{name}"})

    report = CleaningReport(
        dataset=name,
        rows_in=rows_in,
        rows_out=len(cleaned),
        duplicates_removed=duplicates_removed,
        imputed_cells=imputed,
        outliers_handled=outlier_summary,
        dtype_issues=dtype_issues,
        validation=validation,
    )
    return cleaned, report


# ==========================================================================
# Loading orchestration
# ==========================================================================
def load_raw_datasets(
    raw_dir: Path = RAW_DATA_DIR,
    auto_generate: bool = True,
    inject_noise: bool = True,
    noise_seed: int = RANDOM_SEED,
) -> Dict[str, pd.DataFrame]:
    """Load all six raw sources from disk, generating them when absent."""
    if auto_generate:
        ensure_raw_datasets(raw_dir)

    datasets: Dict[str, pd.DataFrame] = {}
    for name, spec in DATASET_SPECS.items():
        path = raw_dir / spec.filename
        if not path.exists():
            raise FileNotFoundError(
                f"Raw dataset '{name}' not found at {path}. "
                "Delete data/raw to regenerate synthetic sources."
            )
        frame = pd.read_csv(path)
        if inject_noise:
            frame = _inject_realism_noise(frame, spec, seed=noise_seed + _stable_offset(name))
        datasets[name] = frame
        logger.info("Loaded %s: %s rows x %s cols", name, *frame.shape)
    return datasets


def _inject_realism_noise(
    frame: pd.DataFrame, spec: DatasetSpec, missing_rate: float = 0.035,
    outlier_rate: float = 0.012, seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Introduce missing cells and extreme values so the cleaning pipeline has work to do."""
    rng = _rng(seed)
    frame = frame.copy()
    numeric_columns = [c.name for c in spec.columns if c.dtype in {"float", "int"}]
    categorical_columns = [c.name for c in spec.columns if c.dtype == "category" and not c.key]

    for column in numeric_columns:
        if column not in frame.columns or len(frame) == 0:
            continue
        if pd.api.types.is_integer_dtype(frame[column]):
            frame[column] = frame[column].astype("float64")
        null_mask = rng.random(len(frame)) < missing_rate
        frame.loc[null_mask, column] = np.nan

        outlier_mask = rng.random(len(frame)) < outlier_rate
        if outlier_mask.any():
            values = frame[column].to_numpy(dtype=float, copy=True)
            clean = values[~np.isnan(values)]
            if clean.size:
                scale = max(float(np.nanstd(clean)), 1e-6)
                direction = rng.choice([-1.0, 1.0], size=int(outlier_mask.sum()))
                values[outlier_mask] = (
                    np.nanmean(clean) + direction * rng.uniform(4.0, 7.5, size=int(outlier_mask.sum())) * scale
                )
                frame[column] = values

    for column in categorical_columns:
        if column not in frame.columns or len(frame) == 0:
            continue
        null_mask = rng.random(len(frame)) < missing_rate * 0.6
        frame.loc[null_mask, column] = np.nan
    return frame


def load_and_clean_datasets(
    raw_dir: Path = RAW_DATA_DIR,
    imputation: str = "group_median",
    outlier_strategy: str = "winsorize",
    auto_generate: bool = True,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, CleaningReport]]:
    """Convenience wrapper: load every source then run the cleaning pipeline."""
    raw = load_raw_datasets(raw_dir, auto_generate=auto_generate)
    cleaned: Dict[str, pd.DataFrame] = {}
    reports: Dict[str, CleaningReport] = {}
    for name, frame in raw.items():
        cleaned[name], reports[name] = clean_dataset(
            name, frame, imputation=imputation, outlier_strategy=outlier_strategy
        )
    return cleaned, reports


__all__ = [
    "ColumnSpec",
    "DatasetSpec",
    "DATASET_SPECS",
    "DATASET_ORDER",
    "MERGE_KEYS",
    "ValidationReport",
    "CleaningReport",
    "validate_schema",
    "validate_all",
    "validation_summary",
    "impute_missing",
    "detect_outliers_iqr",
    "detect_outliers_zscore",
    "detect_outliers_isolation_forest",
    "treat_outliers",
    "clean_dataset",
    "load_raw_datasets",
    "load_and_clean_datasets",
    "ensure_raw_datasets",
    "GENERATORS",
    "generate_soil_metrics",
]

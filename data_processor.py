"""Multi-dataset merge, agronomic feature engineering and the master dataset builder.

Pipeline
--------
1. Load and clean the six raw sources via :mod:`data_loader`.
2. Merge the four field-level sources (soil, weather, satellite, water) on
   ``field_id`` into the field register.
3. Derive the crop recommendation and risk label from the 10 measurements using
   the documented agronomic rule engine in :mod:`utils`.
4. Join the two regional benchmark sources (crop yield, pest incidence) on the
   recommended crop to obtain crop-specific reference values.
5. Derive the yield-attainment target.
6. Engineer interaction features from the 10 raw inputs.
7. Persist the master dataset for reuse by training and the dashboard.

Leakage control
---------------
Crop-specific reference values (``regional_yield_t_ha``, ``incidence_index``)
are used only to *build targets*, never as model inputs. The engineered
predictors ``regional_productivity_index`` and ``pest_pressure`` are aggregated
across **all** crops for a region and season, so they carry regional context
without revealing the answer.

:func:`engineer_features` is the same function used during training and during
live inference, so the training and serving feature spaces cannot drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from config import (
    CROP_LABEL_COLUMN,
    CROP_YIELD_POTENTIAL,
    FEATURE_NAMES,
    MASTER_DATASET_PATH,
    PEST_STRESS_PIVOT,
    PEST_STRESS_WEIGHT,
    RANDOM_SEED,
    REGIONAL_YIELD_REFERENCE,
    RISK_LABEL_COLUMN,
    YIELD_LABEL_COLUMN,
)
from data_loader import (
    CleaningReport,
    SHARED_FIELD_COLUMNS,
    clean_dataset,
    load_raw_datasets,
)
from utils import (
    agronomic_stress_score,
    crop_similarity_scores,
    get_logger,
    stress_to_risk,
)

logger = get_logger(__name__)

RAW_FEATURES: List[str] = list(FEATURE_NAMES)

FIELD_SOURCES: List[str] = [
    "weather_telemetry", "satellite_ndvi", "water_table",
]
BENCHMARK_SOURCES: List[str] = ["crop_yield", "pest_incidence"]

#: Engineered features and the agronomic rationale behind each one.
ENGINEERED_FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "npk_total": "Total primary macronutrient load (N + P + K), a proxy for soil fertility capital.",
    "np_ratio": "Nitrogen to phosphorus ratio; imbalance suppresses flowering and pod set.",
    "nk_ratio": "Nitrogen to potassium ratio; drives lodging and drought-tolerance trade-offs.",
    "ph_offset": "Absolute deviation of soil pH from the 6.75 neutrality optimum.",
    "ph_acidic": "Indicator that the profile is acidic (pH < 6.0), which locks out phosphorus.",
    "ph_alkaline": "Indicator that the profile is alkaline (pH > 7.5), which locks out micronutrients.",
    "moisture_deficit": "Shortfall of soil moisture below the 30 % agronomic floor.",
    "moisture_excess": "Moisture above the 65 % ceiling; waterlogging and root-rot risk.",
    "heat_index": "Temperature-humidity coupling (canopy heat load).",
    "aridity_index": "Temperature normalised by rainfall; higher values indicate evaporative demand.",
    "gdd_proxy": "Growing-degree proxy above a 10 degC base temperature.",
    "vpd_proxy": "Vapour-pressure-deficit proxy combining heat and dryness.",
    "canopy_moisture": "NDVI x soil moisture interaction; the strongest single vigour signal.",
    "water_stress": "Water-table depth relative to soil moisture; deep table plus dry soil is critical.",
    "recharge_balance": "Aquifer recharge against depth to water; groundwater depletion indicator.",
    "nutrient_vigour": "NPK total weighted by NDVI; separates fertile-but-bare from fertile-and-cropped.",
    "climate_suitability": "Rainfall and temperature combined against the 24 degC / 150 mm comfort point.",
    "disease_pressure_index": "Humidity and rainfall interaction that drives fungal disease pressure.",
    "pest_pressure": "Regional pest incidence benchmark averaged across all crops for the region and season.",
    "regional_productivity_index": "Regional mean yield normalised to the reference register median.",
    "satellite_confidence": "NDVI composite confidence derived from tile count and cloud cover.",
}

ENGINEERED_FEATURES: List[str] = list(ENGINEERED_FEATURE_DESCRIPTIONS.keys())
FEATURE_COLUMNS: List[str] = RAW_FEATURES + ENGINEERED_FEATURES

TARGET_COLUMNS: List[str] = [RISK_LABEL_COLUMN, CROP_LABEL_COLUMN, YIELD_LABEL_COLUMN]
CONTEXT_COLUMNS: List[str] = ["field_id", "region", "season", "soil_type", "irrigation"]
EXTERNAL_COLUMNS: List[str] = [
    "pest", "incidence_index", "severity", "reported_cases",
    "regional_yield_t_ha", "regional_area_ha", "regional_production_t",
    "region_season_yield_mean", "region_season_pest_mean",
    "recharge_rate", "quality_index", "cloud_cover", "ndvi_std", "acquisition_count",
    "stress_score", "expected_yield_t_ha", "yield_potential_t_ha",
    "rule_top_crop", "rule_crop_score", "outlier_flags",
]


# ==========================================================================
# Merging
# ==========================================================================
def check_field_consistency(primary: pd.DataFrame, secondary: pd.DataFrame, name: str) -> int:
    """Verify that a secondary source agrees with the driving table on field context.

    A real integration failure (a source mapped to the wrong region, or an export
    covering a stale field register) surfaces here rather than silently poisoning
    the training set.
    """
    keys = [k for k in SHARED_FIELD_COLUMNS if k in primary.columns and k in secondary.columns]
    if not keys or "field_id" not in primary.columns or "field_id" not in secondary.columns:
        return 0
    joined = primary[["field_id", *keys]].merge(
        secondary[["field_id", *keys]], on="field_id", how="inner", suffixes=("", "_src")
    )
    mismatches = 0
    for key in keys:
        mismatches += int((joined[key].to_numpy() != joined[f"{key}_src"].to_numpy()).sum())
    if mismatches:
        logger.warning(
            "Cross-source consistency: %s disagrees with the field register on %s row(s)",
            name, mismatches,
        )
    else:
        logger.info("Cross-source consistency verified for %s on %s", name, ", ".join(keys))
    return mismatches


def merge_field_sources(cleaned: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join the four field-level sources into the field register on ``field_id``."""
    missing = [name for name in [*FIELD_SOURCES, "soil_metrics"] if name not in cleaned]
    if missing:
        raise KeyError(f"Cannot merge, missing cleaned datasets: {missing}")

    master = cleaned["soil_metrics"].copy()
    drops = {"weather_telemetry": ["station_id"], "satellite_ndvi": ["tile_id"], "water_table": ["station_id"]}

    for name in FIELD_SOURCES:
        source = cleaned[name].drop(columns=drops.get(name, []), errors="ignore")
        check_field_consistency(master, source, name)
        aligned = source.drop(columns=[c for c in SHARED_FIELD_COLUMNS if c in source.columns])
        duplicate = [c for c in aligned.columns if c in master.columns and c != "field_id"]
        if duplicate:
            raise KeyError(f"{name} would overwrite existing columns: {duplicate}")
        master = master.merge(aligned, on="field_id", how="left", validate="m:1")

    before = len(master)
    master = master.dropna(subset=RAW_FEATURES).reset_index(drop=True)
    if before != len(master):
        logger.info("Dropped %s rows with unresolvable key features", before - len(master))

    logger.info("Merged field register: %s rows x %s columns", *master.shape)
    return master


def attach_region_aggregates(frame: pd.DataFrame, cleaned: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Attach region x season aggregates from the benchmark sources.

    These are computed across **all** crops in a region and season, so they carry
    regional environment without revealing which crop the model should recommend.
    They are attached before the crop is chosen because a field's regional
    context is known before its crop decision is made.
    """
    missing = [name for name in BENCHMARK_SOURCES if name not in cleaned]
    if missing:
        raise KeyError(f"Cannot merge, missing cleaned datasets: {missing}")

    region_yield = (
        cleaned["crop_yield"].groupby(["region", "season"], observed=True)
        .agg(
            region_season_yield_mean=("yield_t_ha", "mean"),
            region_season_yield_std=("yield_t_ha", "std"),
        )
        .reset_index()
    )
    region_pest = (
        cleaned["pest_incidence"].groupby(["region", "season"], observed=True)
        .agg(
            region_season_pest_mean=("incidence_index", "mean"),
            region_season_pest_max=("incidence_index", "max"),
        )
        .reset_index()
    )

    frame = frame.merge(region_yield, on=["region", "season"], how="left", validate="m:1")
    frame = frame.merge(region_pest, on=["region", "season"], how="left", validate="m:1")
    logger.info("Attached region aggregates: %s rows x %s columns", *frame.shape)
    return frame


def attach_crop_benchmarks(frame: pd.DataFrame, cleaned: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join the crop-specific yield and pest benchmarks for the recommended crop."""
    missing = [name for name in BENCHMARK_SOURCES if name not in cleaned]
    if missing:
        raise KeyError(f"Cannot merge, missing cleaned datasets: {missing}")

    yields = cleaned["crop_yield"].rename(columns={
        "yield_t_ha": "regional_yield_t_ha",
        "area_ha": "regional_area_ha",
        "production_t": "regional_production_t",
    })
    pest = cleaned["pest_incidence"]

    frame = frame.merge(
        yields[["region", "season", "crop", "regional_yield_t_ha", "regional_area_ha", "regional_production_t"]],
        left_on=["region", "season", CROP_LABEL_COLUMN],
        right_on=["region", "season", "crop"],
        how="left",
        validate="m:1",
        suffixes=("", "_bench"),
    )
    frame = frame.merge(
        pest[["region", "season", "crop", "pest", "incidence_index", "severity", "reported_cases"]],
        left_on=["region", "season", CROP_LABEL_COLUMN],
        right_on=["region", "season", "crop"],
        how="left",
        validate="m:1",
        suffixes=("", "_bench"),
    )
    frame = frame.drop(columns=[c for c in ("crop", "crop_bench") if c in frame.columns])
    logger.info("Attached crop benchmarks: %s rows x %s columns", *frame.shape)
    return frame


# ==========================================================================
# Target derivation (documented agronomic rule engine + realistic noise)
# ==========================================================================
def derive_crop_and_risk(
    frame: pd.DataFrame,
    seed: int = RANDOM_SEED,
    score_noise: float = 0.045,
    label_noise: float = 0.12,
) -> pd.DataFrame:
    """Attach the crop recommendation and risk label derived from the 10 measurements.

    The rule engine encodes published crop requirements and ideal agronomic
    bands. The regional pest environment is then folded into the composite score
    because a field in a high-incidence district carries extra production risk
    regardless of its own soil and weather, after which Gaussian noise is added.
    A fraction of rows are labelled with the second- or third-best crop, so the
    supervised models face genuine irreducible error instead of a deterministic
    function that would flatter the reported metrics.
    """
    rng = np.random.default_rng(seed)
    frame = frame.copy()
    n = len(frame)
    block = frame[RAW_FEATURES].to_numpy(dtype=float)

    stress_scores = np.empty(n, dtype=float)
    rankings: List[List[Tuple[str, float]]] = []
    for index, row in enumerate(block):
        profile = dict(zip(RAW_FEATURES, row))
        stress_scores[index] = agronomic_stress_score(profile)
        rankings.append(
            sorted(crop_similarity_scores(profile).items(), key=lambda item: item[1], reverse=True)
        )

    if "region_season_pest_mean" in frame.columns:
        pest_pressure = frame["region_season_pest_mean"].to_numpy(dtype=float)
        finite = np.isfinite(pest_pressure)
        pest_pressure = np.where(finite, pest_pressure, PEST_STRESS_PIVOT)
        stress_scores = stress_scores + PEST_STRESS_WEIGHT * (pest_pressure - PEST_STRESS_PIVOT) / 100.0

    observed_stress = np.clip(stress_scores + rng.normal(0.0, score_noise, size=n), 0.0, 1.0)
    frame["rule_top_crop"] = [ranking[0][0] for ranking in rankings]
    frame["rule_crop_score"] = [ranking[0][1] for ranking in rankings]

    deviate = rng.random(n) < label_noise
    promote_second = rng.random(n) < 0.72
    labels = [
        (
            ranking[1][0] if promote_second[index] else ranking[2][0]
        ) if deviate[index] else ranking[0][0]
        for index, ranking in enumerate(rankings)
    ]

    frame[CROP_LABEL_COLUMN] = labels
    frame["stress_score"] = observed_stress
    frame[RISK_LABEL_COLUMN] = [stress_to_risk(score) for score in observed_stress]

    agreement = float((np.asarray(labels) == np.asarray(frame["rule_top_crop"])).mean())
    logger.info(
        "Derived crop + risk targets | risk mix=%s | rule agreement=%.3f",
        frame[RISK_LABEL_COLUMN].value_counts().to_dict(), agreement,
    )
    return frame


def derive_yield_target(frame: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Attach the yield-attainment target and its tonnes/hectare translation.

    Attainment is the fraction of the recommended crop's attainable yield that
    current conditions support. Modelling the ratio rather than absolute tonnes
    keeps the regression target independent of which crop is grown, so the same
    10-parameter feature block serves every model head.

    Structurally attainment is driven by three observable factors -- regional
    productivity, agronomic stress and pest pressure -- plus a small
    crop-specific perturbation that no model can observe. That residual is what
    keeps the reported R-squared below one.
    """
    rng = np.random.default_rng(seed + 7)
    frame = frame.copy()
    n = len(frame)

    reference = REGIONAL_YIELD_REFERENCE
    regional = (
        frame["region_season_yield_mean"].to_numpy(dtype=float)
        if "region_season_yield_mean" in frame.columns
        else np.full(n, reference)
    )
    regional_factor = np.clip(
        np.where(np.isfinite(regional), regional, reference) / reference, 0.35, 1.35
    )

    pest_index = (
        frame["region_season_pest_mean"].to_numpy(dtype=float)
        if "region_season_pest_mean" in frame.columns
        else np.full(n, 45.0)
    )
    pest_penalty = 1.0 - 0.16 * np.clip(np.where(np.isfinite(pest_index), pest_index, 45.0) / 100.0, 0.0, 1.0)
    stress = frame["stress_score"].to_numpy(dtype=float)

    attainment = (
        regional_factor
        * (1.0 - 0.45 * stress)
        * pest_penalty
        * rng.normal(1.0, 0.06, size=n)
    )
    attainment = np.clip(attainment, 0.05, 1.25)

    potential = frame[CROP_LABEL_COLUMN].map(CROP_YIELD_POTENTIAL).astype(float).to_numpy()
    frame[YIELD_LABEL_COLUMN] = attainment.round(4)
    frame["yield_potential_t_ha"] = potential.round(3)
    frame["expected_yield_t_ha"] = (attainment * potential).round(3)
    logger.info(
        "Derived yield target | mean attainment=%.3f | mean yield=%.2f t/ha",
        float(attainment.mean()), float(frame["expected_yield_t_ha"].mean()),
    )
    return frame


def prepare_master_dataset(
    cleaned: Dict[str, pd.DataFrame], seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """Run merge -> regional context -> targets -> features over cleaned sources."""
    frame = merge_field_sources(cleaned)
    frame = attach_region_aggregates(frame, cleaned)
    frame = derive_crop_and_risk(frame, seed=seed)
    frame = attach_crop_benchmarks(frame, cleaned)
    frame = derive_yield_target(frame, seed=seed)
    frame = engineer_features(frame)

    source_flags = [c for c in frame.columns if c.startswith("outlier_flags")]
    keep = "outlier_flags_soil_metrics"
    frame = frame.drop(columns=[c for c in source_flags if c != keep], errors="ignore")
    if keep in frame.columns:
        frame = frame.rename(columns={keep: "outlier_flags"})
    return frame


# ==========================================================================
# Feature engineering
# ==========================================================================
def _safe_divide(numerator: np.ndarray, denominator: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return numerator / (denominator + eps)


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add all engineered interaction features to a frame holding the 10 raw inputs.

    Deterministic and row-wise, so an identical call serves a single inference
    request and the full training matrix.
    """
    frame = frame.copy()
    missing = [feature for feature in RAW_FEATURES if feature not in frame.columns]
    if missing:
        raise KeyError(
            "engineer_features needs all 10 raw agronomic parameters; "
            f"missing {missing}. Merge the field-level sources first."
        )
    n = frame["nitrogen"].to_numpy(dtype=float)
    p = frame["phosphorus"].to_numpy(dtype=float)
    k = frame["potassium"].to_numpy(dtype=float)
    ph = frame["soil_ph"].to_numpy(dtype=float)
    moisture = frame["soil_moisture"].to_numpy(dtype=float)
    temperature = frame["air_temperature"].to_numpy(dtype=float)
    humidity = frame["humidity"].to_numpy(dtype=float)
    rainfall = frame["rainfall"].to_numpy(dtype=float)
    ndvi = frame["ndvi"].to_numpy(dtype=float)
    water_depth = frame["water_table_depth"].to_numpy(dtype=float)

    frame["npk_total"] = n + p + k
    frame["np_ratio"] = _safe_divide(n, p)
    frame["nk_ratio"] = _safe_divide(n, k)
    frame["ph_offset"] = np.abs(ph - 6.75)
    frame["ph_acidic"] = (ph < 6.0).astype(float)
    frame["ph_alkaline"] = (ph > 7.5).astype(float)
    frame["moisture_deficit"] = np.clip(30.0 - moisture, 0.0, None)
    frame["moisture_excess"] = np.clip(moisture - 65.0, 0.0, None)

    frame["heat_index"] = temperature * (humidity / 100.0)
    frame["aridity_index"] = temperature / ((rainfall / 100.0) + 1.0)
    frame["gdd_proxy"] = np.clip(temperature - 10.0, 0.0, None)
    frame["vpd_proxy"] = np.clip(temperature - 10.0, 0.0, None) * (1.0 - humidity / 100.0)
    frame["canopy_moisture"] = ndvi * moisture
    frame["water_stress"] = water_depth / (moisture + 5.0)
    frame["nutrient_vigour"] = (n + p + k) / 3.0 * ndvi
    frame["climate_suitability"] = (
        1.0 - (np.abs(temperature - 24.0) / 24.0 + np.abs(rainfall - 150.0) / 300.0) / 2.0
    ).clip(0.0, 1.0)
    frame["disease_pressure_index"] = (humidity / 100.0) * np.clip(rainfall / 250.0, 0.0, 1.5)

    recharge = (
        frame["recharge_rate"].to_numpy(dtype=float)
        if "recharge_rate" in frame.columns
        else np.full(len(frame), 95.0)
    )
    frame["recharge_balance"] = recharge / (water_depth + 1.0)

    if "region_season_pest_mean" in frame.columns:
        pest = frame["region_season_pest_mean"].to_numpy(dtype=float)
        frame["pest_pressure"] = np.where(np.isfinite(pest), pest, np.nanmean(pest))
    else:
        frame["pest_pressure"] = 45.0

    if "region_season_yield_mean" in frame.columns:
        regional_yield = frame["region_season_yield_mean"].to_numpy(dtype=float)
        frame["regional_productivity_index"] = np.clip(
            np.where(np.isfinite(regional_yield), regional_yield, REGIONAL_YIELD_REFERENCE)
            / REGIONAL_YIELD_REFERENCE,
            0.0,
            2.0,
        )
    else:
        frame["regional_productivity_index"] = 1.0

    if {"cloud_cover", "acquisition_count"}.issubset(frame.columns):
        frame["satellite_confidence"] = (
            (1.0 - frame["cloud_cover"].fillna(20.0) / 100.0)
            * (frame["acquisition_count"].fillna(20.0) / 40.0)
        ).clip(0.0, 1.0).to_numpy(dtype=float)
    else:
        frame["satellite_confidence"] = 0.55

    return frame


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the engineered feature matrix used by every model."""
    engineered = frame if "npk_total" in frame.columns else engineer_features(frame)
    return engineered[FEATURE_COLUMNS].astype(float)


# ==========================================================================
# Scaling
# ==========================================================================
SCALERS = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
}


def build_scaler(kind: str = "standard"):
    """Instantiate a scaler by name (``standard``, ``minmax`` or ``robust``)."""
    if kind not in SCALERS:
        raise ValueError(f"Unknown scaler '{kind}'. Choose from {sorted(SCALERS)}")
    return SCALERS[kind]()


def correlation_matrix(
    frame: pd.DataFrame, columns: Optional[Sequence[str]] = None, method: str = "pearson"
) -> pd.DataFrame:
    """Correlation matrix over the engineered feature block."""
    selected = list(columns) if columns else FEATURE_COLUMNS
    available = [c for c in selected if c in frame.columns]
    return frame[available].astype(float).corr(method=method).round(4)


def top_correlations(
    frame: pd.DataFrame, target: str = RISK_LABEL_COLUMN, top_n: int = 12
) -> pd.DataFrame:
    """Rank engineered features by absolute correlation with a target column."""
    if target not in frame.columns:
        return pd.DataFrame(columns=["feature", "correlation"])
    encoded = frame[target]
    if not pd.api.types.is_numeric_dtype(encoded):
        encoded = pd.Series(pd.Categorical(encoded).codes, index=frame.index)
    encoded = encoded.astype(float)

    rows = []
    for column in FEATURE_COLUMNS:
        if column not in frame.columns:
            continue
        value = frame[column].astype(float).corr(encoded)
        rows.append({"feature": column, "correlation": float(value) if pd.notna(value) else 0.0})
    result = pd.DataFrame(rows)
    result["abs_correlation"] = result["correlation"].abs()
    return (
        result.sort_values("abs_correlation", ascending=False)
        .head(top_n)
        .drop(columns="abs_correlation")
        .reset_index(drop=True)
    )


# ==========================================================================
# Master dataset assembly
# ==========================================================================
@dataclass
class PipelineReport:
    """Summary of a full master-dataset build."""

    raw_rows: Dict[str, int]
    cleaning: Dict[str, CleaningReport]
    master_rows: int
    master_columns: int
    risk_distribution: Dict[str, int]
    crop_distribution: Dict[str, int]
    mean_yield: float
    mean_attainment: float
    mean_stress: float
    feature_count: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "master_rows": self.master_rows,
            "master_columns": self.master_columns,
            "feature_count": self.feature_count,
            "mean_yield_t_ha": round(self.mean_yield, 3),
            "mean_yield_attainment": round(self.mean_attainment, 4),
            "mean_stress_score": round(self.mean_stress, 4),
            "risk_distribution": self.risk_distribution,
            "crop_distribution": self.crop_distribution,
            "raw_rows": self.raw_rows,
        }


def build_master_dataset(
    raw_dir: Optional[Path] = None,
    imputation: str = "group_median",
    outlier_strategy: str = "winsorize",
    save: bool = True,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, PipelineReport]:
    """Run the complete ingestion -> merge -> label -> engineer pipeline."""
    from config import RAW_DATA_DIR

    raw = load_raw_datasets(raw_dir or RAW_DATA_DIR)
    cleaned: Dict[str, pd.DataFrame] = {}
    reports: Dict[str, CleaningReport] = {}
    for name, frame in raw.items():
        cleaned[name], reports[name] = clean_dataset(
            name, frame, imputation=imputation, outlier_strategy=outlier_strategy
        )

    master = prepare_master_dataset(cleaned, seed=seed)

    report = PipelineReport(
        raw_rows={name: len(frame) for name, frame in raw.items()},
        cleaning=reports,
        master_rows=len(master),
        master_columns=master.shape[1],
        risk_distribution=master[RISK_LABEL_COLUMN].value_counts().to_dict(),
        crop_distribution=master[CROP_LABEL_COLUMN].value_counts().to_dict(),
        mean_yield=float(master["expected_yield_t_ha"].mean()),
        mean_attainment=float(master[YIELD_LABEL_COLUMN].mean()),
        mean_stress=float(master["stress_score"].mean()),
        feature_count=len(FEATURE_COLUMNS),
    )

    if save:
        master.to_csv(MASTER_DATASET_PATH, index=False)
        logger.info("Saved master dataset -> %s", MASTER_DATASET_PATH)

    logger.info(
        "Pipeline complete | master=%s x %s | features=%s",
        master.shape[0], master.shape[1], len(FEATURE_COLUMNS),
    )
    return master, report


def load_master_dataset(path: Path = MASTER_DATASET_PATH, rebuild: bool = False):
    """Load the cached master dataset, rebuilding it when missing or requested."""
    if rebuild or not path.exists():
        frame, report = build_master_dataset()
        return frame, report
    frame = pd.read_csv(path)
    logger.info("Loaded cached master dataset: %s rows x %s cols", *frame.shape)
    return frame, None


def dataset_overview(master: pd.DataFrame) -> pd.DataFrame:
    """Per-column profile used by the Data Explorer tab."""
    rows = []
    for column in master.columns:
        series = master[column]
        numeric = pd.api.types.is_numeric_dtype(series)
        rows.append({
            "Column": column,
            "Role": (
                "Target" if column in TARGET_COLUMNS else
                "Raw input" if column in RAW_FEATURES else
                "Engineered" if column in ENGINEERED_FEATURES else
                "Context" if column in CONTEXT_COLUMNS else "External"
            ),
            "Dtype": str(series.dtype),
            "Non-null": int(series.notna().sum()),
            "Missing": int(series.isna().sum()),
            "Unique": int(series.nunique(dropna=True)),
            "Mean": round(float(series.mean()), 3) if numeric else None,
            "Std": round(float(series.std()), 3) if numeric else None,
            "Min": round(float(series.min()), 3) if numeric else None,
            "Max": round(float(series.max()), 3) if numeric else None,
        })
    return pd.DataFrame(rows)


__all__ = [
    "RAW_FEATURES",
    "ENGINEERED_FEATURES",
    "ENGINEERED_FEATURE_DESCRIPTIONS",
    "FEATURE_COLUMNS",
    "TARGET_COLUMNS",
    "CONTEXT_COLUMNS",
    "EXTERNAL_COLUMNS",
    "FIELD_SOURCES",
    "BENCHMARK_SOURCES",
    "merge_field_sources",
    "attach_region_aggregates",
    "attach_crop_benchmarks",
    "check_field_consistency",
    "derive_crop_and_risk",
    "derive_yield_target",
    "prepare_master_dataset",
    "engineer_features",
    "build_features",
    "build_scaler",
    "correlation_matrix",
    "top_correlations",
    "build_master_dataset",
    "load_master_dataset",
    "dataset_overview",
    "PipelineReport",
]

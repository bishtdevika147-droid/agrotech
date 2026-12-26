"""Central configuration for the Precision Agriculture Diagnostic Engine.

This module is the single source of truth for filesystem layout, the agronomic
parameter catalogue (the 10 model inputs), crop profiles used by the rule-based
recommender, regional climate profiles used by the synthetic data generators,
and the shared visual theme.

Every other module imports from here so that adding a new input parameter or a
new crop only requires a change in one place.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple, TypedDict

# --------------------------------------------------------------------------
# Filesystem layout
# --------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODEL_DIR: Path = PROJECT_ROOT / "models"
REPORT_DIR: Path = PROJECT_ROOT / "reports"
LOG_DIR: Path = PROJECT_ROOT / "logs"
ASSET_DIR: Path = PROJECT_ROOT / "assets"

for _directory in (
    DATA_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODEL_DIR,
    REPORT_DIR,
    LOG_DIR,
    ASSET_DIR,
):
    _directory.mkdir(parents=True, exist_ok=True)

MASTER_DATASET_PATH: Path = PROCESSED_DATA_DIR / "master_dataset.csv"
MODEL_BUNDLE_PATH: Path = MODEL_DIR / "model_bundle.joblib"
TRAINING_REPORT_PATH: Path = MODEL_DIR / "training_report.json"
LOG_FILE: Path = LOG_DIR / "agrotech_engine.log"

RANDOM_SEED: int = 42

# --------------------------------------------------------------------------
# Agronomic parameter catalogue -- the 10 user-facing model inputs
# --------------------------------------------------------------------------


class FeatureSpec(TypedDict):
    """Static description of a single input parameter."""

    label: str
    unit: str
    minimum: float
    maximum: float
    default: float
    step: float
    ideal_low: float
    ideal_high: float
    weight: float
    decimals: int
    tooltip: str


FEATURES: Dict[str, FeatureSpec] = {
    "nitrogen": {
        "label": "Soil Nitrogen (N)",
        "unit": "kg/ha",
        "minimum": 0.0,
        "maximum": 180.0,
        "default": 82.0,
        "step": 1.0,
        "ideal_low": 40.0,
        "ideal_high": 120.0,
        "weight": 0.10,
        "decimals": 1,
        "tooltip": "Available nitrogen. Below 40 kg/ha causes chlorosis; above 120 kg/ha risks nitrate leaching.",
    },
    "phosphorus": {
        "label": "Soil Phosphorus (P)",
        "unit": "kg/ha",
        "minimum": 0.0,
        "maximum": 140.0,
        "default": 46.0,
        "step": 1.0,
        "ideal_low": 20.0,
        "ideal_high": 70.0,
        "weight": 0.07,
        "decimals": 1,
        "tooltip": "Available phosphorus. Drives root development and flowering; deficient below 20 kg/ha.",
    },
    "potassium": {
        "label": "Soil Potassium (K)",
        "unit": "kg/ha",
        "minimum": 0.0,
        "maximum": 200.0,
        "default": 68.0,
        "step": 1.0,
        "ideal_low": 30.0,
        "ideal_high": 110.0,
        "weight": 0.07,
        "decimals": 1,
        "tooltip": "Exchangeable potassium. Regulates water balance and disease resistance.",
    },
    "soil_ph": {
        "label": "Soil pH",
        "unit": "pH",
        "minimum": 3.5,
        "maximum": 10.0,
        "default": 6.7,
        "step": 0.1,
        "ideal_low": 6.0,
        "ideal_high": 7.5,
        "weight": 0.12,
        "decimals": 2,
        "tooltip": "Most nutrients stay plant-available between pH 6.0 and 7.5.",
    },
    "soil_moisture": {
        "label": "Soil Moisture",
        "unit": "% VWC",
        "minimum": 5.0,
        "maximum": 95.0,
        "default": 52.0,
        "step": 0.5,
        "ideal_low": 30.0,
        "ideal_high": 65.0,
        "weight": 0.14,
        "decimals": 1,
        "tooltip": "Volumetric water content from the moisture probe network. Optimum band is 30-65 %.",
    },
    "air_temperature": {
        "label": "Air Temperature",
        "unit": "degC",
        "minimum": 0.0,
        "maximum": 50.0,
        "default": 26.5,
        "step": 0.5,
        "ideal_low": 18.0,
        "ideal_high": 32.0,
        "weight": 0.13,
        "decimals": 1,
        "tooltip": "Mean daytime canopy temperature. Heat stress accelerates above 32 degC.",
    },
    "humidity": {
        "label": "Relative Humidity",
        "unit": "%",
        "minimum": 5.0,
        "maximum": 100.0,
        "default": 66.0,
        "step": 1.0,
        "ideal_low": 50.0,
        "ideal_high": 80.0,
        "weight": 0.08,
        "decimals": 1,
        "tooltip": "Prolonged humidity above 80 % raises fungal disease pressure.",
    },
    "rainfall": {
        "label": "Cumulative Rainfall",
        "unit": "mm",
        "minimum": 0.0,
        "maximum": 400.0,
        "default": 138.0,
        "step": 1.0,
        "ideal_low": 80.0,
        "ideal_high": 250.0,
        "weight": 0.12,
        "decimals": 1,
        "tooltip": "Season-to-date rainfall aggregated from weather telemetry stations.",
    },
    "ndvi": {
        "label": "Satellite NDVI",
        "unit": "index",
        "minimum": 0.0,
        "maximum": 1.0,
        "default": 0.68,
        "step": 0.01,
        "ideal_low": 0.45,
        "ideal_high": 0.85,
        "weight": 0.11,
        "decimals": 3,
        "tooltip": "Normalised Difference Vegetation Index. Below 0.45 indicates sparse canopy cover.",
    },
    "water_table_depth": {
        "label": "Water Table Depth",
        "unit": "m",
        "minimum": 0.0,
        "maximum": 25.0,
        "default": 3.4,
        "step": 0.1,
        "ideal_low": 1.5,
        "ideal_high": 8.0,
        "weight": 0.06,
        "decimals": 2,
        "tooltip": "Depth to the shallow water table. Shallower than 1.5 m risks waterlogging.",
    },
}

FEATURE_NAMES: List[str] = list(FEATURES.keys())
N_FEATURES: int = len(FEATURE_NAMES)

# --------------------------------------------------------------------------
# Target definition
# --------------------------------------------------------------------------
RISK_CLASSES: List[str] = ["Low", "Moderate", "High"]
RISK_LABEL_COLUMN: str = "risk_level"
CROP_LABEL_COLUMN: str = "recommended_crop"
YIELD_LABEL_COLUMN: str = "yield_attainment"

#: Yield is modelled as attainment (fraction of the crop's attainable yield)
#: rather than absolute tonnes/hectare. That keeps the regression target
#: crop-independent, so the same 10-parameter feature block serves every model
#: head; the app multiplies the predicted attainment by the recommended crop's
#: potential to report tonnes/hectare.
CROP_YIELD_POTENTIAL: Dict[str, float] = {
    "Rice": 5.8, "Wheat": 4.6, "Maize": 7.2, "Cotton": 2.4, "Sugarcane": 68.0,
    "Soybean": 2.9, "Groundnut": 2.2, "Millet": 1.6, "Pulses": 1.4, "Tomato": 32.0,
}

#: Median regional mean yield across the six-region reference register, in
#: tonnes/hectare. Used to normalise the regional productivity feature and the
#: regional factor inside the yield target. Derived from the reference register
#: that ``scripts.train`` builds; regenerate the register and this constant
#: should be refreshed with it.
REGIONAL_YIELD_REFERENCE: float = 3.2

#: Regional pest environment is a genuine risk driver, not just a regional
#: label: a field sitting in a high-incidence district carries extra production
#: risk regardless of its own soil and weather. These two constants fold that
#: environment into the composite stress score as
#: ``weight * (incidence - pivot) / 100``.
PEST_STRESS_WEIGHT: float = 0.12
PEST_STRESS_PIVOT: float = 45.0

# Score thresholds that convert the continuous agronomic stress score into the
# three diagnostic classes used as the supervised learning target. Calibrated on
# the reference field register so the classes land near a 45 / 35 / 20 split,
# which keeps every class large enough for stratified cross-validation.
RISK_THRESHOLDS: Tuple[float, float] = (0.18, 0.30)

RISK_COLORS: Dict[str, str] = {
    "Low": "#2E9E6B",
    "Moderate": "#E8A33D",
    "High": "#D64545",
}

# --------------------------------------------------------------------------
# Crop profiles for the rule-based recommender and label generation
# --------------------------------------------------------------------------
GLOBAL_TOLERANCE: Dict[str, float] = {
    "nitrogen": 48.0,
    "phosphorus": 32.0,
    "potassium": 46.0,
    "soil_ph": 0.95,
    "soil_moisture": 21.0,
    "air_temperature": 8.5,
    "humidity": 19.0,
    "rainfall": 95.0,
    "ndvi": 0.19,
    "water_table_depth": 3.2,
}

CROP_PROFILES: Dict[str, Dict[str, float]] = {
    "Rice": {
        "nitrogen": 100, "phosphorus": 45, "potassium": 80, "soil_ph": 6.3,
        "soil_moisture": 70, "air_temperature": 27, "humidity": 82,
        "rainfall": 220, "ndvi": 0.75, "water_table_depth": 1.5,
    },
    "Wheat": {
        "nitrogen": 90, "phosphorus": 50, "potassium": 60, "soil_ph": 6.8,
        "soil_moisture": 45, "air_temperature": 20, "humidity": 58,
        "rainfall": 90, "ndvi": 0.62, "water_table_depth": 4.0,
    },
    "Maize": {
        "nitrogen": 110, "phosphorus": 55, "potassium": 70, "soil_ph": 6.5,
        "soil_moisture": 55, "air_temperature": 26, "humidity": 65,
        "rainfall": 150, "ndvi": 0.70, "water_table_depth": 3.0,
    },
    "Cotton": {
        "nitrogen": 80, "phosphorus": 40, "potassium": 85, "soil_ph": 7.2,
        "soil_moisture": 42, "air_temperature": 30, "humidity": 55,
        "rainfall": 100, "ndvi": 0.58, "water_table_depth": 4.5,
    },
    "Sugarcane": {
        "nitrogen": 120, "phosphorus": 60, "potassium": 100, "soil_ph": 6.6,
        "soil_moisture": 65, "air_temperature": 29, "humidity": 72,
        "rainfall": 200, "ndvi": 0.72, "water_table_depth": 2.5,
    },
    "Soybean": {
        "nitrogen": 55, "phosphorus": 65, "potassium": 75, "soil_ph": 6.4,
        "soil_moisture": 52, "air_temperature": 25, "humidity": 68,
        "rainfall": 140, "ndvi": 0.68, "water_table_depth": 3.2,
    },
    "Groundnut": {
        "nitrogen": 45, "phosphorus": 55, "potassium": 55, "soil_ph": 6.5,
        "soil_moisture": 40, "air_temperature": 28, "humidity": 60,
        "rainfall": 90, "ndvi": 0.60, "water_table_depth": 4.2,
    },
    "Millet": {
        "nitrogen": 40, "phosphorus": 30, "potassium": 40, "soil_ph": 6.9,
        "soil_moisture": 30, "air_temperature": 31, "humidity": 45,
        "rainfall": 55, "ndvi": 0.50, "water_table_depth": 6.0,
    },
    "Pulses": {
        "nitrogen": 35, "phosphorus": 60, "potassium": 55, "soil_ph": 6.8,
        "soil_moisture": 38, "air_temperature": 24, "humidity": 52,
        "rainfall": 75, "ndvi": 0.55, "water_table_depth": 4.8,
    },
    "Tomato": {
        "nitrogen": 95, "phosphorus": 70, "potassium": 90, "soil_ph": 6.2,
        "soil_moisture": 58, "air_temperature": 24, "humidity": 70,
        "rainfall": 120, "ndvi": 0.66, "water_table_depth": 3.0,
    },
}
CROP_NAMES: List[str] = list(CROP_PROFILES.keys())

# --------------------------------------------------------------------------
# Regional climate profiles -- drive the synthetic multi-source datasets
# --------------------------------------------------------------------------
REGIONS: List[str] = [
    "North Plains",
    "South Plateau",
    "Coastal Delta",
    "Central Highlands",
    "Eastern Basin",
    "Western Arid",
]

SOIL_TYPES: List[str] = ["Alluvial", "Black", "Red", "Laterite", "Sandy", "Loamy"]
IRRIGATION_TYPES: List[str] = ["Canal", "Borewell", "Drip", "Sprinkler", "Rainfed"]
SEASONS: List[str] = ["Kharif", "Rabi", "Zaid"]

REGION_CLIMATE: Dict[str, Dict[str, float]] = {
    "North Plains": {
        "temperature": 25.0, "humidity": 62.0, "rainfall": 145.0, "ndvi": 0.69,
        "water_table_depth": 4.2, "nitrogen": 88.0, "phosphorus": 48.0,
        "potassium": 72.0, "soil_ph": 7.0, "soil_moisture": 50.0, "productivity": 1.06,
    },
    "South Plateau": {
        "temperature": 28.0, "humidity": 58.0, "rainfall": 110.0, "ndvi": 0.61,
        "water_table_depth": 6.1, "nitrogen": 62.0, "phosphorus": 38.0,
        "potassium": 66.0, "soil_ph": 6.6, "soil_moisture": 41.0, "productivity": 0.88,
    },
    "Coastal Delta": {
        "temperature": 29.5, "humidity": 81.0, "rainfall": 235.0, "ndvi": 0.74,
        "water_table_depth": 1.8, "nitrogen": 96.0, "phosphorus": 52.0,
        "potassium": 84.0, "soil_ph": 6.2, "soil_moisture": 68.0, "productivity": 1.14,
    },
    "Central Highlands": {
        "temperature": 23.0, "humidity": 70.0, "rainfall": 175.0, "ndvi": 0.72,
        "water_table_depth": 3.4, "nitrogen": 84.0, "phosphorus": 56.0,
        "potassium": 78.0, "soil_ph": 6.4, "soil_moisture": 56.0, "productivity": 1.02,
    },
    "Eastern Basin": {
        "temperature": 30.5, "humidity": 74.0, "rainfall": 190.0, "ndvi": 0.66,
        "water_table_depth": 2.6, "nitrogen": 74.0, "phosphorus": 44.0,
        "potassium": 70.0, "soil_ph": 6.8, "soil_moisture": 59.0, "productivity": 0.94,
    },
    "Western Arid": {
        "temperature": 33.0, "humidity": 38.0, "rainfall": 48.0, "ndvi": 0.42,
        "water_table_depth": 9.5, "nitrogen": 38.0, "phosphorus": 26.0,
        "potassium": 44.0, "soil_ph": 8.1, "soil_moisture": 22.0, "productivity": 0.58,
    },
}

# Nutrient status bands used by the rule-based recommendation engine.
NUTRIENT_BANDS: Dict[str, Tuple[float, float]] = {
    "nitrogen": (40.0, 120.0),
    "phosphorus": (20.0, 70.0),
    "potassium": (30.0, 110.0),
}

# --------------------------------------------------------------------------
# Model / training configuration
# --------------------------------------------------------------------------
TEST_SIZE: float = 0.20
CV_FOLDS: int = 5
PRIMARY_METRIC: str = "f1_macro"

MODEL_COMPARISON_ESTIMATORS: List[str] = [
    "LogisticRegression",
    "RandomForest",
    "GradientBoosting",
    "XGBoost",
]

# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
LOG_LEVEL: str = "INFO"
LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)-22s | %(message)s"
LOG_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"

# --------------------------------------------------------------------------
# Visual theme
# --------------------------------------------------------------------------
THEME: Dict[str, str] = {
    "primary": "#2E7D32",
    "primary_dark": "#1B5E20",
    "accent": "#66BB6A",
    "secondary": "#00897B",
    "surface": "#F5F7F3",
    "card": "#FFFFFF",
    "text": "#1F2A24",
    "muted": "#6B7A6F",
    "low": "#2E9E6B",
    "moderate": "#E8A33D",
    "high": "#D64545",
}

PLOTLY_TEMPLATE: str = "plotly_white"

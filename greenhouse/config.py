"""Configuration for the Autonomous Greenhouse Climate & Energy Arbitrage domain.

Everything the greenhouse engine needs to know that is *not* downloaded: the
site register, the zone/crop register, greenhouse envelope physics, energy and
emission constants, the 10 operator-facing parameters, and the optimizer setup.

All physical constants carry a citation-friendly note so the provenance of every
number can be defended.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple, TypedDict

from config import PROJECT_ROOT

# --------------------------------------------------------------------------
# Storage
# --------------------------------------------------------------------------
GH_ROOT: Path = PROJECT_ROOT / "data" / "greenhouse"
GH_RAW_DIR: Path = GH_ROOT / "raw"
GH_PROCESSED_DIR: Path = GH_ROOT / "processed"
GH_MODEL_DIR: Path = PROJECT_ROOT / "models" / "greenhouse"
GH_LOG_DIR: Path = PROJECT_ROOT / "logs"

for _directory in (GH_ROOT, GH_RAW_DIR, GH_PROCESSED_DIR, GH_MODEL_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

GH_MASTER_PATH: Path = GH_PROCESSED_DIR / "greenhouse_master.csv"
GH_BUNDLE_PATH: Path = GH_MODEL_DIR / "greenhouse_bundle.joblib"
GH_REPORT_PATH: Path = GH_MODEL_DIR / "greenhouse_report.json"

#: Simulation window. Two full calendar years of hourly resolution.
SIM_START: str = "2024-01-01"
SIM_END: str = "2025-12-31"
SIM_HOURS: int = 17_544

RANDOM_SEED: int = 42

# --------------------------------------------------------------------------
# Sites -- each mapped to its electricity bidding zone and crop mix
# --------------------------------------------------------------------------
class SiteSpec(TypedDict):
    label: str
    latitude: float
    longitude: float
    country: str
    bidding_zone: str
    generation_country: str
    currency: str
    climate: str
    note: str
    heating_dominated: bool


SITES: Dict[str, SiteSpec] = {
    "westland_nl": {
        "label": "Westland, Netherlands",
        "latitude": 52.00,
        "longitude": 4.30,
        "country": "NL",
        "bidding_zone": "NL",
        # The Energy-Charts generation endpoint keys on lowercase ISO-2 country,
        # while the price endpoint keys on the bidding zone. They are not
        # interchangeable and both silently fall back to Germany if wrong.
        "generation_country": "nl",
        "currency": "EUR",
        "climate": "Temperate maritime",
        "note": "World's largest contiguous greenhouse cluster, roughly 5,000 ha under glass.",
        "heating_dominated": True,
    },
    "almeria_es": {
        "label": "Almeria, Spain",
        "latitude": 36.75,
        "longitude": -2.47,
        "country": "ES",
        "bidding_zone": "ES",
        "generation_country": "es",
        "currency": "EUR",
        "climate": "Hot semi-arid",
        "note": "Europe's largest open greenhouse field, light-dominated with cooling demand.",
        "heating_dominated": False,
    },
}

SITE_IDS: List[str] = list(SITES.keys())

# --------------------------------------------------------------------------
# Zone and crop register
# --------------------------------------------------------------------------
class CropBiology(TypedDict):
    label: str
    t_base: float
    t_opt_lo: float
    t_opt_hi: float
    t_max: float
    dli_target: float
    vpd_lo: float
    vpd_hi: float
    co2_target: float
    ec_lo: float
    ec_hi: float
    ph_lo: float
    ph_hi: float
    cycle_days: int
    lue_fresh: float
    respiration_q10: float
    day_setpoint: float
    night_setpoint: float
    vent_setpoint: float
    market_ref_eur_kg: float
    lai_ref: float
    density_ref: float


#: ``lue_fresh`` (g fresh biomass per mol absorbed PAR under optimal conditions)
#: is the single calibration knob per crop. Values are set so that modelled
#: annual production lands within published Dutch/Spanish commercial benchmarks
#: for each crop; see README section "Model calibration".
CROPS: Dict[str, CropBiology] = {
    "tomato": {
        "label": "Tomato (high-wire)", "t_base": 10.0, "t_opt_lo": 20.0, "t_opt_hi": 26.0, "t_max": 34.0,
        "dli_target": 20.0, "vpd_lo": 0.8, "vpd_hi": 1.3, "co2_target": 900.0,
        "ec_lo": 2.4, "ec_hi": 3.6, "ph_lo": 5.5, "ph_hi": 6.2,
        "cycle_days": 90, "lue_fresh": 23.2, "respiration_q10": 2.1,
        "day_setpoint": 21.0, "night_setpoint": 18.0, "vent_setpoint": 26.0,
        "market_ref_eur_kg": 1.45, "lai_ref": 3.2, "density_ref": 2.5,
    },
    "cucumber": {
        "label": "Cucumber", "t_base": 11.0, "t_opt_lo": 21.0, "t_opt_hi": 27.0, "t_max": 35.0,
        "dli_target": 18.0, "vpd_lo": 0.8, "vpd_hi": 1.4, "co2_target": 850.0,
        "ec_lo": 2.0, "ec_hi": 3.2, "ph_lo": 5.5, "ph_hi": 6.2,
        "cycle_days": 70, "lue_fresh": 25.7, "respiration_q10": 2.1,
        "day_setpoint": 22.0, "night_setpoint": 19.0, "vent_setpoint": 27.0,
        "market_ref_eur_kg": 0.95, "lai_ref": 3.0, "density_ref": 2.0,
    },
    "sweet_pepper": {
        "label": "Sweet pepper", "t_base": 11.0, "t_opt_lo": 20.0, "t_opt_hi": 26.0, "t_max": 33.0,
        "dli_target": 18.0, "vpd_lo": 0.7, "vpd_hi": 1.2, "co2_target": 850.0,
        "ec_lo": 2.2, "ec_hi": 3.4, "ph_lo": 5.6, "ph_hi": 6.2,
        "cycle_days": 100, "lue_fresh": 11.6, "respiration_q10": 2.1,
        "day_setpoint": 21.0, "night_setpoint": 18.5, "vent_setpoint": 26.0,
        "market_ref_eur_kg": 1.85, "lai_ref": 3.0, "density_ref": 3.0,
    },
    "lettuce": {
        "label": "Leafy greens (lettuce)", "t_base": 4.0, "t_opt_lo": 15.0, "t_opt_hi": 22.0, "t_max": 28.0,
        "dli_target": 14.0, "vpd_lo": 0.5, "vpd_hi": 1.0, "co2_target": 1000.0,
        "ec_lo": 1.4, "ec_hi": 2.2, "ph_lo": 5.6, "ph_hi": 6.2,
        "cycle_days": 32, "lue_fresh": 42.7, "respiration_q10": 2.0,
        "day_setpoint": 18.0, "night_setpoint": 15.0, "vent_setpoint": 23.0,
        "market_ref_eur_kg": 2.30, "lai_ref": 1.2, "density_ref": 18.0,
    },
    "strawberry": {
        "label": "Strawberry (everbearer)", "t_base": 5.0, "t_opt_lo": 16.0, "t_opt_hi": 23.0, "t_max": 30.0,
        "dli_target": 16.0, "vpd_lo": 0.6, "vpd_hi": 1.2, "co2_target": 800.0,
        "ec_lo": 1.2, "ec_hi": 2.0, "ph_lo": 5.5, "ph_hi": 6.1,
        "cycle_days": 120, "lue_fresh": 9.5, "respiration_q10": 2.0,
        "day_setpoint": 19.0, "night_setpoint": 15.5, "vent_setpoint": 24.0,
        "market_ref_eur_kg": 3.60, "lai_ref": 1.5, "density_ref": 8.0,
    },
    "basil": {
        "label": "Herb mix (basil)", "t_base": 10.0, "t_opt_lo": 20.0, "t_opt_hi": 27.0, "t_max": 34.0,
        "dli_target": 16.0, "vpd_lo": 0.6, "vpd_hi": 1.1, "co2_target": 1100.0,
        "ec_lo": 1.6, "ec_hi": 2.6, "ph_lo": 5.6, "ph_hi": 6.4,
        "cycle_days": 35, "lue_fresh": 9.7, "respiration_q10": 2.2,
        "day_setpoint": 23.0, "night_setpoint": 19.5, "vent_setpoint": 28.0,
        "market_ref_eur_kg": 6.20, "lai_ref": 1.8, "density_ref": 30.0,
    },
}

CROP_NAMES: List[str] = list(CROPS.keys())


class ZoneSpec(TypedDict):
    label: str
    site_id: str
    crop: str
    floor_area_m2: float
    plant_density: float
    screen_available: bool
    lighting_type: str


def _zones_for_site(site_id: str, prefix: str) -> Dict[str, ZoneSpec]:
    """Six production zones per site, differing by crop, area and equipment."""
    return {
        f"{prefix}-01": {
            "label": f"{prefix}-01 Tomato Bay", "site_id": site_id, "crop": "tomato",
            "floor_area_m2": 4800.0, "plant_density": 2.5, "screen_available": True, "lighting_type": "LED",
        },
        f"{prefix}-02": {
            "label": f"{prefix}-02 Cucumber Bay", "site_id": site_id, "crop": "cucumber",
            "floor_area_m2": 4200.0, "plant_density": 2.0, "screen_available": True, "lighting_type": "LED",
        },
        f"{prefix}-03": {
            "label": f"{prefix}-03 Pepper Bay", "site_id": site_id, "crop": "sweet_pepper",
            "floor_area_m2": 3600.0, "plant_density": 3.0, "screen_available": True, "lighting_type": "HPS",
        },
        f"{prefix}-04": {
            "label": f"{prefix}-04 Lettuce Line", "site_id": site_id, "crop": "lettuce",
            "floor_area_m2": 2400.0, "plant_density": 18.0, "screen_available": False, "lighting_type": "LED",
        },
        f"{prefix}-05": {
            "label": f"{prefix}-05 Strawberry Bay", "site_id": site_id, "crop": "strawberry",
            "floor_area_m2": 3000.0, "plant_density": 8.0, "screen_available": True, "lighting_type": "LED",
        },
        f"{prefix}-06": {
            "label": f"{prefix}-06 Herb Line", "site_id": site_id, "crop": "basil",
            "floor_area_m2": 2000.0, "plant_density": 30.0, "screen_available": False, "lighting_type": "LED",
        },
    }


ZONES: Dict[str, ZoneSpec] = {
    **_zones_for_site("westland_nl", "NL"),
    **_zones_for_site("almeria_es", "ES"),
}
ZONE_IDS: List[str] = list(ZONES.keys())

# --------------------------------------------------------------------------
# Greenhouse envelope physics
# --------------------------------------------------------------------------
ENVELOPE: Dict[str, float] = {
    # Venlo-type glasshouse. U-values in W/(m2 K).
    "u_value_cover": 6.4,           # single glass
    "u_value_with_screen": 2.7,     # thermal screen deployed
    "cover_area_ratio": 1.38,       # roof + gable area per m2 floor
    # Effective thermal capacity including air, structure, crop and the upper
    # floor layer. This is what gives the house inertia: at ~300 kJ/m2K the open
    # loop time constant is roughly half an hour, which is what makes
    # pre-heating ahead of a tariff spike a real strategy rather than a fiction.
    "thermal_capacity_kj_m2k": 300.0,
    "infiltration_ach": 0.35,       # air changes per hour with vents closed
    "vent_ach_max": 45.0,           # air changes per hour with vents fully open
    "air_heat_capacity_kj_m3k": 1.225,
    "roof_height_m": 5.5,
    # Supplemental lighting
    "led_efficacy_umol_j": 3.0,
    "hps_efficacy_umol_j": 1.80,
    "led_ppfd_max": 160.0,          # umol/m2/s at full power (high-end hybrid install)
    "hps_ppfd_max": 185.0,
    "par_fraction_of_solar": 0.45,  # PAR is ~45 % of global horizontal irradiance
    "cover_transmission": 0.70,     # modern glasshouse with clean glass
    "solar_mol_per_mj": 4.57,       # converting MJ/m2 solar to mol PAR/m2
    # Heating
    "pipe_capacity_w_m2": 260.0,
    "boiler_efficiency": 0.95,
    "gas_energy_mj_m3": 35.17,
    # CO2 enrichment
    "co2_dosing_max_kg_m2_h": 0.012,
    "ambient_co2_ppm": 420.0,
    # Ventilation / humidity
    "latent_heat_kj_kg": 2450.0,
    # Canopy and psychrometrics
    "rho_air_kg_m3": 1.20,
    "atmospheric_pressure_kpa": 101.325,
    "canopy_conductance_g_m2_h_kpa": 260.0,   # full-canopy leaf conductance
    "canopy_extinction": 0.70,                # Beer-Lambert extinction coefficient
    "radiation_transpiration_share": 0.65,    # share of transpiration driven by light
    "screen_light_transmission": 0.56,        # light passing a deployed thermal screen
    "solar_absorption_share": 0.55,           # absorbed share of transmitted solar
    # Parasitic electrical load
    "overhead_w_m2": 8.0,                     # pumps, fans, controls, dehumidification
    "fan_fraction_of_lighting": 0.15,         # extra cooling load per W of lighting
}

#: Purchased CO2 when the boiler is not running, EUR per kg.
CO2_UNIT_COST: float = 0.16
#: Share of dosing demand met from recovered boiler flue gas while heating.
CO2_FLUE_RECOVERY: float = 0.85
#: Flue-gas CO2 yield, kg CO2 per m3 of natural gas burned.
KG_CO2_PER_M3_GAS: float = 1.80

# --------------------------------------------------------------------------
# Energy market and emissions
# --------------------------------------------------------------------------
class TariffSpec(TypedDict):
    label: str
    note: str


#: Grid and levy adder in EUR/MWh applied on top of the wholesale day-ahead price.
GRID_LEVY_EUR_MWH: float = 62.0
#: Imbalance / supplier margin as a fraction of the wholesale price.
SUPPLIER_MARKUP_FRACTION: float = 0.06
#: Natural gas price in EUR/m3 (TTF-linked reference).
GAS_PRICE_EUR_M3: float = 0.52
#: EU ETS allowance price in EUR per tonne of CO2 (2024-2025 reference).
ETS_PRICE_EUR_T: float = 68.0

#: Operational CO2 emission factors in kgCO2 per kWh, by Energy-Charts
#: production-type label. Values follow IPCC AR5 lifecycle medians for
#: combustion and near-zero lifecycle accounts for renewables and nuclear.
#:
#: The ``Others`` series is deliberately **absent**. It is an unclassified
#: residual bucket -- 34 % of reported Dutch generation -- that in the
#: Netherlands is dominated by distributed rooftop solar. Assigning it a
#: fossil factor would materially overstate Dutch carbon intensity, so it is
#: excluded from the calculation and reported separately as unclassified
#: coverage instead. See ``sources.derive_carbon_intensity``.
EMISSION_FACTORS_KG_PER_KWH: Dict[str, float] = {
    "Fossil brown coal / lignite": 1.100,
    "Fossil hard coal": 0.820,
    "Fossil oil": 0.650,
    "Fossil gas": 0.350,
    "Fossil coal-derived gas": 0.380,
    "Waste": 0.300,
    "Biomass": 0.230,
    "Geothermal": 0.000,
    "Hydro Run-of-River": 0.000,
    "Hydro water reservoir": 0.000,
    "Hydro pumped storage": 0.000,
    "Wind offshore": 0.000,
    "Wind onshore": 0.000,
    "Solar": 0.000,
    "Nuclear": 0.000,
}

# --------------------------------------------------------------------------
# Commodity futures (real, via Yahoo Finance)
# --------------------------------------------------------------------------
FUTURES_SYMBOLS: Dict[str, Dict[str, str]] = {
    "ZW=F": {"label": "CBOT Wheat", "unit": "US cents / bushel", "bushels_per_tonne": 36.7437},
    "ZC=F": {"label": "CBOT Corn", "unit": "US cents / bushel", "bushels_per_tonne": 39.3683},
    "ZS=F": {"label": "CBOT Soybean", "unit": "US cents / bushel", "bushels_per_tonne": 36.7437},
    "KE=F": {"label": "KC Hard Red Wheat", "unit": "US cents / bushel", "bushels_per_tonne": 36.7437},
    "SB=F": {"label": "ICE Sugar No.11", "unit": "US cents / lb", "bushels_per_tonne": 0.0},
}
FX_SYMBOL: str = "EURUSD=X"

# --------------------------------------------------------------------------
# The 10 operator-facing parameters
# --------------------------------------------------------------------------
class ParameterSpec(TypedDict):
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
    live: bool


PARAMETERS: Dict[str, ParameterSpec] = {
    "vpd": {
        "label": "Vapour Pressure Deficit", "unit": "kPa", "minimum": 0.15, "maximum": 3.20,
        "default": 1.05, "step": 0.01, "ideal_low": 0.75, "ideal_high": 1.30, "weight": 0.15,
        "decimals": 2, "live": True,
        "tooltip": "Air drying power. Below 0.5 kPa invites Botrytis; above 1.6 kPa stomata close and growth stalls.",
    },
    "dli": {
        "label": "Daily Light Integral", "unit": "mol/m2/d", "minimum": 2.0, "maximum": 38.0,
        "default": 18.0, "step": 0.1, "ideal_low": 14.0, "ideal_high": 24.0, "weight": 0.16,
        "decimals": 1, "live": True,
        "tooltip": "Total PAR delivered per day. This is the primary yield lever in a glasshouse.",
    },
    "co2": {
        "label": "Indoor CO2", "unit": "ppm", "minimum": 280.0, "maximum": 1800.0,
        "default": 880.0, "step": 10.0, "ideal_low": 750.0, "ideal_high": 1250.0, "weight": 0.11,
        "decimals": 0, "live": True,
        "tooltip": "Enrichment to 800-1200 ppm lifts photosynthesis 20-40 %. Below ambient, growth is carbon-limited.",
    },
    "root_ec": {
        "label": "Root-Zone EC", "unit": "mS/cm", "minimum": 0.4, "maximum": 6.5,
        "default": 2.9, "step": 0.05, "ideal_low": 2.2, "ideal_high": 3.6, "weight": 0.11,
        "decimals": 2, "live": False,
        "tooltip": "Nutrient solution conductivity. Too low starves the crop; too high causes osmotic root burn.",
    },
    "solution_ph": {
        "label": "Nutrient Solution pH", "unit": "pH", "minimum": 4.2, "maximum": 8.2,
        "default": 5.85, "step": 0.01, "ideal_low": 5.50, "ideal_high": 6.20, "weight": 0.10,
        "decimals": 2, "live": False,
        "tooltip": "Outside 5.5-6.2 the chelated micronutrients (Fe, Mn, Zn) precipitate out of solution.",
    },
    "harvest_window_days": {
        "label": "Target Harvest Window", "unit": "days", "minimum": 5.0, "maximum": 150.0,
        "default": 42.0, "step": 1.0, "ideal_low": 25.0, "ideal_high": 75.0, "weight": 0.06,
        "decimals": 0, "live": False,
        "tooltip": "Days until the delivery slot. A short window forces aggressive light and heat input.",
    },
    "tariff_rate": {
        "label": "Grid Tariff Rate", "unit": "EUR/MWh", "minimum": -80.0, "maximum": 650.0,
        "default": 92.0, "step": 1.0, "ideal_low": -20.0, "ideal_high": 90.0, "weight": 0.09,
        "decimals": 1, "live": True,
        "tooltip": "Hourly day-ahead wholesale price plus levies. Negative prices mean you are paid to consume.",
    },
    "exterior_solar_index": {
        "label": "Exterior Solar Radiation", "unit": "W/m2", "minimum": 0.0, "maximum": 1000.0,
        "default": 320.0, "step": 5.0, "ideal_low": 150.0, "ideal_high": 750.0, "weight": 0.08,
        "decimals": 0, "live": True,
        "tooltip": "Global horizontal irradiance outside the glass. Drives free solar gain and heat load.",
    },
    "curtain_deployment": {
        "label": "Thermal Curtain Deployment", "unit": "%", "minimum": 0.0, "maximum": 100.0,
        "default": 45.0, "step": 1.0, "ideal_low": 30.0, "ideal_high": 80.0, "weight": 0.07,
        "decimals": 0, "live": False,
        "tooltip": "Screen closure. Cuts heat loss ~60 % but also blocks 30-50 % of incoming light.",
    },
    "crop_strain_density": {
        "label": "Crop Strain Density", "unit": "plants/m2", "minimum": 0.5, "maximum": 35.0,
        "default": 3.0, "step": 0.1, "ideal_low": 2.0, "ideal_high": 12.0, "weight": 0.07,
        "decimals": 1, "live": False,
        "tooltip": "Planting density. More plants per m2 raise yield per m2 but accelerate leaf-area saturation.",
    },
}

PARAMETER_NAMES: List[str] = list(PARAMETERS.keys())

# --------------------------------------------------------------------------
# Optimizer setup
# --------------------------------------------------------------------------
OPTIMISER_HORIZON_HOURS: int = 24
OPTIMISER_BLOCKS: int = 4                     # 6-hour control blocks
OPTIMISER_CONTROL_VARS: List[str] = [
    "heating_setpoint", "lighting_fraction", "co2_fraction", "curtain_fraction",
]
OPTIMISER_N_VARIABLES: int = OPTIMISER_BLOCKS * len(OPTIMISER_CONTROL_VARS)

CONTROL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "heating_setpoint": (12.0, 26.0),
    "lighting_fraction": (0.0, 1.0),
    "co2_fraction": (0.0, 1.0),
    "curtain_fraction": (0.0, 1.0),
}

#: Baseline control policy used for comparison -- a conventional fixed schedule
#: that ignores price: heat to a constant setpoint and run lights on a fixed
#: photoperiod whenever exterior light is low.
BASELINE_CONTROLS: Dict[str, float] = {
    "heating_setpoint": 20.5,
    "lighting_fraction": 0.75,
    "co2_fraction": 0.55,
    "curtain_fraction": 0.35,
}

#: Objective in EUR per m2 per day:
#:     margin = biomass_growth * produce_price - electricity - heat - co2 - ets
OBJECTIVE_WEIGHTS: Dict[str, float] = {
    "revenue": 1.0,
    "electricity": -1.0,
    "heat": -1.0,
    "co2": -1.0,
    "carbon": -0.0,   # carbon price applied separately in carbon-aware mode
}

#: Share of modelled potential growth that reaches saleable grade. The physics
#: model carries no disease, pest or labour losses, so it represents *potential*
#: production; this factor converts it to attainable commercial yield.
HARVESTABLE_FRACTION: float = 0.90

#: Pass-through of the real commodity futures index onto greenhouse produce
#: prices. Produce prices are only loosely coupled to grain futures, so the
#: index modulates the price level rather than setting it.
PRODUCE_PRICE_PASSTHROUGH: float = 0.35

#: Weight on grid carbon intensity (kg CO2/kWh) in EUR per kg, applied when the
#: operator enables carbon-aware dispatch.
CARBON_AWARE_PRICE_EUR_PER_T: float = 68.0

#: Stress classes for the climate diagnostic head.
STRESS_CLASSES: List[str] = ["Optimal", "Watch", "Intervention"]
STRESS_THRESHOLDS: Tuple[float, float] = (0.22, 0.45)

#: Supervised learning targets produced by the pipeline.
TARGET_COLUMNS: List[str] = [
    "climate_stress_class", "daily_energy_cost_eur_m2", "daily_biomass_g_m2", "daily_margin_eur_m2",
]

OUTPUT_DIR: Path = PROJECT_ROOT / "reports" / "greenhouse"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

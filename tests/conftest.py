"""Shared pytest fixtures for the AgroTech engine test-suite."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loader import DATASET_SPECS, clean_dataset  # noqa: E402
from data_loader import (  # noqa: E402
    generate_crop_yield,
    generate_pest_incidence,
    generate_satellite_ndvi,
    generate_soil_metrics,
    generate_water_table,
    generate_weather_telemetry,
)

SMALL_FIELDS = 500


@pytest.fixture(scope="session")
def raw_sources() -> Dict[str, pd.DataFrame]:
    """A small, deterministic population of all six synthetic sources."""
    return {
        "soil_metrics": generate_soil_metrics(SMALL_FIELDS),
        "weather_telemetry": generate_weather_telemetry(SMALL_FIELDS),
        "satellite_ndvi": generate_satellite_ndvi(SMALL_FIELDS),
        "water_table": generate_water_table(SMALL_FIELDS),
        "crop_yield": generate_crop_yield(),
        "pest_incidence": generate_pest_incidence(),
    }


@pytest.fixture(scope="session")
def cleaned_sources(raw_sources: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """The raw sources after the validation/cleaning pipeline."""
    return {
        name: clean_dataset(name, frame)[0]
        for name, frame in raw_sources.items()
    }


@pytest.fixture(scope="session")
def field_frame(cleaned_sources: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The four field-level sources merged into the field register."""
    from data_processor import merge_field_sources

    return merge_field_sources(cleaned_sources)


@pytest.fixture(scope="session")
def master_dataset(cleaned_sources: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """A small master dataset built through the real merge + target pipeline."""
    from data_processor import prepare_master_dataset

    return prepare_master_dataset(cleaned_sources, seed=42)


@pytest.fixture(scope="session")
def trained_bundle(master_dataset: pd.DataFrame):
    """A bundle trained on the small master dataset (fast, 3-fold CV)."""
    from model import train_all_models

    return train_all_models(master_dataset, quick=True)


@pytest.fixture(scope="session")
def dataset_specs():
    return DATASET_SPECS

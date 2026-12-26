"""Multi-source assembly for the greenhouse domain.

Two grains are produced:

``build_hourly_frame``
    The merged hourly table: real exterior weather + real day-ahead price + real
    grid carbon + real generation mix + real commodity futures, joined on a
    common UTC hour index. This is the "six datasets merged" artefact, and every
    column is traceable through the provenance registry.

``build_daily_dataset``
    The modelled daily table: the physics simulator run against that merged
    frame for every zone, aggregated to zone-days with energy, exhaust, growth
    and gross margin. This is what the analytics and the stress classifier are
    fitted on.

Caching is deliberately aggressive: the full two-year simulation across six
zones takes several seconds, and every dashboard rerun would otherwise pay for
it.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from core.provenance import ORIGIN_DERIVED, ORIGIN_MODELLED, Provenance, ProvenanceRegistry
from greenhouse.config import SIM_END, SIM_START, SITES, ZONES
from greenhouse.economics import commodity_index
from greenhouse.physics import (
    baseline_controls,
    climate_stress_components,
    climate_stress_score,
    simulate,
    stress_to_class,
    summarise_daily,
)
from greenhouse.sources import build_source_bundle

_CACHE: Dict[str, object] = {}


def load_sources(force: bool = False) -> Tuple[Dict[str, pd.DataFrame], ProvenanceRegistry]:
    """Real feeds plus their provenance registry (disk-cached upstream)."""
    key = f"sources::{force}"
    if key not in _CACHE:
        _CACHE[key] = build_source_bundle(force=force)
    return _CACHE[key]  # type: ignore[return-value]


def zone_ids_for(site_id: str) -> List[str]:
    return [zone_id for zone_id, spec in ZONES.items() if spec["site_id"] == site_id]


def build_hourly_frame(site_id: str) -> pd.DataFrame:
    """Merge every real feed onto the hourly UTC index for one site."""
    key = f"hourly::{site_id}"
    if key in _CACHE:
        return _CACHE[key]  # type: ignore[return-value]

    frames, registry = load_sources()
    site = SITES[site_id]
    zone_country = site["generation_country"]

    weather = frames[f"exterior_weather::{site_id}"].copy()
    merged = weather.copy()

    prices = frames[f"grid_prices::{site['bidding_zone']}"]
    merged = merged.merge(
        prices.rename(columns={"price_eur_mwh": "price_eur_mwh"}),
        on="time", how="left",
    )

    carbon = frames[f"grid_carbon::{site['bidding_zone']}"].drop(columns=["carbon_coverage"], errors="ignore")
    merged = merged.merge(carbon, on="time", how="left")

    generation = frames[f"generation_mix::{zone_country}"]
    keep = ["time", "renewable_share", "total_generation_mw"]
    merged = merged.merge(generation[[c for c in keep if c in generation.columns]], on="time", how="left")

    # Daily futures and FX are forward-filled onto the hourly index: they are
    # settlement prices, so holding the last close is the correct join.
    futures = frames["crop_futures"].copy()
    index = commodity_index(futures)
    if not index.empty:
        daily = pd.DataFrame({"date": index.index.normalize(), "commodity_index": index.to_numpy()})
        daily = daily.drop_duplicates(subset="date", keep="last").sort_values("date")
        merged["date"] = pd.to_datetime(merged["time"]).dt.tz_convert("UTC").dt.normalize().dt.tz_localize(None)
        merged = merged.merge(daily, on="date", how="left")
        merged["commodity_index"] = merged["commodity_index"].ffill().bfill()
        merged = merged.drop(columns=["date"])

    merged["vpd_out"] = _outdoor_vpd(merged["temperature_2m"].to_numpy(), merged["relative_humidity_2m"].to_numpy())

    registry.register(Provenance(
        dataset=f"hourly_merged__{site_id}", origin=ORIGIN_DERIVED,
        source_name="Join of exterior weather, day-ahead price, grid carbon, generation and futures",
        licence="CC BY 4.0 (Energy-Charts, Open-Meteo)", rows=len(merged),
        coverage=f"{SIM_START} to {SIM_END}", resolution="hourly",
        notes="Derived join on the UTC hour index; vpd_out is computed from temperature and RH.",
    ))
    _CACHE[key] = merged
    return merged


def _outdoor_vpd(temperature_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    es = 0.6108 * np.exp(17.27 * temperature_c / (temperature_c + 237.3))
    return np.clip(es * (1.0 - np.clip(rh_pct, 0, 100) / 100.0), 0.0, None)


def build_daily_dataset(site_id: str, with_stress: bool = True) -> pd.DataFrame:
    """Simulate the baseline policy and aggregate to zone-days with economics."""
    key = f"daily::{site_id}::{with_stress}"
    if key in _CACHE:
        return _CACHE[key]  # type: ignore[return-value]

    hourly = build_hourly_frame(site_id)
    zones = zone_ids_for(site_id)
    hours = pd.to_datetime(hourly["time"]).dt.hour.to_numpy()
    controls = baseline_controls(zones, hours, site_id, solar=hourly["shortwave_radiation"].to_numpy())
    simulated = simulate(hourly, zones, controls, site_id)
    daily = summarise_daily(simulated)

    # Attach the market context for each zone-day.
    market = hourly.copy()
    market["date"] = pd.to_datetime(market["time"]).dt.tz_convert("UTC").dt.normalize().dt.tz_localize(None)
    market_daily = market.groupby("date", observed=True).agg(
        price_mean=("price_eur_mwh", "mean"), price_max=("price_eur_mwh", "max"),
        price_min=("price_eur_mwh", "min"), price_std=("price_eur_mwh", "std"),
        negative_hours=("price_eur_mwh", lambda s: float((s < 0).sum())),
        co2_mean=("grid_co2_g_kwh", "mean"),
        renewable_share=("renewable_share", "mean"),
        commodity_index=("commodity_index", "mean"),
    ).reset_index()
    daily = daily.merge(market_daily, on="date", how="left")

    if with_stress:
        from greenhouse.config import CROPS
        components_by_zone = {}
        for crop in daily["crop"].unique():
            band = CROPS[crop]
            mask = daily["crop"] == crop
            ec = np.full(mask.sum(), (band["ec_lo"] + band["ec_hi"]) / 2.0)
            ph = np.full(mask.sum(), (band["ph_lo"] + band["ph_hi"]) / 2.0)
            comp = climate_stress_components(
                daily.loc[mask, "vpd_in_mean"].to_numpy(), daily.loc[mask, "dli"].to_numpy(),
                daily.loc[mask, "co2_in_mean"].to_numpy(), ec, ph,
            )
            components_by_zone[crop] = climate_stress_score(comp)
        score = np.empty(len(daily))
        for crop, values in components_by_zone.items():
            score[(daily["crop"] == crop).to_numpy()] = values
        daily["climate_stress_score"] = score
        daily["climate_stress_class"] = stress_to_class(score)

    _CACHE[key] = daily
    return daily


def clear_cache() -> None:
    _CACHE.clear()


def provenance_frame(registry: Optional[ProvenanceRegistry] = None) -> pd.DataFrame:
    """Provenance of every registered dataset, including the modelled outputs."""
    if registry is None:
        _, registry = load_sources()
    registry.register(Provenance(
        dataset="greenhouse_hourly", origin=ORIGIN_MODELLED,
        source_name="Physics simulator: energy + vapour + CO2 balance, crop growth",
        licence="n/a", rows=0, coverage=f"{SIM_START} to {SIM_END}", resolution="hourly",
        notes="Interior climate, actuator loads and biomass. Simulated, not instrumented.",
    ))
    return registry.as_frame()


__all__ = [
    "load_sources",
    "build_hourly_frame",
    "build_daily_dataset",
    "provenance_frame",
    "zone_ids_for",
    "clear_cache",
]

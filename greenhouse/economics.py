"""Economics: tariffs, revenue, carbon accounting and the gross-margin objective.

The greenhouse engine's whole premise is that energy price dictates the optimal
biological setpoint, so this module is where the two meet.

Every price here is either **real** or explicitly documented:

* electricity is the real hourly day-ahead wholesale price, plus a documented
  grid/levy adder and supplier markup;
* gas is a documented TTF-linked reference, with the EU ETS allowance price
  applied to combustion emissions;
* produce prices are a **documented reference level** modulated by the *real*
  commodity futures index -- because there is no tradeable futures contract for
  greenhouse tomatoes, and pretending otherwise would be dishonest.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from greenhouse.config import (
    CROPS,
    ETS_PRICE_EUR_T,
    GAS_PRICE_EUR_M3,
    GRID_LEVY_EUR_MWH,
    KG_CO2_PER_M3_GAS,
    PRODUCE_PRICE_PASSTHROUGH,
    SUPPLIER_MARKUP_FRACTION,
)


def electricity_price_eur_kwh(wholesale_eur_mwh: np.ndarray) -> np.ndarray:
    """All-in electricity cost in EUR/kWh from the wholesale day-ahead price.

    Adds the grid and levy adder plus a supplier markup, so the model is charged
    what a grower actually pays rather than the raw exchange price. Negative
    wholesale prices therefore remain negative but are partly absorbed by the
    levies -- which is exactly how a real supply contract behaves.
    """
    wholesale = np.asarray(wholesale_eur_mwh, dtype=float)
    with_markup = wholesale * (1.0 + SUPPLIER_MARKUP_FRACTION)
    all_in_eur_mwh = with_markup + GRID_LEVY_EUR_MWH
    return all_in_eur_mwh / 1000.0


def gas_cost_eur_m3(gas_m3: float, ets_price_eur_t: float = ETS_PRICE_EUR_T) -> float:
    """Gas cost including the EU ETS allowance on combustion emissions."""
    return gas_m3 * (GAS_PRICE_EUR_M3 + KG_CO2_PER_M3_GAS / 1000.0 * ets_price_eur_t)


def commodity_index(futures: pd.DataFrame) -> pd.Series:
    """Base-normalised, equal-weighted index of the real commodity futures basket.

    Each contract is divided by its own period mean so that contracts quoted in
    different units (cents per bushel, cents per pound) contribute equally. The
    index has a long-run mean of roughly 1.0.
    """
    frame = futures.copy()
    if "time" in frame.columns:
        frame = frame.set_index(pd.to_datetime(frame["time"]))
    frame = frame.drop(columns=[c for c in ("time",) if c in frame.columns], errors="ignore")
    frame = frame.apply(pd.to_numeric, errors="coerce").dropna(how="all")
    if frame.empty:
        return pd.Series(dtype=float, name="commodity_index")
    normalised = frame.divide(frame.mean(), axis=1)
    index = normalised.mean(axis=1)
    index.name = "commodity_index"
    return index


def produce_price_eur_kg(crop: str, index_value: float = 1.0) -> float:
    """Saleable produce price for a greenhouse crop in EUR/kg.

    The *level* is a documented reference from commercial Dutch/Spanish auction
    ranges; the *dynamics* come from the real futures index with a damped
    pass-through, because greenhouse produce is only loosely coupled to grain
    markets.
    """
    reference = CROPS[crop]["market_ref_eur_kg"]
    return reference * (1.0 - PRODUCE_PRICE_PASSTHROUGH + PRODUCE_PRICE_PASSTHROUGH * float(index_value))


def annual_summary(daily: pd.DataFrame, years: Optional[int] = None) -> pd.DataFrame:
    """Aggregate zone-day economics to per-crop annual totals.

    ``daily`` carries the column names produced by
    :func:`greenhouse.optimizer.score_candidates`, so there is exactly one
    implementation of the cost calculation in the codebase.
    """
    frame = daily.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    if years is None:
        years = max(frame["date"].dt.year.nunique(), 1)

    grouped = (
        frame.groupby("crop", observed=True)
        .agg(
            zone_days=("date", "count"),
            revenue=("revenue_eur_m2", "sum"),
            electricity=("electricity_cost_eur_m2", "sum"),
            heat=("heat_cost_eur_m2", "sum"),
            co2=("co2_cost_eur_m2", "sum"),
            carbon_kg=("carbon_kg_m2", "sum"),
            margin=("margin_eur_m2", "sum"),
            kwh=("electricity_kwh_m2", "sum"),
            gas=("gas_m3_m2", "sum"),
            dli=("dli", "mean"),
            t_in=("t_in_mean", "mean"),
            vpd=("vpd_in_mean", "mean"),
            co2_ppm=("co2_in_mean", "mean"),
        )
        .reset_index()
    )
    zones_per_crop = frame.groupby("crop", observed=True)["zone_id"].nunique()
    divisor = years * grouped["crop"].map(zones_per_crop).astype(float)
    for column in ("revenue", "electricity", "heat", "co2", "margin", "kwh", "gas", "carbon_kg"):
        grouped[f"{column}_per_zone_year"] = grouped[column] / divisor
    return grouped


__all__ = [
    "electricity_price_eur_kwh",
    "gas_cost_eur_m3",
    "commodity_index",
    "produce_price_eur_kg",
    "annual_summary",
    "KG_CO2_PER_M3_GAS",
]

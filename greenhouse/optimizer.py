"""The economic profitability optimisation loop.

This is the engine's differentiator: instead of holding a biological setpoint and
paying whatever the grid asks, it searches for the hour-by-hour heating, lighting,
CO2 and screen schedule that maximises **gross margin** -- crop revenue net of
electricity, gas and carbon -- over a planning day.

Objective
---------
    maximise   revenue(growth) - electricity(load profile, hourly price)
                                - gas(heat demand) - CO2 - carbon

subject to the crop's biological envelope, enforced by the simulator's own
response functions rather than by hard constraints: pushing temperature, VPD or
CO2 outside the viable band reduces modelled growth, so the optimiser is punished
economically for biological damage instead of being handed a rule it can game.

Why the search is fast
----------------------
The physics simulator already vectorises over zones, so the optimiser expands the
zone axis into a *population* of candidate schedules: an entire generation of
candidates is scored in one pass. As a result a full 24-hour, 16-variable search
converges in well under a second, which is what makes it usable in an interactive
dashboard.

Two dispatch modes
------------------
``price``          minimises cash cost only.
``carbon_aware``   additionally prices grid carbon intensity at the operator's
                   chosen shadow price, which shifts load away from dirty hours
                   even when they are cheap.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from greenhouse.config import (
    CONTROL_BOUNDS,
    OPTIMISER_BLOCKS,
    OPTIMISER_CONTROL_VARS,
    ZONES,
)
from greenhouse.economics import (
    KG_CO2_PER_M3_GAS,
    produce_price_eur_kg,
)
from greenhouse.physics import (
    baseline_controls,
    blocks_to_controls,
    lighting_mask_for,
    simulate,
)
# Economic constants the inner objective needs, hoisted so the hot loop does no
# attribute lookups.
from greenhouse.config import (  # noqa: E402
    CO2_FLUE_RECOVERY,
    CO2_UNIT_COST,
    ETS_PRICE_EUR_T,
    GAS_PRICE_EUR_M3,
    GRID_LEVY_EUR_MWH,
    HARVESTABLE_FRACTION,
    SUPPLIER_MARKUP_FRACTION,
)

CONTROL_ORDER: List[str] = list(OPTIMISER_CONTROL_VARS)
LOWER_BOUNDS = np.array([CONTROL_BOUNDS[name][0] for name in CONTROL_ORDER], dtype=float)
UPPER_BOUNDS = np.array([CONTROL_BOUNDS[name][1] for name in CONTROL_ORDER], dtype=float)


@dataclass
class OptimisationResult:
    """Outcome of one planning-day optimisation for one zone."""

    zone_id: str
    crop: str
    date: str
    dispatch_mode: str
    baseline_controls: np.ndarray
    optimised_controls: np.ndarray
    baseline: Dict[str, float]
    optimised: Dict[str, float]
    solver_success: bool
    solver_message: str
    n_evaluations: int
    solve_seconds: float
    price_profile: np.ndarray = field(default_factory=lambda: np.array([]))
    carbon_profile: np.ndarray = field(default_factory=lambda: np.array([]))
    baseline_hourly: Optional[pd.DataFrame] = None
    optimised_hourly: Optional[pd.DataFrame] = None

    @property
    def margin_gain(self) -> float:
        return self.optimised["margin_eur_m2"] - self.baseline["margin_eur_m2"]

    @property
    def margin_gain_pct(self) -> float:
        base = self.baseline["margin_eur_m2"]
        return 100.0 * self.margin_gain / abs(base) if abs(base) > 1e-9 else 0.0

    @property
    def energy_gain_pct(self) -> float:
        base = self.baseline["electricity_cost_eur_m2"] + self.baseline["heat_cost_eur_m2"]
        now = self.optimised["electricity_cost_eur_m2"] + self.optimised["heat_cost_eur_m2"]
        return 100.0 * (base - now) / base if base > 1e-9 else 0.0

    def summary_rows(self) -> List[Dict[str, object]]:
        keys = [
            ("Growth (g/m2)", "growth_g_m2", 2),
            ("Saleable yield (kg/m2)", "harvestable_kg_m2", 4),
            ("Revenue (EUR/m2)", "revenue_eur_m2", 4),
            ("Electricity (EUR/m2)", "electricity_cost_eur_m2", 4),
            ("Heat (EUR/m2)", "heat_cost_eur_m2", 4),
            ("CO2 (EUR/m2)", "co2_cost_eur_m2", 4),
            ("Carbon (kg/m2)", "carbon_kg_m2", 4),
            ("Gross margin (EUR/m2)", "margin_eur_m2", 4),
        ]
        return [
            {
                "Metric": label,
                "Baseline": round(self.baseline.get(key, float("nan")), digits),
                "Optimised": round(self.optimised.get(key, float("nan")), digits),
                "Delta": round(self.optimised.get(key, 0.0) - self.baseline.get(key, 0.0), digits),
            }
            for label, key, digits in keys
        ]


# ==========================================================================
# Inner objective
# ==========================================================================
def _price_kwh(wholesale_eur_mwh: np.ndarray) -> np.ndarray:
    """All-in EUR/kWh from the wholesale price, matching economics.py."""
    return (np.asarray(wholesale_eur_mwh, dtype=float) * (1.0 + SUPPLIER_MARKUP_FRACTION)
            + GRID_LEVY_EUR_MWH) / 1000.0


def _cost_from_profile(
    electric_w_m2: np.ndarray,
    price_kwh: np.ndarray,
    carbon_g_kwh: Optional[np.ndarray],
    carbon_price_eur_t: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Time-weighted electricity cost and embodied carbon per candidate.

    Charging the hour-by-hour profile is the whole point: two schedules that draw
    the same total kWh from the same greenhouse have different cash costs if one
    concentrates its load in cheap hours.
    """
    kwh = electric_w_m2 / 1000.0                                    # (S, T)
    cost = kwh @ price_kwh
    if carbon_g_kwh is not None and np.size(carbon_g_kwh):
        carbon_kg = (kwh * (np.asarray(carbon_g_kwh, dtype=float) / 1000.0)).sum(axis=1)
    else:
        carbon_kg = np.zeros(electric_w_m2.shape[0])
    return cost, carbon_kg * (carbon_price_eur_t / 1000.0)


def _as_candidate_matrix(schedules: np.ndarray, n_variables: int) -> np.ndarray:
    """Normalise a candidate batch to shape ``(n_candidates, n_variables)``.

    ``scipy.optimize.differential_evolution`` with ``vectorized=True`` hands the
    objective the population **transposed** as ``(n_variables, n_candidates)``,
    while its ``polish`` step passes a single 1-D vector. Both are normalised
    here so the rest of the scoring path sees one orientation.
    """
    array = np.asarray(schedules, dtype=float)
    if array.ndim == 1:
        return array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError(f"expected a 1-D or 2-D candidate array, got shape {array.shape}")
    if array.shape[1] != n_variables and array.shape[0] == n_variables:
        return array.T
    return array


def score_candidates(
    schedules: np.ndarray,
    weather_day: pd.DataFrame,
    zone_id: str,
    hours: np.ndarray,
    lighting_mask: np.ndarray,
    price_kwh: np.ndarray,
    carbon_g_kwh: Optional[np.ndarray],
    price_eur_kg: float,
    carbon_price_eur_t: float,
    return_breakdown: bool = False,
):
    """Score a batch of candidate schedules; one simulator pass for the batch.

    ``schedules`` has shape ``(n_candidates, n_variables)``. Returns the margin
    per candidate, or a full breakdown dict when ``return_breakdown`` is set.
    """
    schedules = _as_candidate_matrix(schedules, OPTIMISER_BLOCKS * len(CONTROL_ORDER))
    n_candidates = schedules.shape[0]
    blocks = schedules.reshape(n_candidates, OPTIMISER_BLOCKS, len(CONTROL_ORDER))

    controls = blocks_to_controls(blocks, n_candidates, len(weather_day), hours, lighting_mask)
    zone_id_array = [zone_id] * n_candidates
    density = np.full(n_candidates, float(ZONES[zone_id]["plant_density"]))

    totals = simulate(
        weather_day, zone_id_array, controls, ZONES[zone_id]["site_id"],
        plant_density=density, totals_only=True,
    )

    growth = totals["growth_g_m2"]
    gas = totals["gas_m3_m2"]
    co2_dosed = totals["co2_dosed_kg_m2"]

    electric_cost, carbon_cost = _cost_from_profile(
        totals["electric_w_m2"], price_kwh, carbon_g_kwh, carbon_price_eur_t
    )
    gas_cost = gas * (GAS_PRICE_EUR_M3 + KG_CO2_PER_M3_GAS / 1000.0 * ETS_PRICE_EUR_T)
    purchased_co2 = np.clip(co2_dosed - gas * KG_CO2_PER_M3_GAS * CO2_FLUE_RECOVERY, 0.0, None)
    co2_cost = purchased_co2 * CO2_UNIT_COST

    revenue = growth * HARVESTABLE_FRACTION / 1000.0 * price_eur_kg
    margin = revenue - electric_cost - gas_cost - co2_cost - carbon_cost

    if not return_breakdown:
        return margin

    return {
        "margin_eur_m2": margin,
        "revenue_eur_m2": revenue,
        "electricity_cost_eur_m2": electric_cost,
        "heat_cost_eur_m2": gas_cost,
        "co2_cost_eur_m2": co2_cost,
        "carbon_cost_eur_m2": carbon_cost,
        "carbon_kg_m2": (totals["electric_w_m2"] / 1000.0
                         * (np.asarray(carbon_g_kwh, dtype=float) / 1000.0 if carbon_g_kwh is not None and np.size(carbon_g_kwh) else 0.0)
                         ).sum(axis=1),
        "growth_g_m2": growth,
        "harvestable_kg_m2": growth * HARVESTABLE_FRACTION / 1000.0,
        "electricity_kwh_m2": totals["electric_kwh_m2"],
        "gas_m3_m2": gas,
        "dli": totals["dli"],
        "t_in_mean": totals["t_in_mean"],
        "vpd_in_mean": totals["vpd_in_mean"],
        "co2_in_mean": totals["co2_in_mean"],
        "vpd_stress_hours": totals["vpd_stress_hours"],
        "t_in": totals["t_in"],
        "vpd_in": totals["vpd_in"],
        "electric_w_m2": totals["electric_w_m2"],
    }


def _flatten(breakdown: Dict[str, np.ndarray], index: int = 0) -> Dict[str, float]:
    """Pull one candidate's scalar metrics out of a batch breakdown."""
    scalars = {}
    for key, value in breakdown.items():
        array = np.asarray(value)
        if array.ndim == 1:
            scalars[key] = float(array[index])
    return scalars


# ==========================================================================
# The optimiser
# ==========================================================================
def optimise_day(
    weather_day: pd.DataFrame,
    zone_id: str,
    date: str,
    price_eur_mwh: np.ndarray,
    carbon_g_kwh: Optional[np.ndarray] = None,
    commodity_index_value: float = 1.0,
    dispatch_mode: str = "price",
    carbon_price_eur_t: float = 68.0,
    max_iterations: int = 25,
    population_size: int = 8,
    seed: int = 7,
    baseline_schedule: Optional[np.ndarray] = None,
) -> OptimisationResult:
    """Find the margin-maximising control schedule for one zone on one day.

    Search budget is deliberately modest. The objective is smooth and only
    16-dimensional, and the dashboard needs a sub-second answer, so a large
    population would buy accuracy the operator cannot perceive at a cost they
    certainly can.
    """
    started = time.perf_counter()
    weather_day = weather_day.reset_index(drop=True)
    hours = pd.to_datetime(weather_day["time"]).dt.hour.to_numpy()
    zone = ZONES[zone_id]
    crop = zone["crop"]
    lighting_mask = lighting_mask_for(zone["site_id"], hours)

    price_kwh = _price_kwh(price_eur_mwh)
    effective_carbon_price = carbon_price_eur_t if dispatch_mode == "carbon_aware" else 0.0
    produce_price = produce_price_eur_kg(crop, commodity_index_value)

    def objective(schedules: np.ndarray) -> np.ndarray:
        # differential_evolution minimises, so the negative margin is returned.
        return -score_candidates(
            schedules, weather_day, zone_id, hours, lighting_mask,
            price_kwh, carbon_g_kwh, produce_price, effective_carbon_price,
        )

    if baseline_schedule is None:
        reference = baseline_controls(
            [zone_id], hours, zone["site_id"], solar=weather_day["shortwave_radiation"].to_numpy()
        )
        baseline_array = np.stack([
            reference.heating_setpoint[0], reference.lighting_fraction[0],
            reference.co2_fraction[0], reference.curtain_fraction[0],
        ], axis=-1)
    else:
        baseline_array = np.asarray(baseline_schedule, dtype=float)

    baseline_blocked = _block_average(baseline_array, OPTIMISER_BLOCKS)

    bounds = list(zip(LOWER_BOUNDS, UPPER_BOUNDS)) * OPTIMISER_BLOCKS
    result = differential_evolution(
        objective,
        bounds=bounds,
        maxiter=max_iterations,
        popsize=population_size,
        tol=1e-3,
        mutation=(0.4, 1.0),
        recombination=0.7,
        seed=seed,
        polish=False,
        vectorized=True,
        workers=1,
        init="sobol",
    )

    optimised_controls = np.clip(result.x, np.tile(LOWER_BOUNDS, OPTIMISER_BLOCKS),
                                np.tile(UPPER_BOUNDS, OPTIMISER_BLOCKS))

    best = score_candidates(
        optimised_controls[None, :], weather_day, zone_id, hours, lighting_mask,
        price_kwh, carbon_g_kwh, produce_price, effective_carbon_price, return_breakdown=True,
    )
    baseline = score_candidates(
        baseline_blocked.reshape(1, -1), weather_day, zone_id, hours, lighting_mask,
        price_kwh, carbon_g_kwh, produce_price, effective_carbon_price, return_breakdown=True,
    )

    return OptimisationResult(
        zone_id=zone_id,
        crop=crop,
        date=date,
        dispatch_mode=dispatch_mode,
        baseline_controls=baseline_blocked,
        optimised_controls=optimised_controls.reshape(OPTIMISER_BLOCKS, len(CONTROL_ORDER)),
        baseline=_flatten(baseline),
        optimised=_flatten(best),
        solver_success=bool(result.success),
        solver_message=str(result.message),
        n_evaluations=int(result.nfev),
        solve_seconds=time.perf_counter() - started,
        price_profile=np.asarray(price_eur_mwh, dtype=float),
        carbon_profile=np.asarray(carbon_g_kwh, dtype=float) if carbon_g_kwh is not None else np.array([]),
        baseline_hourly=_hourly_frame(weather_day, baseline, hours, price_kwh),
        optimised_hourly=_hourly_frame(weather_day, best, hours, price_kwh),
    )


def _block_average(per_hour: np.ndarray, n_blocks: int) -> np.ndarray:
    """Average a per-hour control trajectory down to block resolution."""
    n_steps = per_hour.shape[0]
    edges = np.linspace(0, n_steps, n_blocks + 1).astype(int)
    return np.stack([per_hour[a:b].mean(axis=0) for a, b in zip(edges[:-1], edges[1:])])


def _hourly_frame(
    weather_day: pd.DataFrame, breakdown: Dict[str, np.ndarray], hours: np.ndarray, price_kwh: np.ndarray
) -> pd.DataFrame:
    """Per-hour view of one candidate, for the dashboard dispatch chart."""
    return pd.DataFrame({
        "time": pd.to_datetime(weather_day["time"]).dt.tz_convert("UTC"),
        "hour": hours,
        "t_out": weather_day["temperature_2m"].to_numpy(),
        "t_in": np.asarray(breakdown["t_in"])[0],
        "vpd_in": np.asarray(breakdown["vpd_in"])[0],
        "electric_w_m2": np.asarray(breakdown["electric_w_m2"])[0],
        "price_eur_mwh": np.asarray(price_kwh) * 1000.0,
    })


def optimise_greenhouse(
    weather: pd.DataFrame,
    prices: np.ndarray,
    carbon: Optional[np.ndarray],
    zone_ids: Sequence[str],
    date: str,
    day_index: int,
    window: int = 24,
    dispatch_mode: str = "price",
    commodity_index_value: float = 1.0,
    carbon_price_eur_t: float = 68.0,
    max_iterations: int = 60,
) -> List[OptimisationResult]:
    """Optimise every zone for one planning day."""
    start = max(day_index, 0)
    stop = min(start + window, len(weather))
    weather_day = weather.iloc[start:stop].reset_index(drop=True)
    price_day = np.asarray(prices)[start:stop]
    carbon_day = np.asarray(carbon)[start:stop] if carbon is not None else None

    return [
        optimise_day(
            weather_day, zone_id, date, price_day, carbon_day,
            commodity_index_value=commodity_index_value,
            dispatch_mode=dispatch_mode,
            carbon_price_eur_t=carbon_price_eur_t,
            max_iterations=max_iterations,
            seed=11 + index,
        )
        for index, zone_id in enumerate(zone_ids)
    ]


def strategy_table(result: OptimisationResult, price_profile: Optional[np.ndarray] = None) -> pd.DataFrame:
    """Rank the day's 6-hour blocks by average price, cheapest first."""
    prices = result.price_profile if price_profile is None else price_profile
    n_blocks = OPTIMISER_BLOCKS
    edges = np.linspace(0, len(prices), n_blocks + 1).astype(int)
    rows = []
    for index, (start, stop) in enumerate(zip(edges[:-1], edges[1:])):
        window = prices[start:stop]
        rows.append({
            "Block": f"{index * (24 // n_blocks):02d}:00-{(index + 1) * (24 // n_blocks):02d}:00",
            "Mean price (EUR/MWh)": round(float(np.mean(window)), 2),
            "Baseline heat setpoint": round(float(result.baseline_controls[index, 0]), 2),
            "Optimised heat setpoint": round(float(result.optimised_controls[index, 0]), 2),
            "Baseline lighting": round(float(result.baseline_controls[index, 1]), 2),
            "Optimised lighting": round(float(result.optimised_controls[index, 1]), 2),
            "Baseline CO2": round(float(result.baseline_controls[index, 2]), 2),
            "Optimised CO2": round(float(result.optimised_controls[index, 2]), 2),
            "Baseline screen": round(float(result.baseline_controls[index, 3]), 2),
            "Optimised screen": round(float(result.optimised_controls[index, 3]), 2),
        })
    return pd.DataFrame(rows)


__all__ = [
    "OptimisationResult",
    "optimise_day",
    "optimise_greenhouse",
    "score_candidates",
    "strategy_table",
    "CONTROL_ORDER",
]

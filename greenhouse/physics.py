"""Greenhouse energy, mass-balance and crop-growth model.

A dynamic glasshouse model in the tradition of Vanthoor / GreenLight, reduced to
what a control-optimisation loop actually needs. It is **simulated, not
measured** -- every column it produces is registered with ``origin='modelled'``
in the provenance registry, and it is driven entirely by real exterior weather.

State variables (per zone)
--------------------------
``t_in``     indoor air temperature, degC
``x_in``     indoor absolute humidity, kg water / kg dry air
``co2_in``   indoor CO2 concentration, ppm

Numerical scheme
----------------
Each hour is advanced with a **semi-analytic exponential update** of the linear
energy and vapour balances rather than an explicit Euler step. Explicit stepping
is unstable at full venting: the ventilation loss coefficient reaches
~84 W/m2K, which against a 42 kJ/m2K thermal capacity gives a stability ratio
well above 1 for a one-hour step. Solving ``C dT/dt = B - K T`` analytically over
the step is unconditionally stable, exact for coefficients held over the hour,
and costs one pass.

Ventilation and heating are both implicit: the proportional vent controller and
the pipe-rail boiler are folded into ``K`` and ``B``, with a second pass that
re-solves when the boiler saturates at rated capacity.

Performance
-----------
State is vectorised across zones and the time loop is inherently sequential
(the recurrence couples consecutive hours), so the loop runs once per hour over
all zones at that site: 17,544 iterations of small-array numpy arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from greenhouse.config import (
    CROPS,
    ENVELOPE,
    OPTIMISER_CONTROL_VARS,
    PARAMETERS,
    STRESS_THRESHOLDS,
    ZONES,
)

# ==========================================================================
# Constants derived from the envelope specification
# ==========================================================================
PAR_UMOL_PER_W_SOLAR: float = (
    ENVELOPE["par_fraction_of_solar"] * ENVELOPE["solar_mol_per_mj"]
)  # ~2.06 umol/m2/s of PAR per W/m2 of global solar
THERMAL_CAPACITY_J_M2K: float = ENVELOPE["thermal_capacity_kj_m2k"] * 1000.0
AIR_MASS_KG_M2: float = ENVELOPE["roof_height_m"] * ENVELOPE["rho_air_kg_m3"]
PPM_PER_KG_M2: float = 1e6 * 29.0 / (44.0 * AIR_MASS_KG_M2)
HEATING_CONTROLLER_GAIN: float = 170.0
LATENT_W_PER_KG_H: float = ENVELOPE["latent_heat_kj_kg"] * 1000.0 / 3600.0
#: Heat carried by each air change, W/m2 per K of inside-outside difference.
VENT_COEFF: float = (
    ENVELOPE["roof_height_m"] * ENVELOPE["air_heat_capacity_kj_m3k"] * 1000.0 / 3600.0
)

#: Lit-hours window in UTC. Lighting is permitted only inside it, because the
#: crop needs a dark period and growers do not light at 03:00.
LIGHTING_WINDOW: Dict[str, Tuple[int, int]] = {
    "westland_nl": (4, 20),
    "almeria_es": (5, 21),
}

DRY_MATTER_FRACTION: Dict[str, float] = {
    "tomato": 0.055, "cucumber": 0.045, "sweet_pepper": 0.070,
    "lettuce": 0.045, "strawberry": 0.090, "basil": 0.085,
}


# ==========================================================================
# Control representation
# ==========================================================================
@dataclass
class Controls:
    """Per-hour control trajectories for a batch of zones. All arrays ``(n_zones, n_steps)``."""

    heating_setpoint: np.ndarray
    lighting_fraction: np.ndarray
    co2_fraction: np.ndarray
    curtain_fraction: np.ndarray

    @property
    def shape(self) -> Tuple[int, int]:
        return self.heating_setpoint.shape

    def blocked(self, n_blocks: int = 4) -> np.ndarray:
        """Collapse to a ``(n_blocks, 4)`` summary using the per-block mean."""
        n_zones, n_steps = self.shape
        edges = np.linspace(0, n_steps, n_blocks + 1).astype(int)
        stacked = np.stack(
            [self.heating_setpoint, self.lighting_fraction, self.co2_fraction, self.curtain_fraction],
            axis=-1,
        )
        return np.stack([stacked[:, a:b, :].mean(axis=1) for a, b in zip(edges[:-1], edges[1:])], axis=1)


def blocks_to_controls(
    blocks: np.ndarray,
    n_zones: int,
    n_steps: int,
    hours: np.ndarray,
    lighting_mask: np.ndarray,
) -> Controls:
    """Expand a control vector into per-hour zone trajectories.

    ``blocks`` may be ``(n_blocks, 4)``, in which case it is broadcast across
    zones, or ``(n_scenarios, n_blocks, 4)`` for a batch of candidate schedules
    evaluated on one zone.
    """
    if blocks.ndim == 2:
        blocks = blocks[None, ...]
    n_scenarios, n_blocks, n_controls = blocks.shape
    if n_controls != len(OPTIMISER_CONTROL_VARS):
        raise ValueError(f"expected {len(OPTIMISER_CONTROL_VARS)} controls, got {n_controls}")

    step_block = np.clip((hours.astype(float) / 24.0 * n_blocks).astype(int), 0, n_blocks - 1)
    expanded = blocks[:, step_block, :]
    if n_scenarios == 1:
        expanded = np.repeat(expanded, n_zones, axis=0)
    elif expanded.shape[0] != n_zones:
        raise ValueError(
            f"scenario count {n_scenarios} must be 1 or match n_zones {n_zones}"
        )

    return Controls(
        heating_setpoint=expanded[..., 0],
        lighting_fraction=np.clip(expanded[..., 1], 0.0, 1.0) * lighting_mask[None, :],
        co2_fraction=np.clip(expanded[..., 2], 0.0, 1.0),
        curtain_fraction=np.clip(expanded[..., 3], 0.0, 1.0),
    )


def constant_controls(
    values: Dict[str, float], n_zones: int, n_steps: int, lighting_mask: np.ndarray
) -> Controls:
    """Broadcast one scalar control policy across every zone and hour."""
    full = np.ones((n_zones, n_steps), dtype=float)
    return Controls(
        heating_setpoint=full * float(values["heating_setpoint"]),
        lighting_fraction=full * float(values["lighting_fraction"]) * lighting_mask[None, :],
        co2_fraction=full * float(values["co2_fraction"]),
        curtain_fraction=full * float(values["curtain_fraction"]),
    )


def lighting_mask_for(site_id: str, hours: np.ndarray) -> np.ndarray:
    """Boolean per-hour mask restricting supplemental lighting to the photoperiod."""
    start, stop = LIGHTING_WINDOW.get(site_id, (4, 20))
    return ((hours >= start) & (hours < stop)).astype(float)


def baseline_controls(
    zone_ids: Sequence[str], hours: np.ndarray, site_id: str, solar: Optional[np.ndarray] = None
) -> Controls:
    """A realistic, price-blind conventional climate regime.

    This is the counterfactual the optimiser is measured against. It is
    deliberately *competent* -- crop-specific day/night setpoints, a proper
    photoperiod, daytime CO2 enrichment, a night thermal screen, and lighting
    that switches on only when ambient light is genuinely short.

    The lighting rule matters more than it looks. A baseline that runs the lamps
    at full power for the whole photoperiod every day of the year draws roughly
    420 kWh/m2/yr, several times what any commercial Dutch grower uses, and it
    would make the optimiser look brilliant for merely switching the lamps off.
    Gating on ambient irradiance keeps the counterfactual honest.
    """
    lighting_mask = lighting_mask_for(site_id, hours)
    n_zones, n_steps = len(zone_ids), len(hours)

    day = ((hours >= 7) & (hours < 19)).astype(float)
    if solar is not None:
        # Supplement only when the house is light-limited.
        darkness = (np.asarray(solar, dtype=float) < 150.0).astype(float)
    else:
        darkness = np.ones(n_steps)

    heating = np.empty((n_zones, n_steps))
    co2 = np.empty((n_zones, n_steps))
    curtain = np.empty((n_zones, n_steps))
    lighting = np.empty((n_zones, n_steps))

    for index, zone_id in enumerate(zone_ids):
        crop = CROPS[ZONES[zone_id]["crop"]]
        heating[index] = crop["night_setpoint"] + (crop["day_setpoint"] - crop["night_setpoint"]) * day
        co2[index] = 0.55 * day
        curtain[index] = 0.60 - 0.45 * day
        lighting[index] = 0.85 * lighting_mask * darkness

    return Controls(
        heating_setpoint=heating, lighting_fraction=lighting,
        co2_fraction=co2, curtain_fraction=curtain,
    )


# ==========================================================================
# Psychrometrics
# ==========================================================================
def saturation_pressure_kpa(temperature_c: np.ndarray) -> np.ndarray:
    """Saturation vapour pressure (Tetens / Magnus form)."""
    return 0.6108 * np.exp(17.27 * temperature_c / (temperature_c + 237.3))


def vapour_pressure_from_x(x: np.ndarray) -> np.ndarray:
    """Actual vapour pressure (kPa) from absolute humidity."""
    return ENVELOPE["atmospheric_pressure_kpa"] * x / (0.622 + x)


def absolute_humidity(temperature_c: np.ndarray, relative_humidity_pct: np.ndarray) -> np.ndarray:
    """Absolute humidity (kg water per kg dry air) from temperature and RH."""
    pressure = ENVELOPE["atmospheric_pressure_kpa"]
    vapour = saturation_pressure_kpa(temperature_c) * np.clip(relative_humidity_pct, 0.0, 100.0) / 100.0
    vapour = np.clip(vapour, 1e-6, pressure * 0.98)
    return 0.622 * vapour / (pressure - vapour)


def relative_humidity_from_x(temperature_c: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Indoor relative humidity (%) implied by temperature and absolute humidity."""
    vapour = vapour_pressure_from_x(x)
    return np.clip(100.0 * vapour / np.maximum(saturation_pressure_kpa(temperature_c), 1e-6), 10.0, 100.0)


def vapour_pressure_deficit(temperature_c: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Vapour pressure deficit (kPa)."""
    return np.maximum(saturation_pressure_kpa(temperature_c) - vapour_pressure_from_x(x), 0.0)


# ==========================================================================
# Vectorised crop response functions
# ==========================================================================
def temperature_response(
    temp_c: np.ndarray, t_base: np.ndarray, t_max: np.ndarray, t_opt_lo: np.ndarray, t_opt_hi: np.ndarray
) -> np.ndarray:
    """Cardinal-temperature beta response; zero outside the viable range."""
    span_low = np.maximum(t_opt_lo - t_base, 1e-6)
    span_high = np.maximum(t_max - t_opt_hi, 1e-6)
    rising = np.clip((temp_c - t_base) / span_low, 0.0, 1.0) ** 0.85
    falling = np.clip((t_max - temp_c) / span_high, 0.0, 1.0) ** 0.85
    return np.where((temp_c <= t_base) | (temp_c >= t_max), 0.0, np.minimum(rising, falling))


def band_response(value: np.ndarray, low: np.ndarray, high: np.ndarray, softness: float) -> np.ndarray:
    """Plateau response: 1.0 inside ``[low, high]``, decaying linearly outside."""
    below = np.clip((value - (low - softness)) / softness, 0.0, 1.0)
    above = np.clip(((high + softness) - value) / softness, 0.0, 1.0)
    return np.minimum(below, above)


def band_suboptimality(
    values: np.ndarray, low: float, high: float, minimum: float, maximum: float
) -> np.ndarray:
    """Sub-optimality against an ideal band, shared with the field rule engine.

    Delegates to :func:`utils.band_penalty` so the greenhouse climate diagnostic
    and the open-field agronomy engine cannot drift apart in how they score a
    parameter. ``tests/test_greenhouse.py`` asserts the equivalence.
    """
    from utils import band_penalty

    return band_penalty(values, low, high, minimum, maximum)


def co2_response(co2_ppm: np.ndarray, half_saturation: float = 520.0) -> np.ndarray:
    """Saturating CO2 assimilation response, normalised to 1.0 at 1000 ppm."""
    def curve(concentration: np.ndarray) -> np.ndarray:
        shifted = np.maximum(concentration, 60.0) - 50.0
        return shifted / (shifted + half_saturation)

    return np.clip(curve(co2_ppm) / curve(np.array([1000.0]))[0], 0.0, 1.0)


def vpd_response(
    vpd: np.ndarray, low: np.ndarray, high: np.ndarray, floor: float = 0.30, span: float = 1.20
) -> np.ndarray:
    """Multiplicative assimilation response to vapour pressure deficit.

    Plateau at 1.0 inside the agronomic band, decaying to a **nonzero floor**
    outside it. This replaced a hard band that fell to zero at 1.85 kPa, which
    was wrong in two ways: stomatal closure throttles assimilation rather than
    switching it off, and the crop recovers as soon as VPD returns to band. The
    practical consequence of the hard version was severe -- in July, VPD swinging
    between 0.3 and 2.1 kPa blocked 51 % of a 761 g/m2 light-limited potential,
    so tripling the light produced *less* growth than mid-winter, and the
    optimiser was indifferent to lighting in any hour that happened to be humid.

    Below the floor the penalty reflects stomatal limitation plus disease
    pressure; above it, the penalty reflects the canopy shedding latent load.
    """
    vpd = np.asarray(vpd, dtype=float)
    below = np.clip(vpd / np.maximum(low, 1e-6), floor, 1.0)
    above = 1.0 - (1.0 - floor) * np.clip((vpd - high) / max(span, 1e-6), 0.0, 1.0)
    return np.clip(np.minimum(below, above), floor, 1.0)


def respiration_loss(temp_c: np.ndarray, q10: np.ndarray, base_fraction: float = 0.14) -> np.ndarray:
    """Maintenance-respiration discount on gross photosynthesis."""
    return np.clip(base_fraction * q10 ** ((temp_c - 20.0) / 10.0), 0.0, 0.6)


# ==========================================================================
# Climate stress diagnostic
# ==========================================================================
def climate_stress_components(
    vpd: np.ndarray, dli: np.ndarray, co2: np.ndarray, ec: np.ndarray, ph: np.ndarray
) -> Dict[str, np.ndarray]:
    """Weighted sub-optimality per parameter, using the shared ideal-band logic."""
    values = {
        "vpd": np.atleast_1d(np.asarray(vpd, dtype=float)),
        "dli": np.atleast_1d(np.asarray(dli, dtype=float)),
        "co2": np.atleast_1d(np.asarray(co2, dtype=float)),
        "root_ec": np.atleast_1d(np.asarray(ec, dtype=float)),
        "solution_ph": np.atleast_1d(np.asarray(ph, dtype=float)),
    }
    components: Dict[str, np.ndarray] = {}
    for name, array in values.items():
        spec = PARAMETERS[name]
        components[name] = spec["weight"] * band_suboptimality(
            array, spec["ideal_low"], spec["ideal_high"], spec["minimum"], spec["maximum"]
        )
    return components


def climate_stress_score(components: Dict[str, np.ndarray]) -> np.ndarray:
    """Aggregate weighted stress, scaled to 0-1."""
    total_weight = sum(PARAMETERS[name]["weight"] for name in components)
    stacked = np.sum([np.asarray(value) for value in components.values()], axis=0)
    return np.clip(stacked / max(total_weight, 1e-9), 0.0, 1.0)


def stress_to_class(score: np.ndarray) -> np.ndarray:
    """Map a continuous stress score onto the three diagnostic classes."""
    low, high = STRESS_THRESHOLDS
    score = np.asarray(score, dtype=float)
    return np.where(score < low, "Optimal", np.where(score < high, "Watch", "Intervention"))


# ==========================================================================
# The simulator
# ==========================================================================
HOURLY_COLUMNS: Tuple[str, ...] = (
    "t_out", "rh_out", "solar_w_m2", "vpd_out",
    "t_in", "rh_in", "vpd_in", "co2_in",
    "par_solar_mol", "par_led_mol", "par_total_mol",
    "heating_setpoint", "lighting_fraction", "co2_fraction", "curtain_fraction",
    "heat_w_m2", "led_w_m2", "electric_w_m2", "gas_m3_m2", "co2_dosed_kg_m2",
    "transpiration_kg_m2", "condensate_kg_m2", "growth_g_m2", "vent_opening", "dli",
)


#: Columns the optimiser needs when running in ``totals_only`` mode. Allocating
#: only these cuts the per-call allocation by well over half, which matters
#: because the search calls the simulator thousands of times.
OPTIMISER_COLUMNS: Tuple[str, ...] = (
    "t_in", "vpd_in", "co2_in",
    "par_total_mol", "electric_w_m2", "heat_w_m2", "gas_m3_m2",
    "co2_dosed_kg_m2", "transpiration_kg_m2", "growth_g_m2",
)


def _zone_arrays(zone_ids: Sequence[str]) -> Dict[str, np.ndarray]:
    """Precompute the per-zone crop and equipment parameter vectors."""
    crops = [CROPS[ZONES[zone_id]["crop"]] for zone_id in zone_ids]
    lighting = [ZONES[zone_id]["lighting_type"] for zone_id in zone_ids]
    is_led = np.array([kind == "LED" for kind in lighting])

    ppfd_max = np.where(is_led, ENVELOPE["led_ppfd_max"], ENVELOPE["hps_ppfd_max"])
    efficacy = np.where(is_led, ENVELOPE["led_efficacy_umol_j"], ENVELOPE["hps_efficacy_umol_j"])

    return {
        "t_base": np.array([c["t_base"] for c in crops]),
        "t_max": np.array([c["t_max"] for c in crops]),
        "t_opt_lo": np.array([c["t_opt_lo"] for c in crops]),
        "t_opt_hi": np.array([c["t_opt_hi"] for c in crops]),
        "vpd_lo": np.array([c["vpd_lo"] for c in crops]),
        "vpd_hi": np.array([c["vpd_hi"] for c in crops]),
        "q10": np.array([c["respiration_q10"] for c in crops]),
        "vent_setpoint": np.array([c["vent_setpoint"] for c in crops]),
        "lue": np.array([c["lue_fresh"] for c in crops]),
        "lai": np.array([c["lai_ref"] for c in crops]),
        "density_ref": np.array([c["density_ref"] for c in crops]),
        "canopy_interception": None,  # filled by caller (depends on operator density)
        "ppfd_max": ppfd_max,
        "efficacy": efficacy,
    }


def simulate(
    weather: pd.DataFrame,
    zone_ids: Sequence[str],
    controls: Controls,
    site_id: str,
    plant_density: Optional[np.ndarray] = None,
    initial_t_in: float = 18.0,
    initial_co2: float = 420.0,
    totals_only: bool = False,
):
    """Run the greenhouse model for a batch of zones over a weather series.

    ``weather`` must supply the Open-Meteo archive columns. ``controls`` must
    match the zone count and the weather length.

    With ``totals_only=True`` the frame assembly, DLI merge and concatenation are
    skipped and a dict of arrays is returned instead -- the state matrices keep a
    leading axis of length ``n_zones``. The optimiser relies on this: it expands
    the zone axis into a *population of candidate schedules*, so an entire
    generation is scored in one vectorised pass rather than one call per
    candidate.
    """
    n_steps = len(weather)
    zone_ids = list(zone_ids)
    n_zones = len(zone_ids)
    if controls.shape != (n_zones, n_steps):
        raise ValueError(f"controls shape {controls.shape} does not match ({n_zones}, {n_steps})")

    t_out = weather["temperature_2m"].to_numpy(dtype=float)
    rh_out = weather["relative_humidity_2m"].to_numpy(dtype=float)
    solar = np.clip(weather["shortwave_radiation"].to_numpy(dtype=float), 0.0, None)
    wind = np.clip(weather["wind_speed_10m"].to_numpy(dtype=float), 0.0, 12.0)

    x_out = absolute_humidity(t_out, rh_out)
    vpd_out = np.maximum(saturation_pressure_kpa(t_out) - vapour_pressure_from_x(x_out), 0.0)

    params = _zone_arrays(zone_ids)
    density = np.asarray(plant_density, dtype=float) if plant_density is not None else np.full(n_zones, 3.0)
    density_factor = np.clip(density / params["density_ref"], 0.25, 1.6)
    canopy_interception = 1.0 - np.exp(-ENVELOPE["canopy_extinction"] * params["lai"] * density_factor**0.7)

    # Per-zone reference EC/pH: driven by the nutrient model, held at band centre here
    # and overridden by the pipeline's fertigation model.
    crop_ec = np.array([(CROPS[ZONES[z]["crop"]]["ec_lo"] + CROPS[ZONES[z]["crop"]]["ec_hi"]) / 2.0 for z in zone_ids])
    crop_ph = np.array([(CROPS[ZONES[z]["crop"]]["ph_lo"] + CROPS[ZONES[z]["crop"]]["ph_hi"]) / 2.0 for z in zone_ids])

    t_in = np.full(n_zones, float(initial_t_in))
    x_in = np.full(n_zones, float(x_out[0]))
    co2_in = np.full(n_zones, float(initial_co2))

    tracked = OPTIMISER_COLUMNS if totals_only else HOURLY_COLUMNS
    outputs = {name: np.empty((n_zones, n_steps), dtype=float) for name in tracked}

    u_area = ENVELOPE["u_value_cover"] * ENVELOPE["cover_area_ratio"]
    u_screen = ENVELOPE["u_value_with_screen"] * ENVELOPE["cover_area_ratio"]
    infiltration = ENVELOPE["infiltration_ach"] + 0.06 * wind
    conductance = ENVELOPE["canopy_conductance_g_m2_h_kpa"] / 1000.0
    light_weight = ENVELOPE["radiation_transpiration_share"]
    inv_capacity = 1.0 / THERMAL_CAPACITY_J_M2K
    capacity = ENVELOPE["pipe_capacity_w_m2"]
    seconds = 3600.0
    co2_target = np.array([CROPS[ZONES[z]["crop"]]["co2_target"] for z in zone_ids])
    dry_matter = np.array([DRY_MATTER_FRACTION[ZONES[z]["crop"]] for z in zone_ids])

    for step in range(n_steps):
        heat_sp = controls.heating_setpoint[:, step]
        light_frac = controls.lighting_fraction[:, step]
        co2_frac = controls.co2_fraction[:, step]
        curtain = controls.curtain_fraction[:, step]

        # ---- light ---------------------------------------------------------
        screen_transmission = 1.0 - (1.0 - ENVELOPE["screen_light_transmission"]) * curtain
        transmitted = ENVELOPE["cover_transmission"] * screen_transmission
        par_solar_umol = solar[step] * PAR_UMOL_PER_W_SOLAR * transmitted
        ppfd_led = light_frac * params["ppfd_max"]
        led_w = ppfd_led / params["efficacy"]
        par_led_mol = ppfd_led * 3600.0 / 1e6

        # ---- fluxes evaluated at the start of the hour ------------------------
        e_in = vapour_pressure_from_x(x_in)
        vpd_now = np.maximum(saturation_pressure_kpa(t_in) - e_in, 0.0)
        ppfd_total = par_solar_umol + ppfd_led
        light_share = np.clip(ppfd_total / (ppfd_total + 400.0), 0.0, 1.0)
        transpiration = (
            conductance * vpd_now * canopy_interception
            * ((1.0 - light_weight) + light_weight * light_share)
        )

        # ---- ventilation controller -----------------------------------------
        # Two independent triggers, as a real climate computer has. The humidity
        # loop targets the agronomic VPD floor rather than RH directly, because
        # VPD is what the crop actually experiences, and it only opens when the
        # outside air is genuinely drier than the house -- venting to dehumidify
        # is worse than useless when the outside air carries more water.
        temp_vent = np.clip((t_in - params["vent_setpoint"]) / 3.0, 0.0, 1.0)
        dry_outside = np.clip((x_in - x_out[step]) / 2.0e-3, 0.0, 1.0)
        humidity_vent = np.clip((0.45 - vpd_now) / 0.25, 0.0, 1.0) * dry_outside
        # Dehumidification venting is capped: full opening would exceed the
        # heating capacity and collapse the house temperature. Growers accept a
        # degree of winter humidity rather than pay for vent-based dehumidification.
        vent_opening = np.maximum(temp_vent, np.clip(humidity_vent, 0.0, 0.20))
        ach = infiltration[step] + ENVELOPE["vent_ach_max"] * vent_opening
        decay = np.exp(-ach * 1.0)

        # ---- energy balance --------------------------------------------------
        # Evaporative cooling is a first-order term in a glasshouse: a full
        # canopy can shed 100 W/m2 or more on a bright day, which is comparable
        # to the conductive loss.
        q_solar = solar[step] * transmitted * ENVELOPE["solar_absorption_share"]
        q_latent = LATENT_W_PER_KG_H * transpiration
        q_free = q_solar + 0.85 * led_w - q_latent
        k_loss = u_area + (u_screen - u_area) * curtain + ach * VENT_COEFF

        # The pipe-rail loop is modelled in three branches. Crucially, when the
        # setpoint is already satisfied the boiler is *off* and must not appear
        # in the loss coefficient: folding its controller gain in unconditionally
        # turns an idle heater into a large heat sink and collapses the house
        # temperature towards a low setpoint within hours.
        k_heat = HEATING_CONTROLLER_GAIN

        # A. boiler off
        steady_off = (q_free + k_loss * t_out[step]) / k_loss
        t_off = steady_off + (t_in - steady_off) * np.exp(-k_loss * seconds * inv_capacity)

        # B. boiler modulating below rated capacity
        k_total = k_loss + k_heat
        steady_on = (q_free + k_heat * heat_sp + k_loss * t_out[step]) / k_total
        t_on = steady_on + (t_in - steady_on) * np.exp(-k_total * seconds * inv_capacity)
        demand_on = k_heat * (heat_sp - t_on)

        # C. boiler at rated capacity
        steady_sat = (q_free + capacity + k_loss * t_out[step]) / k_loss
        t_sat = steady_sat + (t_in - steady_sat) * np.exp(-k_loss * seconds * inv_capacity)

        heater_off = t_in >= heat_sp
        saturated = demand_on > capacity
        t_in = np.where(heater_off, t_off, np.where(saturated, t_sat, t_on))
        heat_demand = np.where(
            heater_off, 0.0, np.where(saturated, capacity, np.clip(demand_on, 0.0, None))
        )

        # ---- vapour balance --------------------------------------------------
        # Condensation is the missing sink that makes this loop physical: without
        # it the vapour pressure can exceed saturation, RH pins at 100 %, VPD
        # collapses to zero and the growth model is silently starved. In reality
        # the excess condenses on the cold cover and leaves the air. Any residue
        # above 98 % saturation is therefore removed as condensate.
        x_steady = (transpiration / AIR_MASS_KG_M2) / np.maximum(ach, 1e-6) + x_out[step]
        x_in_raw = x_steady + (x_in - x_steady) * decay
        saturation = saturation_pressure_kpa(t_in)
        x_sat = 0.622 * saturation / (ENVELOPE["atmospheric_pressure_kpa"] - saturation)
        x_in = np.clip(x_in_raw, 1e-5, 0.98 * x_sat)
        condensate = np.clip(x_in_raw - x_in, 0.0, None) * AIR_MASS_KG_M2

        rh_in = relative_humidity_from_x(t_in, x_in)
        vpd_in = vapour_pressure_deficit(t_in, x_in)

        # ---- growth --------------------------------------------------------
        par_absorbed = ppfd_total * 3600.0 / 1e6 * canopy_interception
        f_temp = temperature_response(t_in, params["t_base"], params["t_max"], params["t_opt_lo"], params["t_opt_hi"])
        f_vpd = vpd_response(vpd_in, params["vpd_lo"], params["vpd_hi"])
        f_co2 = co2_response(co2_in)
        f_ec = band_response(crop_ec, np.full(n_zones, 0.5), np.full(n_zones, 4.0), 1.2)
        f_ph = band_response(crop_ph, np.full(n_zones, 5.2), np.full(n_zones, 6.6), 0.7)
        f_resp = respiration_loss(t_in, params["q10"])
        growth = np.clip(
            params["lue"] * par_absorbed * f_temp * f_vpd * f_co2 * f_ec * f_ph * (1.0 - f_resp), 0.0, None
        )

        # ---- CO2 balance ---------------------------------------------------
        # Enrichment is closed-loop on the crop's target concentration: the valve
        # opens in proportion to the shortfall, so dosing shuts off once the
        # target is met instead of accumulating without bound in a sealed house.
        vent_block = np.clip(1.0 - vent_opening / 0.25, 0.0, 1.0)
        shortfall = np.clip((co2_target - co2_in) / 300.0, 0.0, 1.0)
        dosing = ENVELOPE["co2_dosing_max_kg_m2_h"] * co2_frac * shortfall * vent_block
        # Carbon fixed into biomass, at 1.65 g CO2 per g dry matter.
        uptake = growth * dry_matter * 1.65e-3
        co2_steady = (dosing - uptake) * PPM_PER_KG_M2 / np.maximum(ach, 1e-6) + ENVELOPE["ambient_co2_ppm"]
        co2_in = np.clip(co2_steady + (co2_in - co2_steady) * decay, 280.0, 2000.0)

        electric_w = led_w + ENVELOPE["overhead_w_m2"] + ENVELOPE["fan_fraction_of_lighting"] * led_w
        gas_m3 = heat_demand * 3.6 / 1000.0 / ENVELOPE["boiler_efficiency"] / ENVELOPE["gas_energy_mj_m3"]

        for name, value in (
            ("t_out", t_out[step]), ("rh_out", rh_out[step]), ("solar_w_m2", solar[step]),
            ("vpd_out", vpd_out[step]), ("t_in", t_in), ("rh_in", rh_in), ("vpd_in", vpd_in),
            ("co2_in", co2_in), ("par_solar_mol", par_solar_umol * 3600.0 / 1e6),
            ("par_led_mol", par_led_mol), ("par_total_mol", par_solar_umol * 3600.0 / 1e6 + par_led_mol),
            ("heating_setpoint", heat_sp), ("lighting_fraction", light_frac),
            ("co2_fraction", co2_frac), ("curtain_fraction", curtain),
            ("heat_w_m2", heat_demand), ("led_w_m2", led_w), ("electric_w_m2", electric_w),
            ("gas_m3_m2", gas_m3), ("co2_dosed_kg_m2", dosing),
            ("transpiration_kg_m2", transpiration), ("condensate_kg_m2", condensate),
            ("growth_g_m2", growth), ("vent_opening", vent_opening),
        ):
            if name in outputs:
                outputs[name][:, step] = value

    if totals_only:
        return {
            "growth_g_m2": outputs["growth_g_m2"].sum(axis=1),
            "electric_kwh_m2": outputs["electric_w_m2"].sum(axis=1) / 1000.0,
            "heat_kwh_m2": outputs["heat_w_m2"].sum(axis=1) / 1000.0,
            "gas_m3_m2": outputs["gas_m3_m2"].sum(axis=1),
            "co2_dosed_kg_m2": outputs["co2_dosed_kg_m2"].sum(axis=1),
            "transpiration_l_m2": outputs["transpiration_kg_m2"].sum(axis=1),
            "dli": outputs["par_total_mol"].sum(axis=1),
            "t_in_mean": outputs["t_in"].mean(axis=1),
            "vpd_in_mean": outputs["vpd_in"].mean(axis=1),
            "co2_in_mean": outputs["co2_in"].mean(axis=1),
            "vpd_stress_hours": (outputs["vpd_in"] > 1.6).sum(axis=1),
            "electric_w_m2": outputs["electric_w_m2"],
            "t_in": outputs["t_in"],
            "vpd_in": outputs["vpd_in"],
            "co2_in": outputs["co2_in"],
            "par_total_mol": outputs["par_total_mol"],
            "heat_w_m2": outputs["heat_w_m2"],
        }

    frames = []
    for index, zone_id in enumerate(zone_ids):
        zone_frame = pd.DataFrame({
            "zone_id": zone_id,
            "site_id": site_id,
            "crop": ZONES[zone_id]["crop"],
            "time": weather["time"].to_numpy(),
        })
        for name in HOURLY_COLUMNS:
            if name == "dli":
                continue
            zone_frame[name] = outputs[name][index]
        frames.append(zone_frame)

    hourly = pd.concat(frames, ignore_index=True)
    return attach_daily_light_integral(hourly)


def attach_daily_light_integral(hourly: pd.DataFrame) -> pd.DataFrame:
    """Add the daily light integral, broadcast onto every hour of its day."""
    frame = hourly.copy()
    frame["date"] = pd.to_datetime(frame["time"]).dt.tz_convert("UTC").dt.normalize().dt.tz_localize(None)
    daily = (
        frame.groupby(["zone_id", "date"], observed=True)["par_total_mol"].sum().rename("dli").reset_index()
    )
    return frame.merge(daily, on=["zone_id", "date"], how="left")


def summarise_daily(hourly: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the hourly simulation to one row per zone per day.

    This is the grain the supervised heads are trained on and the grain the audit
    report quotes.
    """
    frame = hourly.copy()
    frame["date"] = pd.to_datetime(frame["time"]).dt.tz_convert("UTC").dt.normalize().dt.tz_localize(None)

    return (
        frame.groupby(["zone_id", "site_id", "crop", "date"], observed=True)
        .agg(
            t_in_mean=("t_in", "mean"), t_in_min=("t_in", "min"), t_in_max=("t_in", "max"),
            vpd_in_mean=("vpd_in", "mean"), vpd_in_max=("vpd_in", "max"),
            rh_in_mean=("rh_in", "mean"), co2_in_mean=("co2_in", "mean"), co2_in_min=("co2_in", "min"),
            t_out_mean=("t_out", "mean"), t_out_min=("t_out", "min"),
            solar_mj=("solar_w_m2", lambda s: float(s.sum()) * 3600.0 / 1e6),
            dli=("dli", "first"),
            par_solar_mol=("par_solar_mol", "sum"), par_led_mol=("par_led_mol", "sum"),
            heat_kwh=("heat_w_m2", lambda s: float(s.sum()) / 1000.0),
            electric_kwh=("electric_w_m2", lambda s: float(s.sum()) / 1000.0),
            led_kwh=("led_w_m2", lambda s: float(s.sum()) / 1000.0),
            gas_m3=("gas_m3_m2", "sum"), co2_dosed_kg=("co2_dosed_kg_m2", "sum"),
            transpiration_l=("transpiration_kg_m2", "sum"),
            condensate_l=("condensate_kg_m2", "sum"),
            growth_g_m2=("growth_g_m2", "sum"),
            vpd_stress_hours=("vpd_in", lambda s: float((s > 1.6).sum())),
            heating_setpoint_mean=("heating_setpoint", "mean"),
            lighting_hours=("lighting_fraction", lambda s: float((s > 0.05).sum())),
            curtain_mean=("curtain_fraction", "mean"),
        )
        .reset_index()
    )


__all__ = [
    "Controls",
    "simulate",
    "summarise_daily",
    "attach_daily_light_integral",
    "blocks_to_controls",
    "constant_controls",
    "baseline_controls",
    "lighting_mask_for",
    "climate_stress_components",
    "climate_stress_score",
    "stress_to_class",
    "band_suboptimality",
    "band_response",
    "vpd_response",
    "temperature_response",
    "co2_response",
    "respiration_loss",
    "saturation_pressure_kpa",
    "absolute_humidity",
    "relative_humidity_from_x",
    "vapour_pressure_deficit",
    "PAR_UMOL_PER_W_SOLAR",
    "HOURLY_COLUMNS",
]

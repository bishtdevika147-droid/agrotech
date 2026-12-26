"""Tests for the greenhouse climate & energy arbitrage domain.

Focused on the defects the model review found, so they cannot regress.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.provenance import (
    ORIGIN_DERIVED,
    ORIGIN_MEASURED,
    ORIGIN_MODELLED,
    Provenance,
    ProvenanceRegistry,
)
from greenhouse.config import (
    CONTROL_BOUNDS,
    CROPS,
    ENVELOPE,
    OPTIMISER_BLOCKS,
    OPTIMISER_CONTROL_VARS,
    PARAMETERS,
    ZONES,
)
from greenhouse.economics import commodity_index, electricity_price_eur_kwh, produce_price_eur_kg
from greenhouse.physics import (
    AIR_MASS_KG_M2,
    VENT_COEFF,
    Controls,
    band_suboptimality,
    baseline_controls,
    co2_response,
    lighting_mask_for,
    saturation_pressure_kpa,
    simulate,
    summarise_daily,
    temperature_response,
    vpd_response,
)


# ==========================================================================
# Fixtures
# ==========================================================================
def synthetic_weather(t_out: float = 5.0, solar: float = 0.0, n: int = 24, wind: float = 0.0) -> pd.DataFrame:
    """Flat synthetic weather, so physics assertions are exact and fast."""
    return pd.DataFrame({
        "time": pd.date_range("2024-01-15", periods=n, freq="1h", tz="UTC"),
        "temperature_2m": np.full(n, float(t_out)),
        "relative_humidity_2m": np.full(n, 85.0),
        "shortwave_radiation": np.full(n, float(solar)),
        "direct_radiation": np.zeros(n),
        "diffuse_radiation": np.zeros(n),
        "wind_speed_10m": np.full(n, float(wind)),
        "cloud_cover": np.zeros(n),
        "precipitation": np.zeros(n),
        "et0_fao_evapotranspiration": np.zeros(n),
    })


def flat_controls(setpoint: float, n: int = 24, curtain: float = 0.6, lighting: float = 0.0) -> Controls:
    return Controls(
        heating_setpoint=np.full((1, n), setpoint),
        lighting_fraction=np.full((1, n), lighting),
        co2_fraction=np.zeros((1, n)),
        curtain_fraction=np.full((1, n), curtain),
    )


@pytest.fixture(scope="module")
def real_weather():
    from greenhouse.sources import fetch_open_meteo_archive

    return fetch_open_meteo_archive("westland_nl")


# ==========================================================================
# Configuration integrity
# ==========================================================================
class TestConfiguration:
    def test_ten_operator_parameters(self):
        assert len(PARAMETERS) == 10

    def test_parameter_bands_are_ordered(self):
        for name, spec in PARAMETERS.items():
            assert spec["minimum"] < spec["ideal_low"] <= spec["ideal_high"] < spec["maximum"], name

    def test_every_crop_declares_the_full_biology_record(self):
        required = {
            "t_base", "t_opt_lo", "t_opt_hi", "t_max", "dli_target", "vpd_lo", "vpd_hi",
            "co2_target", "ec_lo", "ec_hi", "ph_lo", "ph_hi", "cycle_days", "lue_fresh",
            "respiration_q10", "day_setpoint", "night_setpoint", "vent_setpoint",
            "market_ref_eur_kg", "lai_ref", "density_ref",
        }
        for crop, record in CROPS.items():
            assert required <= set(record), crop
            assert record["t_base"] < record["t_opt_lo"] < record["t_opt_hi"] < record["t_max"], crop
            assert record["night_setpoint"] < record["vent_setpoint"], crop

    def test_six_zones_per_site(self):
        for site in ("westland_nl", "almeria_es"):
            assert len([z for z, spec in ZONES.items() if spec["site_id"] == site]) == 6

    def test_control_bounds_cover_every_variable(self):
        assert set(CONTROL_BOUNDS) == set(OPTIMISER_CONTROL_VARS)


# ==========================================================================
# Physics regressions -- the defects found in review
# ==========================================================================
class TestPhysicsRegressions:
    def test_idle_boiler_does_not_cool_the_house(self):
        """A setpoint below the house temperature must switch the boiler OFF.

        Regression: the controller gain was previously folded into the loss
        coefficient unconditionally, so an idle boiler acted as a heat sink and
        collapsed the house to the setpoint within a single hour.
        """
        totals = simulate(synthetic_weather(5.0), ["NL-01"], flat_controls(5.0),
                          "westland_nl", initial_t_in=20.0, totals_only=True)
        after_one_hour = totals["t_in"][0][0]
        assert after_one_hour > 15.0, (
            f"house fell to {after_one_hour:.1f} C in one hour with an idle boiler"
        )

    def test_a_low_setpoint_costs_far_less_than_a_heating_setpoint(self):
        """Holding 5 C must burn a fraction of the gas needed to hold 22 C."""
        cold = simulate(synthetic_weather(5.0), ["NL-01"], flat_controls(5.0),
                        "westland_nl", initial_t_in=18.0, totals_only=True)
        warm = simulate(synthetic_weather(5.0), ["NL-01"], flat_controls(22.0),
                        "westland_nl", initial_t_in=18.0, totals_only=True)
        assert cold["gas_m3_m2"][0] < 0.5 * warm["gas_m3_m2"][0]

    def test_boiler_heats_above_ambient(self):
        """Heating must hold the house well above the exterior.

        It will not necessarily reach the setpoint: with humidity venting the
        loss coefficient rises and the pipe rail saturates at rated capacity.
        That is correct behaviour, not a failure to heat.
        """
        totals = simulate(synthetic_weather(5.0), ["NL-01"], flat_controls(22.0),
                          "westland_nl", initial_t_in=18.0, totals_only=True)
        assert totals["t_in"][0][-1] > 15.0, "boiler failed to hold the house above ambient"
        assert totals["gas_m3_m2"][0] > 0.0, "no gas consumed while heating"

    def test_vapour_pressure_cannot_exceed_saturation(self):
        """Regression: without a condensation sink, RH pinned at 100 % and VPD
        collapsed to exactly zero for whole days."""
        totals = simulate(synthetic_weather(20.0, solar=400.0), ["NL-01"],
                          flat_controls(20.0), "westland_nl", totals_only=True)
        vpd = totals["vpd_in"][0]
        assert np.all(vpd >= 0.0)
        assert vpd.max() > 0.05, "VPD collapsed to zero -- condensation sink missing"

    def test_vpd_penalty_is_floored_not_a_hard_cutoff(self):
        """Regression: the hard band blocked 51 % of summer light by scoring the
        most productive hours at exactly zero."""
        low = vpd_response(np.array([0.0]), np.array([0.8]), np.array([1.3]))
        high = vpd_response(np.array([5.0]), np.array([0.8]), np.array([1.3]))
        inside = vpd_response(np.array([1.0]), np.array([0.8]), np.array([1.3]))
        assert low[0] == pytest.approx(0.30, abs=1e-6)
        assert high[0] == pytest.approx(0.30, abs=1e-6)
        assert inside[0] == pytest.approx(1.0, abs=1e-6)

    def test_vpd_response_is_monotonic_below_the_band(self):
        values = vpd_response(np.linspace(0.0, 0.8, 20), np.array([0.8]), np.array([1.3]))
        assert np.all(np.diff(values) >= -1e-9)

    def test_summer_outgrows_winter(self, real_weather):
        """Regression: after the VPD fix, July must exceed January on the same policy."""
        dates = pd.to_datetime(real_weather["time"]).dt.date.astype(str).to_numpy()
        growth = {}
        for label, day in (("winter", "2025-01-15"), ("summer", "2025-07-15")):
            di = int(np.where(dates == day)[0][0])
            window = real_weather.iloc[di:di + 24].reset_index(drop=True)
            hours = pd.to_datetime(window["time"]).dt.hour.to_numpy()
            controls = baseline_controls(
                ["NL-01"], hours, "westland_nl",
                solar=window["shortwave_radiation"].to_numpy(),
            )
            totals = simulate(window, ["NL-01"], controls, "westland_nl", totals_only=True)
            growth[label] = float(totals["growth_g_m2"][0])
        assert growth["summer"] > growth["winter"], (
            f"summer {growth['summer']:.0f} g/m2 did not exceed winter {growth['winter']:.0f} g/m2"
        )

    def test_condensation_is_water_balance_consistent(self, real_weather):
        window = real_weather.iloc[:48].reset_index(drop=True)
        hours = pd.to_datetime(window["time"]).dt.hour.to_numpy()
        controls = baseline_controls(["NL-01"], hours, "westland_nl",
                                     solar=window["shortwave_radiation"].to_numpy())
        hourly = simulate(window, ["NL-01"], controls, "westland_nl")
        assert (hourly["condensate_kg_m2"] >= 0).all()
        assert (hourly["transpiration_kg_m2"] >= 0).all()
        assert (hourly["rh_in"] <= 100.0 + 1e-6).all()


class TestPsychrometrics:
    def test_saturation_pressure_reference_points(self):
        assert saturation_pressure_kpa(np.array([0.0]))[0] == pytest.approx(0.611, abs=0.01)
        assert saturation_pressure_kpa(np.array([20.0]))[0] == pytest.approx(2.34, abs=0.02)
        assert saturation_pressure_kpa(np.array([30.0]))[0] == pytest.approx(4.24, abs=0.05)

    def test_air_mass_matches_geometry(self):
        assert AIR_MASS_KG_M2 == pytest.approx(
            ENVELOPE["roof_height_m"] * ENVELOPE["rho_air_kg_m3"], rel=1e-9
        )

    def test_vent_coefficient_is_physical(self):
        # One air change per hour through 5.5 m of air is roughly 1.9 W/m2K.
        assert 1.5 < VENT_COEFF < 2.3


class TestResponseFunctions:
    def test_temperature_response_is_zero_outside_the_viable_range(self):
        low = temperature_response(np.array([5.0]), np.array([10.0]), np.array([34.0]),
                                   np.array([20.0]), np.array([26.0]))
        high = temperature_response(np.array([40.0]), np.array([10.0]), np.array([34.0]),
                                    np.array([20.0]), np.array([26.0]))
        assert low[0] == 0.0 and high[0] == 0.0

    def test_co2_response_saturates_and_is_normalised(self):
        values = co2_response(np.array([420.0, 1000.0, 1800.0]))
        assert values[1] == pytest.approx(1.0, abs=1e-6)
        assert values[0] < values[1] <= values[2]

    def test_band_suboptimality_is_the_shared_implementation(self):
        """The greenhouse diagnostic must score parameters exactly as the field
        agronomy rule engine does -- one implementation, no drift."""
        from config import FEATURES
        from utils import feature_stress

        spec = FEATURES["soil_ph"]
        sample = np.linspace(spec["minimum"], spec["maximum"], 40)
        vectorised = band_suboptimality(
            sample, spec["ideal_low"], spec["ideal_high"], spec["minimum"], spec["maximum"]
        )
        scalar = np.array([feature_stress("soil_ph", float(v)) for v in sample])
        assert np.allclose(vectorised, scalar, atol=1e-9)

    def test_band_suboptimality_bounds(self):
        spec = PARAMETERS["dli"]
        sample = np.linspace(0.0, 40.0, 50)
        values = band_suboptimality(
            sample, spec["ideal_low"], spec["ideal_high"], spec["minimum"], spec["maximum"]
        )
        assert np.all(values >= 0.0) and np.all(values <= 1.0)


# ==========================================================================
# Economics
# ==========================================================================
class TestEconomics:
    def test_negative_wholesale_prices_stay_cheap_after_levies(self):
        prices = electricity_price_eur_kwh(np.array([-80.0, 0.0, 200.0]))
        assert prices[0] < prices[1] < prices[2]

    def test_levies_lift_a_zero_price_above_zero(self):
        assert electricity_price_eur_kwh(np.array([0.0]))[0] > 0.0

    def test_commodity_index_is_base_normalised(self):
        futures = pd.DataFrame({
            "time": pd.date_range("2024-01-01", periods=100, freq="1D"),
            "CBOT Wheat": np.linspace(400, 600, 100),
            "CBOT Corn": np.linspace(300, 500, 100),
        })
        index = commodity_index(futures)
        assert len(index) == 100
        assert 0.9 < index.mean() < 1.1

    def test_produce_price_responds_to_the_index(self):
        low = produce_price_eur_kg("tomato", 0.5)
        high = produce_price_eur_kg("tomato", 1.5)
        assert low < high
        assert produce_price_eur_kg("tomato", 1.0) == pytest.approx(
            CROPS["tomato"]["market_ref_eur_kg"]
        )


# ==========================================================================
# Optimiser
# ==========================================================================
class TestOptimiser:
    @pytest.fixture(scope="class")
    def day_slice(self, real_weather):
        dates = pd.to_datetime(real_weather["time"]).dt.date.astype(str).to_numpy()
        di = int(np.where(dates == "2025-03-19")[0][0])
        window = real_weather.iloc[di:di + 24].reset_index(drop=True)
        from greenhouse.sources import fetch_day_ahead_prices, fetch_grid_carbon_intensity

        prices = fetch_day_ahead_prices("NL")["price_eur_mwh"].to_numpy()[di:di + 24]
        carbon = fetch_grid_carbon_intensity("nl")["grid_co2_g_kwh"].to_numpy()[di:di + 24]
        return window, prices, carbon

    def test_optimiser_never_worsens_margin(self, day_slice):
        from greenhouse.optimizer import optimise_day

        window, prices, carbon = day_slice
        result = optimise_day(window, "NL-01", "2025-03-19", prices, carbon,
                              commodity_index_value=1.0)
        assert result.optimised["margin_eur_m2"] >= result.baseline["margin_eur_m2"] - 1e-9

    def test_optimiser_meets_its_latency_budget(self, day_slice):
        from greenhouse.optimizer import optimise_day

        window, prices, carbon = day_slice
        result = optimise_day(window, "NL-01", "2025-03-19", prices, carbon)
        assert result.solve_seconds < 5.0, f"solve took {result.solve_seconds:.1f}s"

    def test_controls_respect_their_bounds(self, day_slice):
        from greenhouse.optimizer import LOWER_BOUNDS, UPPER_BOUNDS, optimise_day

        window, prices, carbon = day_slice
        result = optimise_day(window, "NL-01", "2025-03-19", prices, carbon)
        blocks = result.optimised_controls
        assert blocks.shape == (OPTIMISER_BLOCKS, len(LOWER_BOUNDS))
        assert np.all(blocks >= LOWER_BOUNDS - 1e-9)
        assert np.all(blocks <= UPPER_BOUNDS + 1e-9)

    def test_lighting_never_runs_outside_the_photoperiod(self, day_slice):
        from greenhouse.optimizer import optimise_day

        window, prices, carbon = day_slice
        result = optimise_day(window, "NL-01", "2025-03-19", prices, carbon)
        hourly = result.optimised_hourly
        mask = lighting_mask_for("westland_nl", hourly["hour"].to_numpy())
        assert np.all(hourly.loc[mask == 0, "electric_w_m2"] <= 8.0 + 1e-6)

    def test_carbon_aware_mode_charges_for_carbon(self, day_slice):
        from greenhouse.optimizer import optimise_day

        window, prices, carbon = day_slice
        cheap = optimise_day(window, "NL-01", "2025-03-19", prices, carbon,
                             dispatch_mode="price")
        aware = optimise_day(window, "NL-01", "2025-03-19", prices, carbon,
                             dispatch_mode="carbon_aware", carbon_price_eur_t=200.0)
        assert aware.optimised["carbon_cost_eur_m2"] >= 0.0
        assert cheap.optimised["carbon_cost_eur_m2"] == 0.0


# ==========================================================================
# Provenance
# ==========================================================================
class TestProvenance:
    def test_origin_must_be_declared(self):
        with pytest.raises(ValueError):
            Provenance(dataset="x", origin="made-up", source_name="y")

    def test_registry_reports_measured_share(self):
        registry = ProvenanceRegistry()
        registry.register(Provenance(dataset="a", origin=ORIGIN_MEASURED, source_name="api"))
        registry.register(Provenance(dataset="b", origin=ORIGIN_MODELLED, source_name="physics"))
        registry.register(Provenance(dataset="c", origin=ORIGIN_DERIVED, source_name="join"))
        assert registry.measured_share() == pytest.approx(1 / 3)
        frame = registry.as_frame()
        assert len(frame) == 3
        assert set(frame["Origin"]) == {ORIGIN_MEASURED, ORIGIN_MODELLED, ORIGIN_DERIVED}

    def test_every_real_feed_is_registered_with_a_licence(self):
        from greenhouse.pipeline import load_sources

        _, registry = load_sources()
        measured = [r for r in registry.all() if r.is_measured]
        assert measured, "no measured sources registered"
        for record in measured:
            assert record.licence, f"{record.dataset} has no licence recorded"
            assert record.rows > 0
            assert record.source_url


# ==========================================================================
# Daily aggregation
# ==========================================================================
class TestDailyAggregation:
    def test_daily_summary_grain_and_columns(self, real_weather):
        window = real_weather.iloc[:72].reset_index(drop=True)
        hours = pd.to_datetime(window["time"]).dt.hour.to_numpy()
        controls = baseline_controls(["NL-01"], hours, "westland_nl",
                                     solar=window["shortwave_radiation"].to_numpy())
        daily = summarise_daily(simulate(window, ["NL-01"], controls, "westland_nl"))
        assert len(daily) == 3
        for column in ("growth_g_m2", "gas_m3", "electric_kwh", "dli", "vpd_in_mean",
                       "condensate_l", "transpiration_l"):
            assert column in daily.columns
        assert (daily["growth_g_m2"] >= 0).all()

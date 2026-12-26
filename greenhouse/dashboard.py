"""Streamlit control room for the greenhouse climate & energy arbitrage engine.

Four tabs, in the order an operator would actually use them:

1. **Control Room** -- optimise one zone for one day and see the dispatch.
2. **Arbitrage Explorer** -- sweep many days and show where the money is.
3. **Data & Provenance** -- the real feeds, merged, with their licences.
4. **Model Validation** -- calibration against published yields and the physics
   sanity checks.
"""

from __future__ import annotations

from datetime import date as date_type
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import THEME
from greenhouse.config import (
    CROPS,
    SITES,
    SITE_IDS,
    ZONE_IDS,
    ZONES,
)
from greenhouse.economics import produce_price_eur_kg
from greenhouse.optimizer import OptimisationResult, optimise_day, strategy_table
from greenhouse.pipeline import build_daily_dataset, build_hourly_frame, load_sources, provenance_frame
from utils import apply_theme, metric_card_html

ACCENT = "#E8A33D"
PRICE_COLOR = "#5C6BC0"
CARBON_COLOR = "#2E9E6B"


# ==========================================================================
# Charts
# ==========================================================================
def _market_chart(day: pd.DataFrame, height: int = 320):
    """Day-ahead price and grid carbon intensity for the planning day."""
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=day["time"], y=day["price_eur_mwh"], name="Day-ahead price",
        line=dict(color=PRICE_COLOR, width=2.4), fill="tozeroy",
        fillcolor="rgba(92,107,192,0.12)",
        hovertemplate="%{x|%H:%M}  %{y:.1f} EUR/MWh<extra></extra>",
    ))
    figure.add_trace(go.Scatter(
        x=day["time"], y=day["grid_co2_g_kwh"], name="Grid carbon",
        line=dict(color=CARBON_COLOR, width=2, dash="dot"), yaxis="y2",
        hovertemplate="%{x|%H:%M}  %{y:.0f} gCO2/kWh<extra></extra>",
    ))
    figure.add_hline(y=0, line=dict(color="#9AA5A0", width=1, dash="dash"))
    figure.update_layout(
        yaxis=dict(title="EUR / MWh"),
        yaxis2=dict(title="gCO2eq / kWh", overlaying="y", side="right", showgrid=False),
        hovermode="x unified",
    )
    return apply_theme(figure, height=height, title="Market context — price and carbon")


def _dispatch_chart(baseline: pd.DataFrame, optimised: pd.DataFrame, height: int = 340):
    """Electrical load, baseline versus optimised — the core visual."""
    figure = go.Figure()
    figure.add_trace(go.Bar(
        x=baseline["hour"], y=baseline["electric_w_m2"], name="Baseline load",
        marker_color="#B0BEC5", hovertemplate="%{x}:00  %{y:.0f} W/m2<extra></extra>",
    ))
    figure.add_trace(go.Bar(
        x=optimised["hour"], y=optimised["electric_w_m2"], name="Optimised load",
        marker_color=ACCENT, hovertemplate="%{x}:00  %{y:.0f} W/m2<extra></extra>",
    ))
    figure.update_layout(
        barmode="overlay",
        xaxis=dict(title="Hour (UTC)", dtick=2),
        yaxis=dict(title="Electrical load (W/m2)"),
        legend=dict(orientation="h", y=1.1),
    )
    return apply_theme(figure, height=height, title="Dispatch — where the load lands")


def _temperature_chart(baseline: pd.DataFrame, optimised: pd.DataFrame, day: pd.DataFrame, height: int = 320):
    """Indoor temperature, baseline versus optimised, against the exterior."""
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=day["time"], y=day["temperature_2m"], name="Exterior",
        line=dict(color="#9AA5A0", width=1.4, dash="dot"),
    ))
    figure.add_trace(go.Scatter(
        x=day["time"], y=baseline["t_in"], name="Baseline",
        line=dict(color="#B0BEC5", width=2.2),
    ))
    figure.add_trace(go.Scatter(
        x=day["time"], y=optimised["t_in"], name="Optimised",
        line=dict(color=ACCENT, width=2.6),
    ))
    figure.update_layout(xaxis=dict(title="Hour (UTC)"), yaxis=dict(title="degC"))
    return apply_theme(figure, height=height, title="Indoor temperature trajectory")


def _cost_breakdown_chart(result: OptimisationResult, height: int = 320):
    """Gross margin decomposed, baseline versus optimised."""
    labels = ["Revenue", "Electricity", "Heat", "CO2", "Gross margin"]
    keys = ["revenue_eur_m2", "electricity_cost_eur_m2", "heat_cost_eur_m2",
            "co2_cost_eur_m2", "margin_eur_m2"]
    base = [result.baseline.get(k, 0.0) for k in keys]
    opt = [result.optimised.get(k, 0.0) for k in keys]

    figure = go.Figure()
    figure.add_trace(go.Bar(x=labels, y=base, name="Baseline", marker_color="#B0BEC5",
                            hovertemplate="%{x}: %{y:.4f} EUR/m2<extra></extra>"))
    figure.add_trace(go.Bar(x=labels, y=opt, name="Optimised", marker_color=ACCENT,
                            hovertemplate="%{x}: %{y:.4f} EUR/m2<extra></extra>"))
    figure.add_hline(y=0, line=dict(color="#9AA5A0", width=1))
    figure.update_layout(barmode="group", yaxis=dict(title="EUR / m2 / day"))
    return apply_theme(figure, height=height, title="Margin decomposition")


def _savings_scatter(frame: pd.DataFrame, height: int = 380):
    """Margin gain against price volatility — where the arbitrage lives."""
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=frame["price_std"], y=frame["gain_pct"], mode="markers",
        marker=dict(size=9, color=frame["price_max"], colorscale="OrRd", showscale=True,
                    colorbar=dict(title="peak EUR/MWh", thickness=14), line=dict(width=0)),
        text=frame["date"].astype(str),
        hovertemplate="%{text}<br>volatility %{x:.0f} EUR/MWh<br>gain %{y:.0f}%<extra></extra>",
    ))
    figure.update_layout(
        xaxis=dict(title="Intraday price volatility (std, EUR/MWh)"),
        yaxis=dict(title="Margin gain (%)"),
    )
    return apply_theme(figure, height=height, title="Where the arbitrage lives")


def _monthly_growth_chart(daily: pd.DataFrame, height: int = 340):
    """Mean daily growth by month, per crop — the seasonal calibration check."""
    frame = daily.copy()
    frame["month"] = pd.to_datetime(frame["date"]).dt.month
    pivot = frame.pivot_table(index="month", columns="crop", values="growth_g_m2", aggfunc="mean")
    figure = go.Figure()
    palette = [THEME["primary"], THEME["secondary"], ACCENT, THEME["high"], "#7E57C2", "#5C6BC0"]
    for i, crop in enumerate(pivot.columns):
        figure.add_trace(go.Scatter(
            x=pivot.index, y=pivot[crop], name=CROPS[crop]["label"], mode="lines+markers",
            line=dict(color=palette[i % len(palette)], width=2),
        ))
    figure.update_layout(
        xaxis=dict(title="Month", dtick=1),
        yaxis=dict(title="Mean daily growth (g/m2)"),
    )
    return apply_theme(figure, height=height, title="Seasonal growth profile")


# ==========================================================================
# Cached compute
# ==========================================================================
@st.cache_data(show_spinner=False)
def _save_bundle():
    """Watermark so cache keys change if the underlying modules change."""
    return True


def _day_slice(hourly: pd.DataFrame, target: date_type) -> Tuple[pd.DataFrame, int]:
    dates = pd.to_datetime(hourly["time"]).dt.date.to_numpy()
    matches = np.where(dates == target)[0]
    if len(matches) == 0:
        return pd.DataFrame(), -1
    start = int(matches[0])
    return hourly.iloc[start:start + 24].reset_index(drop=True), start


def _run_optimisation(hourly, zone_id, target, mode, carbon_price, index_value) -> Optional[OptimisationResult]:
    day, start = _day_slice(hourly, target)
    if day.empty:
        return None
    price = hourly["price_eur_mwh"].to_numpy()[start:start + 24]
    carbon = hourly["grid_co2_g_kwh"].to_numpy()[start:start + 24]
    return optimise_day(
        day, zone_id, str(target), price, carbon,
        commodity_index_value=index_value, dispatch_mode=mode,
        carbon_price_eur_t=carbon_price,
    )


# ==========================================================================
# Sidebar
# ==========================================================================
def _sidebar(hourly: pd.DataFrame) -> Dict[str, object]:
    with st.sidebar:
        st.markdown("## Greenhouse Control")
        st.caption("Multi-zone climate & energy arbitrage")
        st.divider()

        site_id = st.selectbox(
            "Site", SITE_IDS, index=0,
            format_func=lambda key: SITES[key]["label"],
            help="Sets the weather, the bidding zone and the carbon intensity series.",
        )
        zones = [z for z in ZONE_IDS if ZONES[z]["site_id"] == site_id]
        zone_id = st.selectbox(
            "Zone", zones, index=0, format_func=lambda key: ZONES[key]["label"],
        )
        available = pd.to_datetime(hourly["time"]).dt.date
        target = st.date_input(
            "Planning day", value=date_type(2025, 3, 19),
            min_value=available.min(), max_value=available.max(),
            help="Any day in the historical window; prices and weather are real.",
        )
        st.divider()
        mode = st.radio(
            "Dispatch mode", ["price", "carbon_aware"], index=0,
            key="dispatch_mode",
            format_func=lambda m: "Cost minimisation" if m == "price" else "Carbon aware",
            help="Carbon-aware pricing shifts load away from dirty hours even when they are cheap.",
        )
        carbon_price = st.slider(
            "Carbon shadow price", 0, 200, 68, step=2, format="%d EUR/t",
            disabled=(mode != "carbon_aware"),
            help="Internal price on grid carbon used only in carbon-aware mode.",
        )
        st.divider()
        if st.button("Rebuild data caches", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        st.caption(
            f"{len(hourly):,} real hourly records · "
            f"{pd.to_datetime(hourly['time']).dt.date.nunique():,} days"
        )

    return {
        "site_id": site_id, "zone_id": zone_id, "target": target,
        "mode": mode, "carbon_price": float(carbon_price),
    }


# ==========================================================================
# Tabs
# ==========================================================================
def _control_room(hourly, daily, ctx) -> None:
    frames, _ = load_sources()
    index_value = float(np.nanmean(hourly["commodity_index"])) if "commodity_index" in hourly else 1.0

    with st.spinner("Solving the dispatch..."):
        result = _run_optimisation(
            hourly, ctx["zone_id"], ctx["target"], ctx["mode"], ctx["carbon_price"], index_value
        )
    if result is None:
        st.warning("No data for that day. Pick another date.")
        return

    zone = ZONES[ctx["zone_id"]]
    st.markdown(
        f"#### {zone['label']} · {CROPS[zone['crop']]['label']} · {result.date}"
    )

    cards = st.columns(4)
    specs = [
        ("Baseline margin", f"{result.baseline['margin_eur_m2']:.4f}", "EUR/m2/day",
         "Conventional price-blind policy", "#B0BEC5"),
        ("Optimised margin", f"{result.optimised['margin_eur_m2']:.4f}", "EUR/m2/day",
         f"{result.margin_gain_pct:+.0f}% versus baseline", ACCENT),
        ("Energy cost", f"{result.optimised['electricity_cost_eur_m2'] + result.optimised['heat_cost_eur_m2']:.4f}",
         "EUR/m2/day", f"{result.energy_gain_pct:.0f}% cheaper", THEME["secondary"]),
        ("Saleable yield", f"{result.optimised['harvestable_kg_m2']:.4f}", "kg/m2/day",
         f"baseline {result.baseline['harvestable_kg_m2']:.4f}", THEME["primary"]),
    ]
    for column, (label, value, unit, caption, accent) in zip(cards, specs):
        with column:
            st.markdown(metric_card_html(label, value, unit=unit, caption=caption, accent=accent),
                        unsafe_allow_html=True)

    st.write("")
    day, _ = _day_slice(hourly, ctx["target"])
    st.plotly_chart(_market_chart(day), key="gh_market")
    st.plotly_chart(_dispatch_chart(result.baseline_hourly, result.optimised_hourly), key="gh_dispatch")
    st.plotly_chart(_temperature_chart(result.baseline_hourly, result.optimised_hourly, day), key="gh_temp")

    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(_cost_breakdown_chart(result), key="gh_costs")
    with right:
        st.markdown("**Decision schedule (6-hour blocks)**")
        st.dataframe(strategy_table(result), hide_index=True)
        st.caption(
            f"Solved in {result.solve_seconds:.2f}s over {result.n_evaluations} generations · "
            f"{result.dispatch_mode.replace('_', ' ')} mode"
        )

    with st.expander("Full economic breakdown", expanded=False):
        st.dataframe(pd.DataFrame(result.summary_rows()), hide_index=True)
    with st.expander("Assumptions, stated plainly", expanded=False):
        st.markdown(
            f"""
- The **baseline** is a competent price-blind regime: crop-specific day/night
  setpoints, demand-gated lighting, daytime CO2 enrichment, night screen.
- Produce price level is a documented reference
  ({produce_price_eur_kg(zone['crop'], index_value):.2f} EUR/kg for {CROPS[zone['crop']]['label']}),
  modulated by the real commodity futures index ({index_value:.3f}).
- Electricity is the real hourly day-ahead price plus levies; gas is a
  TTF-referenced constant with the EU ETS allowance applied.
- Interior climate is **simulated** by the physics model, not measured.
"""
        )


def _arbitrage_explorer(hourly, ctx) -> None:
    st.markdown("### Where does the arbitrage actually live?")
    st.caption(
        "Optimises a sample of days and plots the margin gain against intraday price "
        "volatility. Low-volatility days give the optimiser little to work with; the "
        "money is in the spread."
    )

    controls = st.columns([1, 1, 1])
    with controls[0]:
        sample_days = st.slider("Days to sample", 10, 60, 24, step=2)
    with controls[1]:
        zone_id = st.selectbox("Zone", [z for z in ZONE_IDS if ZONES[z]["site_id"] == ctx["site_id"]],
                               index=0, format_func=lambda k: ZONES[k]["label"], key="ex_zone")
    with controls[2]:
        run = st.button("Run sweep", type="primary", use_container_width=True)

    if not run:
        st.info("Pick a sample size and run the sweep.")
        return

    dates = pd.to_datetime(hourly["time"]).dt.date
    unique_days = np.array(sorted(dates.unique()))
    # Sample evenly across the window so every season is represented.
    chosen = unique_days[np.linspace(0, len(unique_days) - 1, sample_days).astype(int)]
    index_value = float(np.nanmean(hourly["commodity_index"])) if "commodity_index" in hourly else 1.0

    records = []
    progress = st.progress(0.0, text="Optimising days...")
    for position, day in enumerate(chosen):
        result = _run_optimisation(
            hourly, zone_id, day, ctx["mode"], ctx["carbon_price"], index_value
        )
        if result is not None:
            s = _day_slice(hourly, day)[0]
            records.append({
                "date": day,
                "price_std": float(s["price_eur_mwh"].std()),
                "price_max": float(s["price_eur_mwh"].max()),
                "price_min": float(s["price_eur_mwh"].min()),
                "baseline_margin": result.baseline["margin_eur_m2"],
                "optimised_margin": result.optimised["margin_eur_m2"],
                "gain": result.margin_gain,
                "gain_pct": result.margin_gain_pct,
                "energy_saved": result.energy_gain_pct,
            })
        progress.progress((position + 1) / len(chosen), text=f"Optimising {day}")
    progress.empty()

    frame = pd.DataFrame(records)
    if frame.empty:
        st.warning("No days could be scored.")
        return

    totals = st.columns(4)
    totals[0].metric("Days optimised", len(frame))
    totals[1].metric("Mean margin gain", f"{frame['gain'].mean():+.4f} EUR/m2/d")
    totals[2].metric("Best day", f"{frame['gain_pct'].max():+.0f}%")
    totals[3].metric("Cumulative gain", f"{frame['gain'].sum():+.3f} EUR/m2")

    st.plotly_chart(_savings_scatter(frame), key="gh_scatter")

    st.markdown("**Cumulative margin advantage**")
    ordered = frame.sort_values("date")
    cumulative = go.Figure()
    cumulative.add_trace(go.Scatter(
        x=ordered["date"], y=ordered["gain"].cumsum(), mode="lines+markers",
        line=dict(color=ACCENT, width=2.6), fill="tozeroy",
        fillcolor="rgba(232,163,61,0.18)",
        hovertemplate="%{x}<br>cumulative %{y:.3f} EUR/m2<extra></extra>",
    ))
    cumulative.update_layout(xaxis=dict(title=""), yaxis=dict(title="Cumulative gain (EUR/m2)"))
    st.plotly_chart(apply_theme(cumulative, height=320, title=""), key="gh_cumulative")

    with st.expander("Per-day results", expanded=False):
        st.dataframe(frame.round(4), hide_index=True)
    st.download_button(
        "Download sweep (CSV)", frame.to_csv(index=False).encode("utf-8"),
        f"arbitrage_sweep_{ctx['site_id']}.csv", "text/csv",
    )


def _data_tab(hourly, daily, ctx) -> None:
    st.markdown("### Real data feeds")
    st.caption(
        "Four of the six sources are streamed from public APIs under a clear licence; "
        "interior climate is simulated by the physics model. Nothing is mislabelled."
    )
    st.dataframe(provenance_frame(), hide_index=True)

    st.markdown("### Merged hourly frame")
    st.caption(f"{len(hourly):,} rows · {hourly.shape[1]} columns · joined on the UTC hour index")
    st.dataframe(hourly.head(200), hide_index=True)

    columns = ["price_eur_mwh", "grid_co2_g_kwh", "temperature_2m",
               "shortwave_radiation", "renewable_share", "commodity_index"]
    available = [c for c in columns if c in hourly.columns]
    trimmed = hourly.head(24 * 60)
    figure = go.Figure()
    for i, column in enumerate(available):
        figure.add_trace(go.Scatter(
            x=trimmed["time"], y=trimmed[column], name=column, mode="lines",
            line=dict(width=1.4),
        ))
    figure.update_layout(xaxis=dict(title=""), yaxis=dict(title="value (mixed units)"))
    st.plotly_chart(apply_theme(figure, height=340, title="First 60 days of the merged frame"),
                    key="gh_series")

    st.markdown("### Generation mix context")
    country = SITES[ctx["site_id"]]["generation_country"]
    frames, _ = load_sources()
    mix = frames.get(f"generation_mix::{country}")
    if mix is not None and "renewable_share" in mix.columns:
        sample = mix.iloc[::24]
        chart = go.Figure(go.Scatter(
            x=sample["time"], y=sample["renewable_share"] * 100, mode="lines",
            line=dict(color=THEME["primary"], width=1.6), fill="tozeroy",
            fillcolor="rgba(46,125,50,0.12)",
            hovertemplate="%{x}<br>%{y:.1f}% renewable<extra></extra>",
        ))
        chart.update_layout(yaxis=dict(title="Renewable share (%)", range=[0, 100]))
        st.plotly_chart(apply_theme(chart, height=320, title=f"{country.upper()} renewable share"),
                        key="gh_renewable")

    st.markdown("### Daily modelled dataset")
    st.caption(f"{len(daily):,} zone-days · {daily.shape[1]} columns")
    st.dataframe(daily.head(200), hide_index=True)


def _validation_tab(daily, ctx) -> None:
    st.markdown("### Calibration against published commercial yields")
    st.caption(
        "The light-use coefficient of each crop is fitted so modelled annual production "
        "lands on the midpoint of its published Dutch/Spanish commercial range. This is "
        "the model's only free parameter."
    )
    benchmarks = {
        "tomato": (55, 70), "cucumber": (60, 80), "sweet_pepper": (25, 35),
        "lettuce": (30, 45), "strawberry": (8, 15), "basil": (5, 15),
    }
    frame = daily.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    years = max(frame["date"].dt.year.nunique(), 1)
    rows = []
    for crop, (low, high) in benchmarks.items():
        subset = frame[frame["crop"] == crop]
        if subset.empty:
            continue
        annual = subset["growth_g_m2"].sum() / subset["zone_id"].nunique() / years / 1000.0
        rows.append({
            "Crop": CROPS[crop]["label"],
            "Modelled (kg/m2/yr)": round(annual, 1),
            "Benchmark": f"{low}-{high}",
            "Status": "OK" if low <= annual <= high else ("HIGH" if annual > high else "LOW"),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    st.markdown("### Seasonal growth profile")
    st.plotly_chart(_monthly_growth_chart(frame), key="gh_seasonal")

    st.markdown("### Physics sanity checks")
    st.caption("The invariants below are what the model review caught. Each is now enforced.")
    checks = [
        ("Idle boiler does not cool the house",
         "With the setpoint below the house temperature the pipe loop is off, not a heat sink. "
         "A low setpoint must not collapse indoor temperature within hours."),
        ("Transpiration cools the canopy",
         "Evaporative load is a first-order term in the energy balance, not an omission."),
        ("Vapour pressure cannot exceed saturation",
         "Condensation removes the excess; without it RH pins at 100 % and VPD collapses to zero."),
        ("VPD penalty is floored, not a hard cut-off",
         "Stomatal closure throttles assimilation; it does not switch it off. A hard band "
         "blocked 51 % of summer light."),
        ("Summer outgrows winter",
         "Growth must track light: July must exceed January on the same policy."),
    ]
    for title, detail in checks:
        st.markdown(f"- **{title}** — {detail}")

    st.markdown("### Daily climate stress")
    if "climate_stress_class" in daily.columns:
        counts = daily["climate_stress_class"].value_counts() * 100.0 / len(daily)
        columns = st.columns(3)
        for column, label in zip(columns, ["Optimal", "Watch", "Intervention"]):
            with column:
                st.markdown(
                    metric_card_html(label, f"{counts.get(label, 0):.1f}", unit="%",
                                     caption="of zone-days",
                                     accent={"Optimal": THEME["low"], "Watch": ACCENT,
                                             "Intervention": THEME["high"]}.get(label, THEME["primary"])),
                    unsafe_allow_html=True,
                )


# ==========================================================================
# Entry point
# ==========================================================================
def render_app() -> None:
    """Render the greenhouse domain. Called by the top-level app shell."""
    try:
        frames, _ = load_sources()
    except Exception as error:  # pragma: no cover - network dependent
        st.error("The real data sources could not be loaded.")
        st.exception(error)
        st.stop()
        return

    site_id = st.session_state.get("gh_site", SITE_IDS[0])
    try:
        hourly = build_hourly_frame(site_id)
    except Exception as error:  # pragma: no cover
        st.error("Failed to assemble the hourly frame.")
        st.exception(error)
        return

    ctx = _sidebar(hourly)
    hourly = build_hourly_frame(ctx["site_id"])

    st.markdown(
        f"""
        <div class="hero">
          <h1>Greenhouse Climate &amp; Energy Arbitrage</h1>
          <p>{SITES[ctx['site_id']]['label']} · multi-zone commercial glasshouse ·
             {len(hourly):,} real hourly records · {len(ZONES):,} zones configured</p>
          <span class="pill">Real day-ahead prices</span>
          <span class="pill">Real grid carbon</span>
          <span class="pill">Real weather &amp; solar</span>
          <span class="pill">Physics-based crop model</span>
          <span class="pill">Margin optimisation</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    daily = build_daily_dataset(ctx["site_id"])

    tabs = st.tabs(["Control Room", "Arbitrage Explorer", "Data & Provenance", "Model Validation"])
    with tabs[0]:
        _control_room(hourly, daily, ctx)
    with tabs[1]:
        _arbitrage_explorer(hourly, ctx)
    with tabs[2]:
        _data_tab(hourly, daily, ctx)
    with tabs[3]:
        _validation_tab(daily, ctx)


__all__ = ["render_app"]

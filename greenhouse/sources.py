"""Real-data connectors for the greenhouse domain.

Every function here reaches a public, key-free, licence-clear source and caches
the result to ``data/greenhouse/raw``. Nothing in this module is simulated.

===================  ==================================================  ================
Feed                 Endpoint                                            Licence
===================  ==================================================  ================
Exterior weather     Open-Meteo Historical Weather API                   CC BY 4.0
Live forecast        Open-Meteo Forecast API                             CC BY 4.0
Day-ahead prices     Energy-Charts (Fraunhofer ISE / Bundesnetzagentur)  CC BY 4.0
Grid carbon          Energy-Charts ``co2eq`` (Fraunhofer ISE)            CC BY 4.0
Generation mix       Energy-Charts ``public_power`` (Fraunhofer ISE)     CC BY 4.0
Crop futures         Yahoo Finance chart API                             Vendor terms
FX rate              Yahoo Finance chart API                             Vendor terms
===================  ==================================================  ================

The connectors are deliberately boring: HTTP with bounded retries, a disk cache,
a canonical hourly UTC index, and explicit unit handling.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from core.provenance import (
    ORIGIN_DERIVED,
    ORIGIN_MEASURED,
    Provenance,
    ProvenanceRegistry,
)
from greenhouse.config import (
    EMISSION_FACTORS_KG_PER_KWH,
    FX_SYMBOL,
    FUTURES_SYMBOLS,
    GH_RAW_DIR,
    SIM_END,
    SIM_START,
    SITES,
)
from utils import get_logger

logger = get_logger("greenhouse.sources")

HTTP_HEADERS: Dict[str, str] = {
    "User-Agent": "AgroTech-GreenhouseEngine/1.0 (+research)",
    "Accept": "application/json,*/*",
}

OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
ENERGY_CHARTS = "https://api.energy-charts.info"
YAHOO_CHART = "https://query1.finance.yahoo.com/v8/finance/chart"

ARCHIVE_HOURLY_VARIABLES: Tuple[str, ...] = (
    "temperature_2m",
    "relative_humidity_2m",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "wind_speed_10m",
    "cloud_cover",
    "precipitation",
    "et0_fao_evapotranspiration",
)

FORECAST_HOURLY_VARIABLES: Tuple[str, ...] = (
    "temperature_2m",
    "relative_humidity_2m",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "wind_speed_10m",
    "cloud_cover",
    "precipitation",
)

#: Generation series that count towards the renewable share.
RENEWABLE_SOURCES = {
    "Biomass", "Geothermal", "Hydro Run-of-River", "Hydro water reservoir",
    "Hydro pumped storage", "Wind offshore", "Wind onshore", "Solar",
}


# ==========================================================================
# HTTP plumbing
# ==========================================================================
def _http_json(url: str, timeout: int = 90, retries: int = 4, backoff: float = 2.0) -> object:
    """GET a JSON document with bounded retries and exponential backoff."""
    last_error: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers=HTTP_HEADERS)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            last_error = error
            if attempt == retries:
                break
            pause = backoff ** attempt
            logger.warning(
                "Request failed (%s/%s): %s -- retrying in %.1fs", attempt, retries, error, pause
            )
            time.sleep(pause)
    raise RuntimeError(f"Failed to fetch {url} after {retries} attempts: {last_error}")


def _cache_path(name: str) -> Path:
    return GH_RAW_DIR / f"{name}.csv"


def _load_or_fetch(
    cache_name: str, fetcher: Callable[[], pd.DataFrame], force: bool = False
) -> Tuple[pd.DataFrame, bool]:
    """Return ``(frame, from_cache)``, reading the disk cache when it exists."""
    path = _cache_path(cache_name)
    if path.exists() and not force:
        return pd.read_csv(path, parse_dates=["time"]), True
    frame = fetcher()
    frame.to_csv(path, index=False)
    return frame, False


def utc_index(start: str, end: str) -> pd.DatetimeIndex:
    """Canonical hourly UTC index covering ``start`` .. ``end`` inclusive."""
    return pd.date_range(
        pd.Timestamp(start, tz="UTC"),
        pd.Timestamp(end, tz="UTC") + pd.Timedelta(hours=23),
        freq="1h",
    )


def _to_utc(values) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(pd.Series(list(values)), utc=True))


def _hourly(frame: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Resample an irregular series onto the canonical hourly UTC index."""
    aggregated = frame.set_index("time").resample("1h").mean()
    aggregated = aggregated.reindex(index)
    aggregated = aggregated.interpolate(limit_direction="both").ffill().bfill()
    return aggregated.reset_index(names="time")


# ==========================================================================
# Exterior weather -- Open-Meteo
# ==========================================================================
def fetch_open_meteo_archive(
    site_id: str, start: str = SIM_START, end: str = SIM_END, force: bool = False
) -> pd.DataFrame:
    """Hourly historical exterior meteorology and solar radiation for one site."""
    site = SITES[site_id]
    query = urllib.parse.urlencode({
        "latitude": site["latitude"],
        "longitude": site["longitude"],
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(ARCHIVE_HOURLY_VARIABLES),
        "timezone": "UTC",
        "wind_speed_unit": "ms",
    })

    def fetch() -> pd.DataFrame:
        payload = _http_json(f"{OPEN_METEO_ARCHIVE}?{query}")
        hourly = payload["hourly"]
        frame = pd.DataFrame({"time": _to_utc(hourly["time"])})
        for variable in ARCHIVE_HOURLY_VARIABLES:
            frame[variable] = pd.to_numeric(pd.Series(hourly.get(variable)), errors="coerce")
        return _hourly(frame, utc_index(start, end))

    frame, cached = _load_or_fetch(f"openmeteo_archive__{site_id}", fetch, force=force)
    logger.info(
        "Exterior weather %s: %s rows (%s)", site_id, len(frame), "cache" if cached else "downloaded"
    )
    return frame


def fetch_live_forecast(site_id: str, past_days: int = 1, forecast_days: int = 3) -> pd.DataFrame:
    """Live exterior forecast for the 'optimise today' control path. Never cached."""
    site = SITES[site_id]
    query = urllib.parse.urlencode({
        "latitude": site["latitude"],
        "longitude": site["longitude"],
        "hourly": ",".join(FORECAST_HOURLY_VARIABLES + ("vapour_pressure_deficit",)),
        "timezone": "UTC",
        "past_days": past_days,
        "forecast_days": forecast_days,
        "wind_speed_unit": "ms",
    })
    payload = _http_json(f"{OPEN_METEO_FORECAST}?{query}")
    hourly = payload["hourly"]
    frame = pd.DataFrame({"time": _to_utc(hourly["time"])})
    for variable in FORECAST_HOURLY_VARIABLES + ("vapour_pressure_deficit",):
        frame[variable] = pd.to_numeric(pd.Series(hourly.get(variable)), errors="coerce")
    return frame.dropna(subset=["temperature_2m"]).reset_index(drop=True)


# ==========================================================================
# Electricity market -- Energy-Charts
# ==========================================================================
def fetch_day_ahead_prices(
    zone: str, start: str = SIM_START, end: str = SIM_END, force: bool = False
) -> pd.DataFrame:
    """Hourly wholesale day-ahead price in EUR/MWh. Real, and can be negative."""
    query = urllib.parse.urlencode({"bzn": zone, "start": start, "end": end})

    def fetch() -> pd.DataFrame:
        payload = _http_json(f"{ENERGY_CHARTS}/price?{query}")
        frame = pd.DataFrame({
            "time": _to_utc(pd.to_datetime(payload["unix_seconds"], unit="s", utc=True)),
            "price_eur_mwh": pd.to_numeric(pd.Series(payload["price"]), errors="coerce"),
        }).dropna(subset=["price_eur_mwh"])
        return _hourly(frame, utc_index(start, end))

    frame, cached = _load_or_fetch(f"energy_charts_price__{zone}", fetch, force=force)
    logger.info(
        "Day-ahead price %s: %s rows, min %.1f max %.1f EUR/MWh (%s)",
        zone, len(frame), frame["price_eur_mwh"].min(), frame["price_eur_mwh"].max(),
        "cache" if cached else "downloaded",
    )
    return frame


def _quarter_chunks(start: str, end: str, months: int = 3) -> List[Tuple[str, str]]:
    """Split a date range into bounded chunks so responses stay a sane size."""
    chunks: List[Tuple[str, str]] = []
    cursor = pd.Timestamp(start)
    final = pd.Timestamp(end)
    while cursor <= final:
        stop = min(cursor + pd.DateOffset(months=months) - pd.Timedelta(days=1), final)
        chunks.append((cursor.date().isoformat(), stop.date().isoformat()))
        cursor = stop + pd.Timedelta(days=1)
    return chunks


def fetch_grid_carbon_intensity(
    country: str, start: str = SIM_START, end: str = SIM_END, force: bool = False
) -> pd.DataFrame:
    """Hourly grid carbon intensity in gCO2eq/kWh for one bidding zone.

    Derived from the zone's own generation mix using published lifecycle emission
    factors, rather than taken from the Energy-Charts ``co2eq`` endpoint.

    That endpoint is deliberately not used here: it **ignores the ``bzn``
    parameter** and returns the same series for NL, ES, DE-LU and FR alike
    (verified by direct probe). Using it would have silently given both sites an
    identical carbon profile, which would make the carbon-aware dispatch mode
    meaningless. The generation mix, by contrast, *is* zone-specific.

    The result is therefore registered as ``derived``, not ``measured``: real
    generation data combined with published emission factors.
    """
    mix = fetch_generation_mix(country, start=start, end=end, force=force)
    carbon = derive_carbon_intensity(mix)
    frame = pd.DataFrame({
        "time": mix["time"].to_numpy(),
        "grid_co2_g_kwh": carbon["grid_co2_g_kwh"].to_numpy(),
        "carbon_coverage": carbon["carbon_coverage"].to_numpy(),
    })
    logger.info(
        "Grid carbon %s (derived from mix): mean %.1f gCO2eq/kWh, classified coverage %.0f%%",
        country, frame["grid_co2_g_kwh"].mean(), frame["carbon_coverage"].mean() * 100,
    )
    return frame


def derive_carbon_intensity(mix: pd.DataFrame) -> pd.DataFrame:
    """Carbon intensity of the generation mix, plus its classification coverage.

    Intensity is computed over generation whose fuel type is **known**, and the
    share of generation that is unclassified is returned alongside it. The
    Energy-Charts mix contains an ``Others`` residual that is 34 % of Dutch
    generation and is dominated by distributed solar; folding it in with a fossil
    factor would overstate Dutch intensity substantially, so it is excluded and
    surfaced as a coverage figure instead. Spain's mix is ~100 % classified, so
    the two sites are not equally uncertain and the UI says so.
    """
    sources = [c for c in mix.columns if c in EMISSION_FACTORS_KG_PER_KWH]
    total_all = mix[[c for c in mix.columns if c in EMISSION_FACTORS_KG_PER_KWH or c == "Others"]] \
        if "Others" in mix.columns else mix[sources]
    total_all = total_all.clip(lower=0.0).fillna(0.0).sum(axis=1)

    if not sources:
        return pd.DataFrame({"grid_co2_g_kwh": np.nan, "carbon_coverage": np.nan}, index=mix.index)

    generation = mix[sources].clip(lower=0.0).fillna(0.0)
    factors = np.array([EMISSION_FACTORS_KG_PER_KWH[c] for c in sources], dtype=float)
    classified = generation.to_numpy().sum(axis=1)
    emissions = generation.to_numpy() @ factors

    intensity = np.divide(
        emissions, classified, out=np.full_like(classified, np.nan, dtype=float), where=classified > 0.0
    )
    coverage = np.divide(
        classified, total_all.to_numpy(), out=np.full_like(classified, np.nan, dtype=float),
        where=total_all.to_numpy() > 0.0,
    )
    return pd.DataFrame(
        {"grid_co2_g_kwh": intensity * 1000.0, "carbon_coverage": np.clip(coverage, 0.0, 1.0)},
        index=mix.index,
    )


def fetch_generation_mix(
    country: str, start: str = SIM_START, end: str = SIM_END, force: bool = False
) -> pd.DataFrame:
    """Hourly generation by source in MW, plus a derived renewable share.

    ``country`` is a **lowercase ISO-2 code**, and the parameter name is
    ``country`` -- not ``bzn``. Passing ``bzn`` here is silently ignored and the
    endpoint falls back to Germany, which would give every site an identical
    generation mix. Verified by direct probe: ``country=nl`` returns 10.4 GW mean
    generation against 11.9 GW mean load, matching published Dutch figures.
    """
    def fetch() -> pd.DataFrame:
        pieces = []
        for chunk_start, chunk_end in _quarter_chunks(start, end):
            query = urllib.parse.urlencode({"country": country, "start": chunk_start, "end": chunk_end})
            payload = _http_json(f"{ENERGY_CHARTS}/public_power?{query}", timeout=150)
            frame = pd.DataFrame({
                "time": _to_utc(pd.to_datetime(payload["unix_seconds"], unit="s", utc=True))
            })
            for series in payload["production_types"]:
                frame[series["name"]] = pd.to_numeric(pd.Series(series["data"]), errors="coerce")
            pieces.append(frame)
            time.sleep(0.35)
        combined = pd.concat(pieces, ignore_index=True).drop_duplicates(subset="time").sort_values("time")
        return add_renewable_share(_hourly(combined, utc_index(start, end)))

    frame, cached = _load_or_fetch(f"energy_charts_generation__{country}", fetch, force=force)
    # Re-applied on the cached path so caches written before this column existed
    # still come back complete.
    frame = add_renewable_share(frame)
    logger.info(
        "Generation mix %s: %s rows, renewable share %.1f%% (%s)",
        country, len(frame), frame["renewable_share"].mean() * 100,
        "cache" if cached else "downloaded",
    )
    return frame


def add_renewable_share(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive the renewable share of generation from the source columns.

    Idempotent, and safe to re-apply to a cached frame: the generation column set
    is taken from the emission-factor table by name rather than inferred from
    "every column that is not a timestamp", so re-running cannot mistake a
    previously derived column for a generation source.
    """
    frame = frame.copy()
    sources = [c for c in frame.columns if c in EMISSION_FACTORS_KG_PER_KWH]
    if not sources:
        return frame
    matrix = frame[sources].clip(lower=0.0).fillna(0.0)
    total = matrix.sum(axis=1)
    renewable = matrix[[c for c in sources if c in RENEWABLE_SOURCES]].sum(axis=1)
    frame["renewable_share"] = (renewable / total.replace(0.0, pd.NA)).astype(float).clip(0.0, 1.0)
    frame["total_generation_mw"] = total
    frame["renewable_generation_mw"] = renewable
    return frame


# ==========================================================================
# Commodity futures -- Yahoo Finance
# ==========================================================================
def fetch_price_history(symbol: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    """Daily close history for one Yahoo Finance symbol."""
    query = urllib.parse.urlencode({"interval": interval, "range": period})
    payload = _http_json(f"{YAHOO_CHART}/{urllib.parse.quote(symbol)}?{query}")
    chart = payload.get("chart", {})
    if chart.get("error"):
        raise RuntimeError(f"Yahoo Finance error for {symbol}: {chart['error']}")
    result = chart["result"][0]
    timestamps = result.get("timestamp") or []
    closes = result["indicators"]["quote"][0].get("close") or []
    if not timestamps:
        raise RuntimeError(f"Yahoo Finance returned no data for {symbol}")
    frame = pd.DataFrame({
        "time": _to_utc(pd.to_datetime(pd.Series(timestamps), unit="s", utc=True)).normalize(),
        "value": pd.to_numeric(pd.Series(closes), errors="coerce"),
    })
    frame = frame.dropna(subset=["value"]).drop_duplicates(subset="time").sort_values("time")
    frame["time"] = frame["time"].dt.tz_convert("UTC").dt.tz_localize(None)
    return frame.reset_index(drop=True)


def fetch_futures_basket(period: str = "5y", force: bool = False) -> pd.DataFrame:
    """Daily closes for the commodity futures basket, pivoted to one column per symbol.

    Five years are requested so the series comfortably spans the simulation
    window rather than starting part-way through it.
    """
    def fetch() -> pd.DataFrame:
        series: Dict[str, pd.Series] = {}
        for symbol, meta in FUTURES_SYMBOLS.items():
            try:
                history = fetch_price_history(symbol, period=period)
                series[meta["label"]] = history.set_index("time")["value"]
                logger.info("Futures %s (%s): %s sessions", symbol, meta["label"], len(history))
            except Exception as error:  # pragma: no cover - network dependent
                logger.warning("Skipping futures symbol %s: %s", symbol, error)
            time.sleep(1.1)
        if not series:
            raise RuntimeError("No futures symbols could be retrieved")
        frame = pd.DataFrame(series).sort_index()
        frame.index.name = "time"
        return frame.interpolate(limit_direction="both").reset_index()

    frame, cached = _load_or_fetch("yahoo_futures_basket", fetch, force=force)
    logger.info("Futures basket: %s sessions (%s)", len(frame), "cache" if cached else "downloaded")
    return frame


def fetch_fx_rate(period: str = "5y", force: bool = False) -> pd.DataFrame:
    """Daily EUR/USD reference rate."""
    def fetch() -> pd.DataFrame:
        history = fetch_price_history(FX_SYMBOL, period=period)
        return history.rename(columns={"value": "eur_usd"})

    frame, cached = _load_or_fetch("yahoo_fx_eurusd", fetch, force=force)
    logger.info("FX EUR/USD: %s sessions (%s)", len(frame), "cache" if cached else "downloaded")
    return frame


# ==========================================================================
# Bundle assembly
# ==========================================================================
def build_source_bundle(
    force: bool = False, include_generation: bool = True
) -> Tuple[Dict[str, pd.DataFrame], ProvenanceRegistry]:
    """Download (or load from cache) every real feed, and register its provenance.

    ``include_generation`` is accepted for compatibility; the generation mix is
    always fetched because grid carbon intensity is derived from it.
    """
    registry = ProvenanceRegistry()
    frames: Dict[str, pd.DataFrame] = {}
    coverage = f"{SIM_START} to {SIM_END}"

    for site_id, site in SITES.items():
        weather = fetch_open_meteo_archive(site_id, force=force)
        frames[f"exterior_weather::{site_id}"] = weather
        registry.register(Provenance(
            dataset=f"exterior_weather__{site_id}", origin=ORIGIN_MEASURED,
            source_name="Open-Meteo Historical Weather API",
            source_url="https://open-meteo.com/en/docs/historical-weather-api",
            licence="CC BY 4.0", rows=len(weather), coverage=coverage, resolution="hourly",
            notes=f"Exterior temperature, humidity, solar radiation, wind and reference ET at {site['label']}.",
            citations=["Zippenfenig, P. (2023). Open-Meteo.com Weather API."],
        ))

    # Bidding zone keys the price feed; lowercase ISO-2 country keys generation.
    zone_country: Dict[str, str] = {}
    for site in SITES.values():
        zone_country.setdefault(site["bidding_zone"], site["generation_country"])

    for zone, country in zone_country.items():
        prices = fetch_day_ahead_prices(zone, force=force)
        frames[f"grid_prices::{zone}"] = prices
        registry.register(Provenance(
            dataset=f"grid_prices__{zone}", origin=ORIGIN_MEASURED,
            source_name="Energy-Charts day-ahead price (Fraunhofer ISE / Bundesnetzagentur)",
            source_url="https://api.energy-charts.info/",
            licence="CC BY 4.0", rows=len(prices), coverage=coverage, resolution="hourly",
            notes="Wholesale day-ahead electricity price, EUR/MWh. Negative values are genuine oversupply events.",
            citations=["Fraunhofer ISE Energy-Charts, Bundesnetzagentur SMARD"],
        ))

        generation = fetch_generation_mix(country, force=force)
        frames[f"generation_mix::{country}"] = generation
        registry.register(Provenance(
            dataset=f"generation_mix__{country}", origin=ORIGIN_MEASURED,
            source_name="Energy-Charts public_power (Fraunhofer ISE)",
            source_url="https://api.energy-charts.info/",
            licence="CC BY 4.0", rows=len(generation), coverage=coverage, resolution="hourly",
            notes="Generation by source in MW. Zone-specific; renewable_share is derived from these columns.",
        ))

        # Carbon intensity is derived from this country's own mix, because the
        # Energy-Charts co2eq endpoint ignores its zone parameter (see below).
        carbon = derive_carbon_intensity(generation)
        carbon_frame = pd.DataFrame({
            "time": generation["time"].to_numpy(),
            "grid_co2_g_kwh": carbon["grid_co2_g_kwh"].to_numpy(),
            "carbon_coverage": carbon["carbon_coverage"].to_numpy(),
        })
        frames[f"grid_carbon::{zone}"] = carbon_frame
        registry.register(Provenance(
            dataset=f"grid_carbon__{zone}", origin=ORIGIN_DERIVED,
            source_name="Derived from Energy-Charts generation mix + IPCC AR5 lifecycle factors",
            source_url="https://api.energy-charts.info/",
            licence="CC BY 4.0", rows=len(carbon_frame), coverage=coverage, resolution="hourly",
            notes=(
                "Generation-weighted carbon intensity, gCO2eq/kWh, computed over classified fuel "
                f"types only ({carbon['carbon_coverage'].mean() * 100:.0f}% of generation here; the "
                "remainder is an unclassified 'Others' residual dominated by distributed solar). "
                "Derived, not measured: the upstream co2eq endpoint returns one identical series "
                "for every bidding zone (NL, ES, DE-LU and FR all verified equal)."
            ),
        ))

    futures = fetch_futures_basket(force=force)
    frames["crop_futures"] = futures
    registry.register(Provenance(
        dataset="crop_futures", origin=ORIGIN_MEASURED,
        source_name="Yahoo Finance chart API - CBOT/ICE futures",
        source_url="https://finance.yahoo.com/commodities",
        licence="Vendor terms", rows=len(futures), coverage=coverage, resolution="daily",
        notes="Daily settlement closes for wheat, corn, soybean, KC wheat and sugar futures.",
    ))

    fx = fetch_fx_rate(force=force)
    frames["fx_rate"] = fx
    registry.register(Provenance(
        dataset="fx_rate", origin=ORIGIN_MEASURED,
        source_name="Yahoo Finance chart API - EURUSD=X",
        source_url="https://finance.yahoo.com/quote/EURUSD=X",
        licence="Vendor terms", rows=len(fx), coverage=coverage, resolution="daily",
        notes="Daily EUR/USD used to convert USD-denominated futures into EUR per tonne.",
    ))

    logger.info(
        "Source bundle complete: %s feeds, %.0f%% externally measured",
        len(frames), registry.measured_share() * 100,
    )
    return frames, registry


__all__ = [
    "build_source_bundle",
    "fetch_open_meteo_archive",
    "fetch_live_forecast",
    "fetch_day_ahead_prices",
    "fetch_grid_carbon_intensity",
    "fetch_generation_mix",
    "fetch_futures_basket",
    "fetch_fx_rate",
    "fetch_price_history",
    "add_renewable_share",
    "utc_index",
    "OPEN_METEO_ARCHIVE",
    "ENERGY_CHARTS",
]

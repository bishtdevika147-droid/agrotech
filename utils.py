"""Helper utilities: logging, styling, the agronomic rule engine, Plotly chart
factories and audit-report generation (PDF / CSV).

Keeping presentation and rule-engine helpers here lets ``app.py`` stay focused
on layout and interaction, and lets ``model.py`` reuse the same diagnostic
vocabulary for post-prediction explanations.
"""

from __future__ import annotations

import io
import logging
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from config import (
    CROP_PROFILES,
    CROP_YIELD_POTENTIAL,
    FEATURES,
    FEATURE_NAMES,
    GLOBAL_TOLERANCE,
    LOG_DATE_FORMAT,
    LOG_FILE,
    LOG_FORMAT,
    LOG_LEVEL,
    NUTRIENT_BANDS,
    PLOTLY_TEMPLATE,
    RISK_CLASSES,
    RISK_COLORS,
    RISK_THRESHOLDS,
    THEME,
)

# ==========================================================================
# Logging
# ==========================================================================
_LOG_CONFIGURED = False


def configure_logging(level: str = LOG_LEVEL) -> None:
    """Configure root logging once, writing to both console and the log file."""
    global _LOG_CONFIGURED
    if _LOG_CONFIGURED:
        return

    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    root.addHandler(stream_handler)

    try:
        file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
    except OSError:  # pragma: no cover - read-only filesystem fallback
        root.warning("File logging unavailable; continuing with console only.")

    for noisy in ("matplotlib", "PIL", "urllib3", "fontTools"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _LOG_CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger, ensuring logging is initialised."""
    configure_logging()
    return logging.getLogger(name)


# ==========================================================================
# Small numeric helpers
# ==========================================================================
def clamp(value: float, low: float, high: float) -> float:
    """Clamp ``value`` into the inclusive ``[low, high]`` interval."""
    return float(min(max(value, low), high))


def safe_float(value: Any, default: float = 0.0) -> float:
    """Coerce ``value`` to float, falling back to ``default`` on failure."""
    try:
        if value is None:
            return default
        result = float(value)
        return default if not np.isfinite(result) else result
    except (TypeError, ValueError):
        return default


def fmt(value: Any, decimals: int = 2) -> str:
    """Format a number for display, tolerating non-numeric input."""
    number = safe_float(value, default=np.nan)
    if not np.isfinite(number):
        return "n/a"
    return f"{number:,.{decimals}f}"


def ascii_safe(text: Any) -> str:
    """Transliterate text to ASCII so it renders in the built-in PDF fonts."""
    replacements = {
        "\u2013": "-", "\u2014": "-", "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"', "\u00b0": " deg", "\u00b1": "+/-",
        "\u2265": ">=", "\u2264": "<=", "\u2192": "->", "\u2022": "-",
    }
    raw = str(text)
    for source, target in replacements.items():
        raw = raw.replace(source, target)
    normalised = unicodedata.normalize("NFKD", raw)
    return normalised.encode("ascii", "ignore").decode("ascii")


# ==========================================================================
# Agronomic rule engine
# ==========================================================================
def band_penalty(value, low: float, high: float, minimum: float, maximum: float):
    """Sub-optimality of a value against an ideal band, as a 0-1 array.

    Zero at the midpoint of the band, 0.30 at the band edges, rising to 1.0 at
    the edge of the plausible range. Vectorised, so it serves both the scalar
    field-agronomy rule engine and the greenhouse climate diagnostic — one
    implementation means the two domains cannot drift apart.
    """
    value = np.clip(np.asarray(value, dtype=float), minimum, maximum)
    optimum = (low + high) / 2.0
    half_band = max((high - low) / 2.0, 1e-6)
    deviation = np.abs(value - optimum)

    inner = 0.30 * (deviation / half_band) ** 2
    outer_reference = np.where(value > optimum, maximum - optimum, optimum - minimum)
    beyond = (deviation - half_band) / np.maximum(outer_reference - half_band, 1e-6)
    outer = 0.30 + 0.70 * np.clip(beyond, 0.0, None) ** 0.85
    return np.clip(np.where(deviation <= half_band, inner, outer), 0.0, 1.0)


def feature_stress(feature: str, value: float) -> float:
    """Return a 0-1 sub-optimality penalty for one parameter against its ideal band.

    The penalty is zero only at the midpoint of the ideal band and rises
    quadratically to the band edges, so a field sitting at the edge of the
    acceptable window already scores as mildly stressed instead of being treated
    as perfectly optimal. Beyond the band the penalty grows steeply towards the
    edge of the plausible range.
    """
    spec = FEATURES[feature]
    return float(band_penalty(
        value, spec["ideal_low"], spec["ideal_high"], spec["minimum"], spec["maximum"]
    ))


def stress_breakdown(values: Dict[str, float]) -> Dict[str, float]:
    """Weighted per-parameter contribution to the overall stress score."""
    return {
        feature: FEATURES[feature]["weight"] * feature_stress(feature, safe_float(values.get(feature)))
        for feature in FEATURE_NAMES
    }


def agronomic_stress_score(values: Dict[str, float]) -> float:
    """Aggregate weighted stress across all parameters, scaled to 0-1."""
    breakdown = stress_breakdown(values)
    total_weight = sum(FEATURES[f]["weight"] for f in FEATURE_NAMES)
    return clamp(sum(breakdown.values()) / total_weight, 0.0, 1.0)


def stress_to_risk(score: float, jitter: float = 0.0) -> str:
    """Map a continuous stress score onto the three diagnostic classes."""
    low_cut, high_cut = RISK_THRESHOLDS
    score = clamp(score + jitter, 0.0, 1.0)
    if score < low_cut:
        return "Low"
    if score < high_cut:
        return "Moderate"
    return "High"


def crop_similarity_scores(values: Dict[str, float]) -> Dict[str, float]:
    """Gaussian similarity of a field profile to every crop's ideal profile."""
    scores: Dict[str, float] = {}
    for crop, optimum in CROP_PROFILES.items():
        total, weight_sum = 0.0, 0.0
        for feature in FEATURE_NAMES:
            tolerance = GLOBAL_TOLERANCE[feature]
            deviation = (safe_float(values.get(feature)) - optimum[feature]) / tolerance
            similarity = float(np.exp(-0.5 * deviation**2))
            weight = FEATURES[feature]["weight"]
            total += weight * similarity
            weight_sum += weight
        scores[crop] = total / weight_sum
    return scores


def rank_crops(values: Dict[str, float], top_k: int = 5) -> List[Tuple[str, float]]:
    """Return the ``top_k`` best-matching crops as ``(crop, score)`` pairs."""
    scores = crop_similarity_scores(values)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]


def _nutrient_advice(feature: str, value: float) -> Optional[Dict[str, str]]:
    low, high = NUTRIENT_BANDS[feature]
    label = FEATURES[feature]["label"]
    if value < low:
        deficit = low - value
        return {
            "severity": "high" if deficit > (low * 0.5) else "moderate",
            "title": f"{label} deficit",
            "detail": (
                f"Measured {fmt(value, 1)} {FEATURES[feature]['unit']} against an optimal "
                f"floor of {fmt(low, 0)}. Shortfall of {fmt(deficit, 1)} units."
            ),
            "action": {
                "nitrogen": "Top-dress urea in split doses and consider a legume intercrop.",
                "phosphorus": "Apply DAP or rock phosphate banded at sowing depth.",
                "potassium": "Apply muriate of potash and re-test after 21 days.",
            }[feature],
        }
    if value > high:
        excess = value - high
        return {
            "severity": "moderate",
            "title": f"{label} excess",
            "detail": (
                f"Measured {fmt(value, 1)} {FEATURES[feature]['unit']} above the optimal "
                f"ceiling of {fmt(high, 0)}. Excess of {fmt(excess, 1)} units."
            ),
            "action": {
                "nitrogen": "Suspend nitrogen dosing; risk of vegetative lodging and leaching.",
                "phosphorus": "Skip the next phosphate application and monitor runoff.",
                "potassium": "Leach with irrigation and rebalance the K:Mg ratio.",
            }[feature],
        }
    return None


def build_recommendations(
    values: Dict[str, float], max_items: int = 6
) -> List[Dict[str, str]]:
    """Translate a field profile into prioritised, actionable advice."""
    recommendations: List[Dict[str, str]] = []

    # 1. Nutrient-specific advice
    for feature in ("nitrogen", "phosphorus", "potassium"):
        advice = _nutrient_advice(feature, safe_float(values.get(feature)))
        if advice:
            recommendations.append(advice)

    # 2. pH correction
    ph = safe_float(values.get("soil_ph"))
    if ph < 6.0:
        recommendations.append({
            "severity": "high",
            "title": "Acidic soil profile",
            "detail": f"Soil pH of {fmt(ph, 2)} locks out phosphorus and molybdenum.",
            "action": "Apply agricultural lime at 2-4 t/ha and re-test after one irrigation cycle.",
        })
    elif ph > 7.5:
        recommendations.append({
            "severity": "moderate",
            "title": "Alkaline soil profile",
            "detail": f"Soil pH of {fmt(ph, 2)} reduces iron, zinc and manganese availability.",
            "action": "Apply gypsum or elemental sulphur and add organic matter to buffer pH.",
        })

    # 3. Moisture / irrigation strategy
    moisture = safe_float(values.get("soil_moisture"))
    water_depth = safe_float(values.get("water_table_depth"))
    if moisture < 30:
        recommendations.append({
            "severity": "high" if moisture < 22 else "moderate",
            "title": "Moisture stress detected",
            "detail": f"Volumetric water content of {fmt(moisture, 1)} % is below the 30 % threshold.",
            "action": "Trigger irrigation scheduling; prioritise drip over flood to raise efficiency.",
        })
    elif moisture > 65:
        recommendations.append({
            "severity": "moderate",
            "title": "Saturation / waterlogging risk",
            "detail": f"Moisture of {fmt(moisture, 1)} % with water table at {fmt(water_depth, 2)} m.",
            "action": "Open drainage furrows and defer irrigation for 48 hours.",
        })
    if water_depth < 1.5:
        recommendations.append({
            "severity": "moderate",
            "title": "Shallow water table",
            "detail": f"Water table at {fmt(water_depth, 2)} m limits root-zone aeration.",
            "action": "Adopt raised-bed planting and avoid deep tillage this season.",
        })
    elif water_depth > 8.0:
        recommendations.append({
            "severity": "moderate",
            "title": "Deep water table",
            "detail": f"Water table at {fmt(water_depth, 2)} m removes capillary supply.",
            "action": "Plan supplemental irrigation and consider a recharge pit or farm pond.",
        })

    # 4. Climate stress
    temperature = safe_float(values.get("air_temperature"))
    if temperature > 32:
        recommendations.append({
            "severity": "high" if temperature > 38 else "moderate",
            "title": "Heat stress window",
            "detail": f"Canopy temperature of {fmt(temperature, 1)} degC exceeds the 32 degC threshold.",
            "action": "Shift sowing window, apply mulch, and irrigate in the early morning.",
        })
    elif temperature < 18:
        recommendations.append({
            "severity": "moderate",
            "title": "Sub-optimal thermal regime",
            "detail": f"Temperature of {fmt(temperature, 1)} degC slows germination and tillering.",
            "action": "Use a short-duration variety or a polythene low tunnel for establishment.",
        })

    humidity = safe_float(values.get("humidity"))
    rainfall = safe_float(values.get("rainfall"))
    if humidity > 80 and rainfall > 180:
        recommendations.append({
            "severity": "moderate",
            "title": "Fungal disease pressure",
            "detail": f"Humidity {fmt(humidity, 0)} % with {fmt(rainfall, 0)} mm rainfall favours blight.",
            "action": "Run a preventive fungicide schedule and improve canopy airflow.",
        })
    elif rainfall < 60:
        recommendations.append({
            "severity": "high" if rainfall < 35 else "moderate",
            "title": "Rainfall deficit",
            "detail": f"Cumulative rainfall of {fmt(rainfall, 0)} mm is well below the 80 mm comfort level.",
            "action": "Switch to a drought-tolerant crop cycle and secure supplemental water.",
        })

    # 5. Canopy vigour from NDVI
    ndvi = safe_float(values.get("ndvi"))
    if ndvi < 0.45:
        recommendations.append({
            "severity": "high" if ndvi < 0.30 else "moderate",
            "title": "Sparse canopy vigour",
            "detail": f"NDVI of {fmt(ndvi, 3)} indicates low biomass or an establishment gap.",
            "action": "Ground-truth the satellite tile and plan a gap-filling sowing pass.",
        })

    if not recommendations:
        recommendations.append({
            "severity": "low",
            "title": "Field is within agronomic tolerance",
            "detail": "All 10 monitored parameters sit inside their optimal bands.",
            "action": "Maintain the current nutrient and irrigation schedule; continue weekly monitoring.",
        })

    severity_rank = {"high": 0, "moderate": 1, "low": 2}
    recommendations.sort(key=lambda item: severity_rank.get(item["severity"], 3))
    return recommendations[:max_items]


def score_to_band(score: float) -> str:
    """Human-readable interpretation of a 0-1 diagnostic score."""
    if score < RISK_THRESHOLDS[0]:
        return "Optimal"
    if score < RISK_THRESHOLDS[1]:
        return "Watch List"
    return "Intervention Required"


def crop_suitability(values: Dict[str, float], crop: str) -> float:
    """Similarity score (0-1) of a field profile for a specific crop."""
    return crop_similarity_scores(values).get(crop, 0.0)


def estimate_yield(values: Dict[str, float], crop: str) -> float:
    """Physics-informed yield estimate: potential scaled by agronomic suitability."""
    potential = CROP_YIELD_POTENTIAL.get(crop, 4.0)
    suitability = crop_suitability(values, crop)
    stress = agronomic_stress_score(values)
    return float(max(potential * (0.35 + 0.65 * suitability) * (1.0 - 0.35 * stress), 0.0))


# ==========================================================================
# Diagnostic result container
# ==========================================================================
@dataclass
class DiagnosticResult:
    """Full audit record for one diagnostic run."""

    timestamp: str
    region: str
    soil_type: str
    irrigation: str
    season: str
    features: Dict[str, float]
    risk_level: str
    risk_confidence: float
    risk_probabilities: Dict[str, float]
    stress_score: float
    stress_breakdown: Dict[str, float]
    recommended_crop: str
    crop_confidence: float
    crop_ranking: List[Tuple[str, float]]
    expected_yield: float
    yield_ceiling: float
    recommendations: List[Dict[str, str]]
    model_name: str
    model_version: str
    run_id: str = ""
    notes: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        """Flatten the record into a CSV/JSON friendly dictionary."""
        payload = asdict(self)
        payload["features"] = {k: round(v, 4) for k, v in self.features.items()}
        payload["stress_breakdown"] = {k: round(v, 5) for k, v in self.stress_breakdown.items()}
        payload["crop_ranking"] = "; ".join(f"{c}:{s:.3f}" for c, s in self.crop_ranking)
        payload["recommendations"] = " | ".join(r["title"] for r in self.recommendations)
        return payload

    def summary_row(self) -> Dict[str, Any]:
        """Compact row for the in-app audit history table."""
        row = {
            "Run ID": self.run_id,
            "Timestamp": self.timestamp,
            "Region": self.region,
            "Crop": self.recommended_crop,
            "Risk": self.risk_level,
            "Confidence": round(self.risk_confidence, 4),
            "Stress": round(self.stress_score, 4),
            "Yield (t/ha)": round(self.expected_yield, 2),
        }
        row.update({FEATURES[f]["label"]: round(self.features[f], 3) for f in FEATURE_NAMES})
        return row


def make_run_id() -> str:
    """Short, sortable identifier for a diagnostic run."""
    return f"RUN-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{int(time.time() * 1000) % 1000:03d}"


# ==========================================================================
# Plotly chart factories
# ==========================================================================
def _go():
    """Import Plotly lazily so non-UI modules never require it."""
    import plotly.graph_objects as go

    return go


def apply_theme(figure, height: int = 380, title: str = ""):
    """Apply the shared visual theme to a Plotly figure."""
    figure.update_layout(
        template=PLOTLY_TEMPLATE,
        height=height,
        title=title,
        margin=dict(l=20, r=20, t=50 if title else 24, b=20),
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=THEME["text"]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    figure.update_xaxes(gridcolor="rgba(0,0,0,0.06)", zeroline=False)
    figure.update_yaxes(gridcolor="rgba(0,0,0,0.06)", zeroline=False)
    return figure


def risk_gauge_figure(stress_score: float, risk_level: str, height: int = 260):
    """Gauge showing the composite agronomic stress score."""
    go = _go()
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=stress_score * 100,
            number=dict(suffix=" %", font=dict(size=34, color=THEME["text"])),
            title=dict(text="Composite Stress Index", font=dict(size=14, color=THEME["muted"])),
            gauge=dict(
                axis=dict(range=[0, 100], tickwidth=1, tickcolor=THEME["muted"], ticksuffix="%"),
                bar=dict(color=RISK_COLORS.get(risk_level, THEME["primary"]), thickness=0.32),
                bgcolor="rgba(0,0,0,0.03)",
                borderwidth=0,
                steps=[
                    dict(range=[0, RISK_THRESHOLDS[0] * 100], color="rgba(46,158,107,0.16)"),
                    dict(range=[RISK_THRESHOLDS[0] * 100, RISK_THRESHOLDS[1] * 100], color="rgba(232,163,61,0.16)"),
                    dict(range=[RISK_THRESHOLDS[1] * 100, 100], color="rgba(214,69,69,0.16)"),
                ],
                threshold=dict(
                    line=dict(color=THEME["text"], width=2),
                    thickness=0.8,
                    value=stress_score * 100,
                ),
            ),
        )
    )
    figure.update_layout(
        height=height,
        margin=dict(l=24, r=24, t=36, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif"),
    )
    return figure


def probability_bar_figure(probabilities: Dict[str, float], height: int = 260):
    """Horizontal bar chart of class probabilities from the risk classifier."""
    go = _go()
    classes = [c for c in RISK_CLASSES if c in probabilities]
    values = [probabilities[c] * 100 for c in classes]
    figure = go.Figure(
        go.Bar(
            x=values,
            y=classes,
            orientation="h",
            marker=dict(color=[RISK_COLORS[c] for c in classes], line=dict(width=0)),
            text=[f"{v:.1f} %" for v in values],
            textposition="outside",
            hovertemplate="%{y}: %{x:.2f} %<extra></extra>",
        )
    )
    figure.update_layout(
        xaxis=dict(range=[0, 108], title="Probability (%)"),
        yaxis=dict(title=""),
        showlegend=False,
    )
    return apply_theme(figure, height=height, title="Class Probability Distribution")


def stress_breakdown_figure(breakdown: Dict[str, float], height: int = 420):
    """Horizontal bar chart showing which parameters drive the stress score."""
    go = _go()
    labels = [FEATURES[f]["label"] for f in FEATURE_NAMES]
    values = [breakdown.get(f, 0.0) * 100 for f in FEATURE_NAMES]
    order = np.argsort(values)
    labels = [labels[i] for i in order]
    values = [values[i] for i in order]
    colors = [THEME["high"] if v > 4 else THEME["moderate"] if v > 1.5 else THEME["low"] for v in values]

    figure = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.2f}" for v in values],
            textposition="outside",
            hovertemplate="%{y}: %{x:.2f} stress points<extra></extra>",
        )
    )
    figure.update_layout(
        xaxis=dict(title="Weighted stress contribution (points)"),
        yaxis=dict(title=""),
        showlegend=False,
    )
    return apply_theme(figure, height=height, title="Parameter-Level Stress Contribution")


def radar_figure(values: Dict[str, float], height: int = 430):
    """Radar comparing the current profile against the agronomic ideal band."""
    go = _go()
    axes = [FEATURES[f]["label"] for f in FEATURE_NAMES]
    optima = [
        (FEATURES[f]["ideal_low"] + FEATURES[f]["ideal_high"]) / 2.0 for f in FEATURE_NAMES
    ]
    observed = [safe_float(values.get(f)) for f in FEATURE_NAMES]

    def normalise(series: Sequence[float]) -> List[float]:
        result = []
        for feature, value in zip(FEATURE_NAMES, series):
            spec = FEATURES[feature]
            span = max(spec["maximum"] - spec["minimum"], 1e-6)
            result.append(clamp((value - spec["minimum"]) / span, 0.0, 1.0) * 100)
        return result

    figure = go.Figure()
    figure.add_trace(
        go.Scatterpolar(
            r=normalise(observed) + [normalise(observed)[0]],
            theta=axes + [axes[0]],
            fill="toself",
            name="Current profile",
            line=dict(color=THEME["primary"], width=2),
            fillcolor="rgba(46,125,50,0.22)",
        )
    )
    figure.add_trace(
        go.Scatterpolar(
            r=normalise(optima) + [normalise(optima)[0]],
            theta=axes + [axes[0]],
            name="Agronomic ideal",
            line=dict(color=THEME["secondary"], width=2, dash="dot"),
        )
    )
    figure.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(0,0,0,0.08)"),
            angularaxis=dict(gridcolor="rgba(0,0,0,0.08)"),
            bgcolor="rgba(0,0,0,0)",
        )
    )
    return apply_theme(figure, height=height, title="Parameter Radar vs Agronomic Ideal")


def correlation_heatmap_figure(correlation: pd.DataFrame, height: int = 620):
    """Annotated correlation matrix heatmap."""
    go = _go()
    figure = go.Figure(
        go.Heatmap(
            z=correlation.values,
            x=list(correlation.columns),
            y=list(correlation.index),
            colorscale="RdYlGn",
            zmid=0,
            zmin=-1,
            zmax=1,
            text=np.round(correlation.values, 2),
            texttemplate="%{text}",
            textfont=dict(size=9),
            hovertemplate="%{y} vs %{x}<br>r = %{z:.3f}<extra></extra>",
            colorbar=dict(title="r", thickness=14),
        )
    )
    figure.update_layout(xaxis=dict(tickangle=-45))
    return apply_theme(figure, height=height, title="Feature Correlation Matrix")


def feature_importance_figure(importance: pd.DataFrame, height: int = 460, top_n: int = 20):
    """Ranked feature-importance bar chart."""
    go = _go()
    frame = importance.head(top_n).iloc[::-1]
    figure = go.Figure(
        go.Bar(
            x=frame["importance"],
            y=frame["feature"],
            orientation="h",
            marker=dict(
                color=frame["importance"],
                colorscale=[[0, "#C8E6C9"], [1, THEME["primary_dark"]]],
                line=dict(width=0),
            ),
            text=[f"{v:.4f}" for v in frame["importance"]],
            textposition="outside",
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        )
    )
    figure.update_layout(
        xaxis=dict(title="Importance"),
        yaxis=dict(title=""),
        showlegend=False,
    )
    return apply_theme(figure, height=height, title="Engineered Feature Importance")


def confusion_matrix_figure(matrix: np.ndarray, labels: Sequence[str], height: int = 420):
    """Annotated confusion-matrix heatmap for the risk classifier."""
    go = _go()
    figure = go.Figure(
        go.Heatmap(
            z=matrix,
            x=[f"Predicted {l}" for l in labels],
            y=[f"Actual {l}" for l in labels],
            colorscale=[[0, "#F1F8E9"], [1, THEME["primary"]]],
            text=matrix,
            texttemplate="%{text}",
            hovertemplate="%{y}<br>%{x}<br>count = %{z}<extra></extra>",
            showscale=False,
        )
    )
    figure.update_layout(yaxis=dict(autorange="reversed"))
    return apply_theme(figure, height=height, title="Confusion Matrix - Risk Classifier")


def scatter_figure(
    frame: pd.DataFrame,
    x: str,
    y: str,
    color: Optional[str] = None,
    color_map: Optional[Dict[str, str]] = None,
    size: Optional[str] = None,
    height: int = 460,
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
):
    """Flexible scatter plot used by the explorer and simulation views."""
    go = _go()
    figure = go.Figure()
    color_map = color_map or {}

    if color and color in frame.columns:
        for level in frame[color].dropna().unique():
            subset = frame[frame[color] == level]
            marker = dict(
                size=subset[size] if size and size in frame.columns else 7,
                opacity=0.72,
                line=dict(width=0),
            )
            if level in color_map:
                marker["color"] = color_map[level]
            figure.add_trace(
                go.Scatter(
                    x=subset[x],
                    y=subset[y],
                    mode="markers",
                    name=str(level),
                    marker=marker,
                    hovertemplate=(
                        f"{x_label or x}: %{{x}}<br>{y_label or y}: %{{y}}"
                        f"<br>{color}: {level}<extra></extra>"
                    ),
                )
            )
    else:
        figure.add_trace(
            go.Scatter(
                x=frame[x],
                y=frame[y],
                mode="markers",
                marker=dict(size=7, color=THEME["primary"], opacity=0.7, line=dict(width=0)),
                hovertemplate=f"{x_label or x}: %{{x}}<br>{y_label or y}: %{{y}}<extra></extra>",
            )
        )

    figure.update_layout(
        xaxis=dict(title=x_label or x),
        yaxis=dict(title=y_label or y),
    )
    return apply_theme(figure, height=height)


def histogram_figure(
    series: pd.Series,
    name: str,
    bins: int = 40,
    color: str = THEME["primary"],
    height: int = 300,
    x_label: Optional[str] = None,
):
    """Distribution plot with a dashed mean marker."""
    go = _go()
    clean = pd.Series(series).dropna()
    figure = go.Figure(
        go.Histogram(
            x=clean,
            nbinsx=bins,
            marker=dict(color=color, line=dict(width=0)),
            opacity=0.85,
            name=name,
            hovertemplate="%{x}<br>count = %{y}<extra></extra>",
        )
    )
    if not clean.empty:
        mean_value = float(clean.mean())
        figure.add_vline(
            x=mean_value,
            line=dict(color=THEME["text"], dash="dash", width=1.5),
            annotation_text=f"mean {mean_value:,.2f}",
            annotation_position="top right",
        )
    figure.update_layout(xaxis=dict(title=x_label or name), yaxis=dict(title="Frequency"), showlegend=False)
    return apply_theme(figure, height=height)


def risk_distribution_figure(frame: pd.DataFrame, column: str = "risk_level", height: int = 320):
    """Donut chart of risk-class composition."""
    go = _go()
    counts = frame[column].value_counts()
    colours = [RISK_COLORS.get(str(label), THEME["primary"]) for label in counts.index]
    figure = go.Figure(
        go.Pie(
            labels=list(counts.index),
            values=list(counts.values),
            hole=0.55,
            marker=dict(colors=colours, line=dict(color="white", width=2)),
            textinfo="label+percent",
            hovertemplate="%{label}: %{value} records (%{percent})<extra></extra>",
        )
    )
    return apply_theme(figure, height=height, title="Risk Class Distribution")


def crop_ranking_figure(ranking: Sequence[Tuple[str, float]], height: int = 380):
    """Bar chart of the top crop candidates for the current profile."""
    go = _go()
    names = [name for name, _ in ranking][::-1]
    scores = [score * 100 for _, score in ranking][::-1]
    figure = go.Figure(
        go.Bar(
            x=scores,
            y=names,
            orientation="h",
            marker=dict(
                color=scores,
                colorscale=[[0, "#DCEDC8"], [1, THEME["primary_dark"]]],
                line=dict(width=0),
            ),
            text=[f"{v:.1f} %" for v in scores],
            textposition="outside",
            hovertemplate="%{y}: %{x:.2f} % suitability<extra></extra>",
        )
    )
    figure.update_layout(
        xaxis=dict(title="Suitability score (%)", range=[0, 110]),
        yaxis=dict(title=""),
        showlegend=False,
    )
    return apply_theme(figure, height=height, title="Crop Suitability Ranking")


def grouped_bar_figure(
    frame: pd.DataFrame,
    category_col: str,
    value_cols: Sequence[str],
    title: str = "",
    y_title: str = "Score",
    height: int = 440,
    value_range: Optional[Tuple[float, float]] = None,
):
    """Grouped bar chart of several metrics across categories."""
    go = _go()
    figure = go.Figure()
    palette = [THEME["primary"], THEME["secondary"], THEME["moderate"], THEME["high"], "#7E57C2", "#5C6BC0"]
    for index, column in enumerate(value_cols):
        figure.add_trace(
            go.Bar(
                x=frame[category_col],
                y=frame[column],
                name=column,
                marker=dict(color=palette[index % len(palette)], line=dict(width=0)),
                hovertemplate="%{x}<br>" + column + " = %{y:.4f}<extra></extra>",
            )
        )
    figure.update_layout(barmode="group", yaxis=dict(title=y_title, range=list(value_range) if value_range else None))
    return apply_theme(figure, height=height, title=title)


def model_comparison_figure(comparison: pd.DataFrame, height: int = 440):
    """Grouped bar chart comparing candidate algorithms across metrics."""
    value_cols = [c for c in comparison.columns if c not in {"model", "train_seconds"}]
    return grouped_bar_figure(
        comparison, "model", value_cols,
        title="Algorithm Benchmark (cross-validated)",
        y_title="Score", height=height, value_range=(0, 1.05),
    )


def roc_figure(curves: Dict[str, Any], height: int = 440):
    """One-vs-rest ROC curves for a multi-class classifier."""
    go = _go()
    figure = go.Figure()
    palette = [THEME["primary"], THEME["secondary"], THEME["moderate"], THEME["high"], "#7E57C2", "#5C6BC0"]
    for index, (name, payload) in enumerate(sorted(curves.items())):
        color = RISK_COLORS.get(name, palette[index % len(palette)])
        figure.add_trace(
            go.Scatter(
                x=payload["fpr"], y=payload["tpr"], mode="lines",
                name=f"{name} (AUC = {payload['auc']:.3f})",
                line=dict(color=color, width=2.2),
            )
        )
    figure.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Chance",
            line=dict(color="#9AA5A0", dash="dash", width=1.2),
        )
    )
    figure.update_layout(xaxis=dict(title="False positive rate"), yaxis=dict(title="True positive rate"))
    return apply_theme(figure, height=height, title="ROC Curves (one-vs-rest)")


def grid_heatmap_figure(
    z: np.ndarray,
    x_values: Sequence[Any],
    y_values: Sequence[Any],
    x_title: str,
    y_title: str,
    title: str = "",
    colorscale: str = "RdYlGn_r",
    zmin: Optional[float] = None,
    zmax: Optional[float] = None,
    unit: str = "",
    height: int = 560,
    smooth_colorscale: bool = True,
):
    """Response-surface heatmap for two-parameter sweeps."""
    go = _go()
    if smooth_colorscale:
        stops = [0.0, 0.25, 0.5, 0.75, 1.0]
        palette = ["#2E9E6B", "#A8D5A2", "#F5E6A8", "#E8A33D", "#D64545"]
        colorscale = [[stop, color] for stop, color in zip(stops, palette)]
    figure = go.Figure(
        go.Heatmap(
            z=z,
            x=list(x_values),
            y=list(y_values),
            colorscale=colorscale,
            zmin=zmin,
            zmax=zmax,
            colorbar=dict(title=unit or "value", thickness=16),
            hovertemplate=f"{x_title}: %{{x}}<br>{y_title}: %{{y}}<br>value: %{{z:.3f}}<extra></extra>",
        )
    )
    figure.update_layout(xaxis=dict(title=x_title), yaxis=dict(title=y_title))
    return apply_theme(figure, height=height, title=title)


def diverging_bar_figure(
    labels: Sequence[str],
    values: Sequence[float],
    title: str = "",
    x_title: str = "Standard deviations from the training mean",
    height: int = 480,
):
    """Diverging bar chart, used for standardised parameter deviations."""
    go = _go()
    ordered = sorted(zip(labels, values), key=lambda item: item[1])
    labels = [item[0] for item in ordered]
    values = [item[1] for item in ordered]
    colors = [THEME["high"] if v > 1 else THEME["moderate"] if v > 0.35 else
              THEME["secondary"] if v < -1 else THEME["primary"] if v < -0.35 else "#9AA5A0"
              for v in values]
    figure = go.Figure(
        go.Bar(
            x=values, y=labels, orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            hovertemplate="%{y}: %{x:+.3f} sigma<extra></extra>",
        )
    )
    figure.update_layout(xaxis=dict(title=x_title), yaxis=dict(title=""), showlegend=False)
    return apply_theme(figure, height=height, title=title)


def yield_gap_figure(expected: float, ceiling: float, height: int = 260):
    """Bullet-style comparison of predicted yield against crop potential."""
    go = _go()
    figure = go.Figure(
        go.Bar(
            x=[expected, max(ceiling - expected, 0.0)],
            y=["Predicted yield", "Attainable gap"],
            orientation="h",
            marker=dict(color=[THEME["primary"], "#E0E6E1"], line=dict(width=0)),
            text=[f"{expected:.2f} t/ha", f"{max(ceiling - expected, 0.0):.2f} t/ha"],
            textposition="inside",
            hovertemplate="%{y}: %{x:.2f} t/ha<extra></extra>",
        )
    )
    figure.update_layout(
        barmode="stack",
        xaxis=dict(title="Tonnes per hectare", range=[0, max(ceiling, expected) * 1.15]),
        yaxis=dict(title=""),
        showlegend=False,
    )
    return apply_theme(figure, height=height, title="Yield Gap Analysis")


# ==========================================================================
# Report generation
# ==========================================================================
def build_csv_report(result: DiagnosticResult) -> bytes:
    """Single-run audit export as CSV."""
    frame = pd.DataFrame([result.as_dict()])
    return frame.to_csv(index=False).encode("utf-8")


def build_history_csv(history: Sequence[DiagnosticResult]) -> bytes:
    """Export the full in-session audit history as CSV."""
    if not history:
        return b""
    frame = pd.DataFrame([record.as_dict() for record in history])
    return frame.to_csv(index=False).encode("utf-8")


def build_history_json(history: Sequence[DiagnosticResult]) -> bytes:
    """Machine-readable export of the audit history."""
    import json

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "record_count": len(history),
        "records": [record.as_dict() for record in history],
    }
    return json.dumps(payload, indent=2, default=str).encode("utf-8")


def build_pdf_report(result: DiagnosticResult) -> bytes:
    """Assemble a branded multi-section PDF audit report."""
    from reportlab.graphics.charts.barcharts import HorizontalBarChart
    from reportlab.graphics.shapes import Drawing, String
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_JUSTIFY
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"AgroTech Diagnostic Report {result.run_id}",
        author="AgroTech Precision Diagnostics Engine",
    )

    base = getSampleStyleSheet()
    primary = colors.HexColor(THEME["primary_dark"])
    muted = colors.HexColor(THEME["muted"])
    risk_colour = colors.HexColor(RISK_COLORS.get(result.risk_level, THEME["primary"]))

    title_style = ParagraphStyle(
        "AgroTitle", parent=base["Title"], fontSize=20, textColor=primary, spaceAfter=2, alignment=0
    )
    subtitle_style = ParagraphStyle(
        "AgroSubtitle", parent=base["Normal"], fontSize=10, textColor=muted, spaceAfter=10
    )
    heading_style = ParagraphStyle(
        "AgroHeading", parent=base["Heading2"], fontSize=12.5, textColor=primary,
        spaceBefore=12, spaceAfter=6
    )
    body_style = ParagraphStyle(
        "AgroBody", parent=base["BodyText"], fontSize=9.3, leading=13,
        alignment=TA_JUSTIFY, textColor=colors.HexColor(THEME["text"])
    )
    small_style = ParagraphStyle("AgroSmall", parent=base["Normal"], fontSize=8, textColor=muted)

    def paragraph(text: str, style=body_style) -> Paragraph:
        return Paragraph(ascii_safe(text), style)

    def styled_table(data, column_widths=None, header=True):
        table = Table(data, colWidths=column_widths, hAlign="LEFT")
        commands = [
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DDE3DD")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.6),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ]
        if header:
            commands += [
                ("BACKGROUND", (0, 0), (-1, 0), primary),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ]
            commands.append(("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F7F3")]))
        table.setStyle(TableStyle(commands))
        return table

    story: List[Any] = []
    story.append(paragraph("AgroTech Precision Diagnostic Report", title_style))
    story.append(paragraph(
        "Multi-dataset precision agriculture &amp; environmental diagnostic engine", subtitle_style
    ))

    header_table = styled_table(
        [
            ["Run ID", result.run_id, "Timestamp", result.timestamp],
            ["Region", result.region, "Soil type", result.soil_type],
            ["Season", result.season, "Irrigation", result.irrigation],
            ["Model", result.model_name, "Version", result.model_version],
        ]
    )
    story.append(header_table)
    story.append(Spacer(1, 10))

    # --- Executive summary -------------------------------------------------
    story.append(paragraph("1. Executive Summary", heading_style))
    summary_table = styled_table(
        [
            ["Metric", "Value"],
            ["Diagnostic risk level", result.risk_level],
            ["Model confidence", f"{result.risk_confidence * 100:.1f} %"],
            ["Composite stress index", f"{result.stress_score * 100:.2f} %"],
            ["Diagnostic band", score_to_band(result.stress_score)],
            ["Recommended crop", result.recommended_crop],
            ["Crop suitability", f"{result.crop_confidence * 100:.1f} %"],
            ["Expected yield", f"{result.expected_yield:.2f} t/ha"],
            ["Attainable yield ceiling", f"{result.yield_ceiling:.2f} t/ha"],
        ],
        column_widths=[70 * mm, 60 * mm],
    )
    summary_table.setStyle(TableStyle([
        ("TEXTCOLOR", (1, 1), (1, 1), risk_colour),
        ("FONTNAME", (1, 1), (1, 1), "Helvetica-Bold"),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 8))
    story.append(paragraph(
        f"The engine classifies this field as <b>{result.risk_level}</b> risk with "
        f"{result.risk_confidence * 100:.1f} % model confidence. The dominant stress driver is "
        f"<b>{max(result.stress_breakdown, key=result.stress_breakdown.get)}</b>. "
        f"{result.recommended_crop} is the best-matched crop for the current profile."
    ))

    # --- Stress driver chart ----------------------------------------------
    story.append(paragraph("2. Parameter Stress Attribution", heading_style))
    ordered = sorted(result.stress_breakdown.items(), key=lambda item: item[1], reverse=True)[:6]
    if ordered:
        drawing = Drawing(430, 130)
        chart = HorizontalBarChart()
        chart.x = 130
        chart.y = 10
        chart.height = 110
        chart.width = 285
        chart.data = [[value * 100 for _, value in ordered]]
        chart.categoryAxis.categoryNames = [
            ascii_safe(FEATURES[name]["label"]) for name, _ in ordered
        ]
        chart.categoryAxis.labels.fontSize = 7
        chart.bars[0].strokeColor = None
        chart.bars[0].fillColor = colors.HexColor(THEME["primary"])
        chart.valueAxis.valueMin = 0
        chart.valueAxis.valueMax = max(value * 100 for _, value in ordered) * 1.25 or 1
        chart.valueAxis.labels.fontSize = 7
        chart.barSpacing = 3
        drawing.add(chart)
        drawing.add(String(130, 122, "Weighted stress points per parameter", fontSize=7.5, fillColor=muted))
        story.append(drawing)
    stress_rows = [["Parameter", "Value", "Ideal band", "Stress points"]]
    for name in sorted(result.stress_breakdown, key=result.stress_breakdown.get, reverse=True):
        spec = FEATURES[name]
        stress_rows.append([
            spec["label"],
            f"{result.features[name]:.2f} {spec['unit']}",
            f"{spec['ideal_low']:.1f} - {spec['ideal_high']:.1f}",
            f"{result.stress_breakdown[name] * 100:.3f}",
        ])
    story.append(Spacer(1, 4))
    story.append(styled_table(stress_rows, column_widths=[62 * mm, 38 * mm, 38 * mm, 32 * mm]))

    story.append(PageBreak())

    # --- Recommendations ---------------------------------------------------
    story.append(paragraph("3. Prioritised Action Plan", heading_style))
    if result.recommendations:
        rec_rows = [["Priority", "Finding", "Recommended action"]]
        for item in result.recommendations:
            rec_rows.append([
                item["severity"].capitalize(),
                f"{item['title']}\n{item['detail']}",
                item["action"],
            ])
        story.append(styled_table(rec_rows, column_widths=[20 * mm, 70 * mm, 80 * mm]))
    else:
        story.append(paragraph("No corrective actions required."))

    # --- Input snapshot ----------------------------------------------------
    story.append(paragraph("4. Input Parameter Snapshot", heading_style))
    snapshot_rows = [["Parameter", "Unit", "Observed", "Ideal low", "Ideal high", "Status"]]
    for name in FEATURE_NAMES:
        spec = FEATURES[name]
        value = result.features[name]
        status = "Optimal" if spec["ideal_low"] <= value <= spec["ideal_high"] else "Out of band"
        snapshot_rows.append([
            spec["label"], spec["unit"], f"{value:.3f}",
            f"{spec['ideal_low']:.1f}", f"{spec['ideal_high']:.1f}", status,
        ])
    story.append(styled_table(
        snapshot_rows,
        column_widths=[52 * mm, 20 * mm, 26 * mm, 24 * mm, 24 * mm, 24 * mm],
    ))

    # --- Model + probabilities --------------------------------------------
    story.append(paragraph("5. Model Evidence", heading_style))
    probability_rows = [["Risk class", "Probability", "Contribution"]]
    for label in RISK_CLASSES:
        probability = result.risk_probabilities.get(label, 0.0)
        probability_rows.append([
            label, f"{probability * 100:.2f} %", "#" * int(round(probability * 40))
        ])
    story.append(styled_table(probability_rows, column_widths=[35 * mm, 35 * mm, 90 * mm]))

    story.append(paragraph("6. Crop Suitability Ranking", heading_style))
    crop_rows = [["Rank", "Crop", "Suitability score"]]
    for rank, (crop, score) in enumerate(result.crop_ranking, start=1):
        crop_rows.append([str(rank), crop, f"{score * 100:.2f} %"])
    story.append(styled_table(crop_rows, column_widths=[20 * mm, 60 * mm, 60 * mm]))

    if result.notes:
        story.append(paragraph("7. Analyst Notes", heading_style))
        story.append(paragraph(result.notes))

    story.append(Spacer(1, 14))
    story.append(paragraph(
        f"Generated by the AgroTech Precision Diagnostic Engine on {result.timestamp}. "
        "This advisory is produced by a statistical model trained on merged soil, weather, "
        "yield, pest, satellite and water-table records, and should be validated by a "
        "qualified agronomist before field-scale implementation.",
        small_style,
    ))

    doc.build(story)
    return buffer.getvalue()


# ==========================================================================
# Streamlit styling
# ==========================================================================
def load_css() -> str:
    """Return the custom stylesheet injected into the Streamlit app."""
    return f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

      html, body, [class*="css"] {{ font-family: 'Inter', 'Segoe UI', sans-serif; }}
      .stApp {{ background: linear-gradient(180deg, #F5F7F3 0%, #FFFFFF 55%); }}
      .block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px; }}

      section[data-testid="stSidebar"] {{
          background: linear-gradient(180deg, #1B5E20 0%, #2E7D32 60%, #388E3C 100%);
      }}
      section[data-testid="stSidebar"] * {{ color: #F1F8E9 !important; }}
      section[data-testid="stSidebar"] .stSlider label,
      section[data-testid="stSidebar"] .stSelectbox label,
      section[data-testid="stSidebar"] .stNumberInput label {{ font-weight: 600; }}
      section[data-testid="stSidebar"] input,
      section[data-testid="stSidebar"] div[data-baseweb="select"] > div {{
          background-color: rgba(255,255,255,0.12) !important;
          border-color: rgba(255,255,255,0.28) !important;
      }}
      section[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,0.25); }}

      .hero {{
          background: linear-gradient(120deg, {THEME['primary_dark']} 0%, {THEME['primary']} 45%, {THEME['secondary']} 100%);
          border-radius: 18px; padding: 26px 30px; color: #FFFFFF;
          box-shadow: 0 12px 30px rgba(27,94,32,0.24); margin-bottom: 18px;
      }}
      .hero h1 {{ font-size: 1.85rem; margin: 0 0 6px 0; font-weight: 700; letter-spacing: -0.02em; }}
      .hero p {{ margin: 0; opacity: 0.92; font-size: 0.95rem; }}
      .hero .pill {{
          display:inline-block; margin-top: 12px; margin-right: 8px; padding: 5px 12px;
          border-radius: 999px; background: rgba(255,255,255,0.18);
          font-size: 0.76rem; font-weight: 600; letter-spacing: 0.02em;
      }}

      .metric-card {{
          background: {THEME['card']}; border-radius: 14px; padding: 16px 18px;
          border: 1px solid #E4EAE4; border-left: 5px solid {THEME['primary']};
          box-shadow: 0 3px 12px rgba(31,42,36,0.06); height: 100%;
      }}
      .metric-card .label {{
          font-size: 0.72rem; font-weight: 600; text-transform: uppercase;
          letter-spacing: 0.07em; color: {THEME['muted']}; margin-bottom: 6px;
      }}
      .metric-card .value {{ font-size: 1.6rem; font-weight: 700; color: {THEME['text']}; line-height: 1.15; }}
      .metric-card .unit {{ font-size: 0.85rem; font-weight: 500; color: {THEME['muted']}; margin-left: 4px; }}
      .metric-card .caption {{ font-size: 0.76rem; color: {THEME['muted']}; margin-top: 6px; }}

      .badge {{
          display: inline-block; padding: 4px 12px; border-radius: 999px;
          font-size: 0.76rem; font-weight: 700; letter-spacing: 0.03em;
      }}
      .panel {{
          background: {THEME['card']}; border: 1px solid #E4EAE4; border-radius: 14px;
          padding: 18px 20px; box-shadow: 0 3px 12px rgba(31,42,36,0.05); margin-bottom: 12px;
      }}
      .panel h4 {{ margin: 0 0 10px 0; font-size: 1rem; color: {THEME['primary_dark']}; }}

      .rec {{
          border-radius: 12px; padding: 14px 16px; margin-bottom: 10px;
          border-left: 5px solid {THEME['primary']}; background: #FFFFFF;
          border-top: 1px solid #E9EFE9; border-right: 1px solid #E9EFE9; border-bottom: 1px solid #E9EFE9;
      }}
      .rec.high {{ border-left-color: {THEME['high']}; background: #FDF4F4; }}
      .rec.moderate {{ border-left-color: {THEME['moderate']}; background: #FEFAF2; }}
      .rec.low {{ border-left-color: {THEME['low']}; background: #F3FAF5; }}
      .rec .rec-title {{ font-weight: 700; font-size: 0.94rem; color: {THEME['text']}; }}
      .rec .rec-detail {{ font-size: 0.84rem; color: {THEME['muted']}; margin: 4px 0 6px 0; }}
      .rec .rec-action {{ font-size: 0.86rem; color: {THEME['text']}; font-weight: 500; }}

      .stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
      .stTabs [data-baseweb="tab"] {{
          height: 42px; border-radius: 10px 10px 0 0; padding: 0 18px;
          font-weight: 600; background: #EEF3EE;
      }}
      .stTabs [aria-selected="true"] {{ background: {THEME['primary']} !important; color: white !important; }}
      .stButton > button {{
          border-radius: 10px; font-weight: 600; border: 1px solid {THEME['primary']};
          transition: all 0.15s ease;
      }}
      .stButton > button:hover {{ transform: translateY(-1px); box-shadow: 0 6px 16px rgba(46,125,50,0.22); }}
      .stDownloadButton > button {{ border-radius: 10px; font-weight: 600; }}
      div[data-testid="stMetricValue"] {{ font-size: 1.5rem; font-weight: 700; }}
      .footer-note {{ text-align:center; color:{THEME['muted']}; font-size:0.78rem; margin-top: 24px; }}
    </style>
    """


def metric_card_html(
    label: str,
    value: str,
    unit: str = "",
    caption: str = "",
    accent: str = THEME["primary"],
) -> str:
    """Render a single metric card as HTML."""
    unit_html = f'<span class="unit">{unit}</span>' if unit else ""
    caption_html = f'<div class="caption">{caption}</div>' if caption else ""
    return (
        f'<div class="metric-card" style="border-left-color:{accent}">'
        f'<div class="label">{label}</div>'
        f'<div class="value">{value}{unit_html}</div>'
        f"{caption_html}</div>"
    )


def recommendation_html(item: Dict[str, str]) -> str:
    """Render one recommendation block."""
    severity = item.get("severity", "low")
    label = {"high": "Priority 1", "moderate": "Priority 2", "low": "Maintain"}.get(severity, "Info")
    return (
        f'<div class="rec {severity}">'
        f'<div class="rec-title">{label} &middot; {item.get("title", "")}</div>'
        f'<div class="rec-detail">{item.get("detail", "")}</div>'
        f'<div class="rec-action">Action: {item.get("action", "")}</div>'
        f"</div>"
    )

"""Streamlit dashboard for the Precision Agriculture & Environmental Diagnostic Engine.

Run with::

    streamlit run app.py

Tabs
----
1. **Live Diagnostic** -- the 10-parameter sidebar drives a real-time diagnosis.
2. **Simulation Studio** -- scenario presets, two-parameter response surfaces and
   a Monte Carlo run over sampled field profiles.
3. **Data Explorer** -- the six-source integration story: raw previews, schema
   validation, cleaning audit, correlations and regional benchmarks.
4. **Model Insights** -- algorithm benchmarks, metrics, confusion matrices, ROC
   curves and feature importance.
5. **Audit & Reports** -- run history with PDF/CSV/JSON export.
"""

from __future__ import annotations

import traceback
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

from config import (
    FEATURES,
    FEATURE_NAMES,
    IRRIGATION_TYPES,
    REGIONS,
    RISK_COLORS,
    SEASONS,
    SOIL_TYPES,
    THEME,
)
from data_loader import (
    DATASET_ORDER,
    DATASET_SPECS,
    load_and_clean_datasets,
    load_raw_datasets,
    validate_all,
)
from data_processor import (
    ENGINEERED_FEATURE_DESCRIPTIONS,
    ENGINEERED_FEATURES,
    FEATURE_COLUMNS,
    RAW_FEATURES,
    correlation_matrix,
    dataset_overview,
    load_master_dataset,
    top_correlations,
)
from model import (
    comparison_frame,
    confusion_frame,
    feature_importance_frame,
    load_bundle,
    predict,
    predict_batch,
    roc_curves,
    save_bundle,
    sweep_parameter_grid,
    train_all_models,
    z_score_profile,
)
from utils import (
    DiagnosticResult,
    agronomic_stress_score,
    build_csv_report,
    build_history_csv,
    build_history_json,
    build_pdf_report,
    build_recommendations,
    clamp,
    confusion_matrix_figure,
    correlation_heatmap_figure,
    crop_ranking_figure,
    diverging_bar_figure,
    feature_importance_figure,
    grid_heatmap_figure,
    grouped_bar_figure,
    histogram_figure,
    load_css,
    make_run_id,
    metric_card_html,
    model_comparison_figure,
    probability_bar_figure,
    radar_figure,
    recommendation_html,
    risk_distribution_figure,
    risk_gauge_figure,
    roc_figure,
    score_to_band,
    stress_breakdown,
    stress_breakdown_figure,
    yield_gap_figure,
)

st.set_page_config(
    page_title="AgroTech · Precision Diagnostic Engine",
    page_icon="\U0001F33E",
    layout="wide",
    initial_sidebar_state="expanded",
)

FEATURE_DEFAULTS: Dict[str, float] = {name: spec["default"] for name, spec in FEATURES.items()}

#: Engines exposed on the platform switcher.
DOMAIN_FIELD = "Field Agronomy"
DOMAIN_GREENHOUSE = "Greenhouse Control"

HUMAN_LABELS: Dict[str, str] = {
    **{name: spec["label"] for name, spec in FEATURES.items()},
    **{name: name.replace("_", " ").title() for name in ENGINEERED_FEATURES},
}


# ==========================================================================
# Cached resources
# ==========================================================================
@st.cache_resource(show_spinner=False)
def get_bundle():
    """Load the trained model bundle (cached for the process lifetime)."""
    return load_bundle()


@st.cache_data(show_spinner="Loading the master dataset...")
def get_master(_token: int = 0):
    """Load the merged master dataset built by the training pipeline."""
    frame, report = load_master_dataset()
    return frame, (report.to_dict() if report else None)


@st.cache_data(show_spinner="Inspecting the six raw sources...")
def get_raw_previews(_token: int = 0):
    """Load raw exports and validate them against the declared schema."""
    raw = load_raw_datasets()
    reports = validate_all(raw)
    return raw, {name: report.to_dict() for name, report in reports.items()}, {
        name: report.issues() for name, report in reports.items()
    }


@st.cache_data(show_spinner="Auditing the cleaning pipeline...")
def get_cleaning_audit(_token: int = 0):
    """Re-run the cleaning pipeline to expose the per-source audit trail."""
    _, reports = load_and_clean_datasets()
    return pd.DataFrame([report.to_dict() for report in reports.values()])


def refresh_data_caches() -> None:
    """Drop every cached artefact after a rebuild or retrain."""
    st.cache_data.clear()
    st.cache_resource.clear()


# ==========================================================================
# Scenario helpers
# ==========================================================================
def current_values() -> Dict[str, float]:
    """Read the 10 sidebar parameters from session state."""
    return {name: float(st.session_state.get(f"feat_{name}", FEATURE_DEFAULTS[name])) for name in FEATURE_NAMES}


def sim_values() -> Dict[str, float]:
    """Read the 10 simulation-studio parameters from session state."""
    return {name: float(st.session_state.get(f"sim_{name}", FEATURE_DEFAULTS[name])) for name in FEATURE_NAMES}


def set_values(preset: Dict[str, float], prefix: str = "feat") -> None:
    """Apply a preset on top of the agronomic defaults."""
    base = dict(FEATURE_DEFAULTS)
    base.update(preset)
    for name, value in base.items():
        spec = FEATURES[name]
        st.session_state[f"{prefix}_{name}"] = float(clamp(value, spec["minimum"], spec["maximum"]))


def randomise_values(prefix: str = "feat", seed: Optional[int] = None) -> None:
    """Draw a real field profile from the master dataset distribution."""
    master, _ = get_master()
    row = master[RAW_FEATURES].sample(1, random_state=seed).iloc[0]
    for name in RAW_FEATURES:
        spec = FEATURES[name]
        st.session_state[f"{prefix}_{name}"] = float(clamp(row[name], spec["minimum"], spec["maximum"]))


PRESETS: Dict[str, Dict[str, float]] = {
    "Agronomic optimum": {name: (s["ideal_low"] + s["ideal_high"]) / 2 for name, s in FEATURES.items()},
    "Nutrient depleted": {"nitrogen": 20, "phosphorus": 10, "potassium": 16, "ndvi": 0.38},
    "Drought stress": {"soil_moisture": 13, "rainfall": 28, "air_temperature": 40, "water_table_depth": 13.5, "humidity": 26},
    "Waterlogged": {"soil_moisture": 90, "water_table_depth": 0.5, "humidity": 96, "rainfall": 330},
    "Acidic laterite": {"soil_ph": 4.3, "nitrogen": 30, "phosphorus": 13, "ndvi": 0.44},
    "Alkaline arid": {"soil_ph": 8.9, "humidity": 22, "rainfall": 25, "soil_moisture": 16, "ndvi": 0.3},
    "High-input intensive": {"nitrogen": 148, "phosphorus": 84, "potassium": 126, "soil_moisture": 72, "ndvi": 0.86},
}


def build_result(
    bundle,
    values: Dict[str, float],
    region: str,
    season: str,
    soil_type: str,
    irrigation: str,
    notes: str = "",
) -> DiagnosticResult:
    """Combine the model prediction with rule-engine attribution into one audit record."""
    prediction = predict(bundle, values, region, season)
    breakdown = stress_breakdown(values)
    score = agronomic_stress_score(values)
    return DiagnosticResult(
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        region=region,
        soil_type=soil_type,
        irrigation=irrigation,
        season=season,
        features=dict(values),
        risk_level=prediction.risk_level,
        risk_confidence=prediction.risk_confidence,
        risk_probabilities=prediction.risk_probabilities,
        stress_score=score,
        stress_breakdown=breakdown,
        recommended_crop=prediction.recommended_crop,
        crop_confidence=prediction.crop_confidence,
        crop_ranking=prediction.crop_ranking,
        expected_yield=prediction.expected_yield,
        yield_ceiling=prediction.yield_potential,
        recommendations=build_recommendations(values),
        model_name=prediction.model_name,
        model_version=prediction.model_version,
        run_id=make_run_id(),
        notes=notes,
        extra={
            "latency_ms": prediction.latency_ms,
            "yield_interval": round(prediction.yield_interval, 3),
            "rule_band": score_to_band(score),
        },
    )


# ==========================================================================
# Sidebar
# ==========================================================================
def render_sidebar(bundle) -> Dict[str, str]:
    """Render context selectors plus the 10 agronomic parameter sliders."""
    with st.sidebar:
        st.markdown("## Field Agronomy")
        st.caption("Multi-factor precision agriculture diagnostics")
        st.divider()

        st.markdown("### Field context")
        region = st.selectbox("Region", REGIONS, index=0, help="Drives the regional productivity and pest pressure features.")
        season = st.selectbox("Season", SEASONS, index=0, help="Season modulates rainfall, moisture and pest pressure.")
        soil_type = st.selectbox("Soil type", SOIL_TYPES, index=5, help="Recorded for the audit report and regional comparison.")
        irrigation = st.selectbox("Irrigation system", IRRIGATION_TYPES, index=2, help="Recorded for the audit report.")

        st.divider()
        st.markdown("### Agronomic parameters")
        st.caption("10 inputs · drag to see the diagnosis update instantly")

        for name, spec in FEATURES.items():
            key = f"feat_{name}"
            if key not in st.session_state:
                st.session_state[key] = spec["default"]
            st.slider(
                f"{spec['label']} ({spec['unit']})",
                min_value=float(spec["minimum"]),
                max_value=float(spec["maximum"]),
                step=float(spec["step"]),
                format=f"%.{spec['decimals']}f",
                key=key,
                help=spec["tooltip"],
            )

        st.divider()
        st.markdown("### Scenario presets")
        preset_names = list(PRESETS.keys())
        columns = st.columns(2)
        for index, name in enumerate(preset_names):
            with columns[index % 2]:
                if st.button(name, key=f"preset_{index}", use_container_width=True):
                    set_values(PRESETS[name])
                    st.rerun()
        if st.button("Randomise from real fields", use_container_width=True):
            randomise_values()
            st.rerun()

        st.divider()
        with st.expander("Engine status", expanded=False):
            if bundle is None:
                st.error("No trained model bundle found.")
                st.caption("Run `python -m scripts.train` or use the retrain button in Model Insights.")
            else:
                meta = bundle.metadata()
                st.write(f"**Version** {bundle.version}")
                st.write(f"**Trained** {bundle.trained_at}")
                st.write(f"**Risk model** {bundle.risk_model_name}")
                st.write(f"**Crop model** {bundle.crop_model_name}")
                st.write(f"**Yield model** {bundle.yield_model_name}")
                st.write(f"**Features** {meta['n_features']}")

    return {"region": region, "season": season, "soil_type": soil_type, "irrigation": irrigation}


# ==========================================================================
# Tab 1 -- Live diagnostic
# ==========================================================================
def render_live_tab(bundle, context: Dict[str, str]) -> None:
    """Real-time diagnosis for the current sidebar profile."""
    values = current_values()
    result = build_result(
        bundle, values, context["region"], context["season"], context["soil_type"], context["irrigation"]
    )

    buckets = st.columns(4)
    cards = [
        (
            "Diagnostic risk level",
            result.risk_level,
            "",
            f"Model confidence {result.risk_confidence * 100:.1f} %  ·  rule band {result.extra['rule_band']}",
            RISK_COLORS.get(result.risk_level, THEME["primary"]),
        ),
        (
            "Composite stress index",
            f"{result.stress_score * 100:.1f}",
            "%",
            f"Top driver: {HUMAN_LABELS[max(result.stress_breakdown, key=result.stress_breakdown.get)]}",
            THEME["secondary"],
        ),
        (
            "Recommended crop",
            result.recommended_crop,
            "",
            f"Suitability {result.crop_confidence * 100:.1f} %",
            THEME["primary"],
        ),
        (
            "Expected yield",
            f"{result.expected_yield:.2f}",
            "t/ha",
            f"of {result.yield_ceiling:.2f} t/ha attainable",
            THEME["accent"],
        ),
    ]
    for column, (label, value, unit, caption, accent) in zip(buckets, cards):
        with column:
            st.markdown(
                metric_card_html(label, value, unit=unit, caption=caption, accent=accent),
                unsafe_allow_html=True,
            )

    st.write("")
    left, right = st.columns([1, 1])
    with left:
        st.plotly_chart(
            risk_gauge_figure(result.stress_score, result.risk_level), key="live_gauge"
        )
    with right:
        st.plotly_chart(
            probability_bar_figure(result.risk_probabilities), key="live_probabilities"
        )

    st.plotly_chart(
        radar_figure(values), key="live_radar"
    )

    left, right = st.columns([1, 1])
    with left:
        st.plotly_chart(
            stress_breakdown_figure(result.stress_breakdown), key="live_breakdown"
        )
    with right:
        st.plotly_chart(
            crop_ranking_figure(result.crop_ranking), key="live_crops"
        )
        st.plotly_chart(
            yield_gap_figure(result.expected_yield, result.yield_ceiling), key="live_yield"
        )

    # --- Parameter status table -------------------------------------------
    st.markdown("### Parameter status")
    status_rows = []
    for name in FEATURE_NAMES:
        spec = FEATURES[name]
        value = values[name]
        in_band = spec["ideal_low"] <= value <= spec["ideal_high"]
        status_rows.append({
            "Parameter": spec["label"],
            "Observed": round(value, 3),
            "Unit": spec["unit"],
            "Ideal low": spec["ideal_low"],
            "Ideal high": spec["ideal_high"],
            "Status": "Optimal" if in_band else ("Below band" if value < spec["ideal_low"] else "Above band"),
            "Stress points": round(result.stress_breakdown[name] * 100, 3),
        })
    st.dataframe(pd.DataFrame(status_rows), hide_index=True)

    # --- Recommendations ---------------------------------------------------
    st.markdown("### Prioritised action plan")
    columns = st.columns(2)
    for index, recommendation in enumerate(result.recommendations):
        with columns[index % 2]:
            st.markdown(recommendation_html(recommendation), unsafe_allow_html=True)

    # --- Explanations ------------------------------------------------------
    with st.expander("Why this diagnosis? Model evidence", expanded=False):
        st.caption(
            "Standardised deviation of each engineered feature from the training population. "
            "Values beyond roughly two sigma are the ones the model weights most heavily."
        )
        profile = z_score_profile(bundle, values)
        profile["label"] = profile["feature"].map(HUMAN_LABELS)
        profile = profile.reindex(profile["z_score"].abs().sort_values(ascending=False).index).head(15)
        st.plotly_chart(
            diverging_bar_figure(profile["label"].tolist(), profile["z_score"].tolist()),
            key="live_zscore",
        )
        st.dataframe(
            profile.assign(**{"z_score": profile["z_score"].round(3)})[["feature", "label", "z_score", "direction"]],
            hide_index=True,
        )

    with st.expander("Engineered feature glossary", expanded=False):
        st.dataframe(
            pd.DataFrame([
                {"Feature": name, "Role": "Raw input", "Agronomic meaning": FEATURES[name]["tooltip"]}
                for name in RAW_FEATURES
            ] + [
                {"Feature": name, "Role": "Engineered", "Agronomic meaning": description}
                for name, description in ENGINEERED_FEATURE_DESCRIPTIONS.items()
            ]),
            hide_index=True,
        )

    # --- Export ------------------------------------------------------------
    st.markdown("### Commit and export")
    note_columns = st.columns([2, 1, 1])
    with note_columns[0]:
        notes = st.text_input(
            "Analyst note (optional, embedded in the PDF)",
            key="analyst_note",
            placeholder="e.g. Sampled after 40 mm rainfall on 12 Oct; re-test nitrogen in 3 weeks.",
        )
    with note_columns[1]:
        if st.button(
            "Add to audit log", key="commit_run", use_container_width=True, type="primary"
        ):
            committed = build_result(
                bundle, values, context["region"], context["season"],
                context["soil_type"], context["irrigation"], notes=notes,
            )
            st.session_state.setdefault("history", []).insert(0, committed)
            st.success(f"Run {committed.run_id} added to the audit log.")
    with note_columns[2]:
        st.metric("Runs logged", len(st.session_state.get("history", [])))

    export_columns = st.columns(3)
    with export_columns[0]:
        st.download_button(
            "Download PDF report",
            data=build_pdf_report(result),
            file_name=f"agrotech_report_{result.run_id}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with export_columns[1]:
        st.download_button(
            "Download CSV record",
            data=build_csv_report(result),
            file_name=f"agrotech_record_{result.run_id}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with export_columns[2]:
        st.caption(f"Inference latency {result.extra['latency_ms']:.2f} ms · model {result.model_version}")


# ==========================================================================
# Tab 2 -- Simulation studio
# ==========================================================================
def render_simulation_tab(bundle, context: Dict[str, str]) -> None:
    """Scenario exploration: presets, response surfaces and Monte Carlo runs."""
    st.markdown("### Scenario builder")
    st.caption(
        "Explore what-if scenarios without touching the live diagnosis. "
        "Parameters here are independent of the sidebar."
    )

    button_columns = st.columns(4)
    preset_names = list(PRESETS.keys())
    for index, name in enumerate(preset_names):
        with button_columns[index % 4]:
            if st.button(name, key=f"sim_preset_{index}", use_container_width=True):
                set_values(PRESETS[name], prefix="sim")
                st.rerun()
    with button_columns[len(preset_names) % 4]:
        if st.button("Randomise", key="sim_random", use_container_width=True):
            randomise_values(prefix="sim")
            st.rerun()
    with button_columns[(len(preset_names) + 1) % 4]:
        if st.button("Reset to defaults", key="sim_reset", use_container_width=True):
            set_values({}, prefix="sim")
            st.rerun()

    parameter_columns = st.columns(5)
    for index, (name, spec) in enumerate(FEATURES.items()):
        with parameter_columns[index % 5]:
            key = f"sim_{name}"
            if key not in st.session_state:
                st.session_state[key] = spec["default"]
            st.slider(
                spec["label"],
                min_value=float(spec["minimum"]),
                max_value=float(spec["maximum"]),
                step=float(spec["step"]),
                format=f"%.{spec['decimals']}f",
                key=key,
                help=spec["tooltip"],
            )

    values = sim_values()
    scenario = build_result(
        bundle, values, context["region"], context["season"], context["soil_type"], context["irrigation"]
    )

    st.divider()
    cards = st.columns(5)
    summary = [
        ("Risk level", scenario.risk_level, RISK_COLORS.get(scenario.risk_level, THEME["primary"])),
        ("Confidence", f"{scenario.risk_confidence * 100:.1f} %", THEME["secondary"]),
        ("Stress index", f"{scenario.stress_score * 100:.1f} %", THEME["moderate"]),
        ("Best crop", scenario.recommended_crop, THEME["primary"]),
        ("Expected yield", f"{scenario.expected_yield:.2f} t/ha", THEME["accent"]),
    ]
    for column, (label, value, accent) in zip(cards, summary):
        with column:
            st.markdown(metric_card_html(label, value, accent=accent), unsafe_allow_html=True)

    # --- Response surface --------------------------------------------------
    st.markdown("### Two-parameter response surface")
    controls = st.columns([1, 1, 1, 1])
    with controls[0]:
        x_feature = st.selectbox(
            "Horizontal axis", FEATURE_NAMES, index=FEATURE_NAMES.index("soil_moisture"),
            format_func=lambda name: FEATURES[name]["label"], key="sweep_x",
        )
    with controls[1]:
        default_y = "air_temperature" if x_feature != "air_temperature" else "rainfall"
        y_feature = st.selectbox(
            "Vertical axis", FEATURE_NAMES, index=FEATURE_NAMES.index(default_y),
            format_func=lambda name: FEATURES[name]["label"], key="sweep_y",
        )
    with controls[2]:
        grid = st.slider("Grid resolution", 10, 30, 18, key="sweep_grid")
    with controls[3]:
        metric = st.selectbox(
            "Surface metric", ["Expected yield (t/ha)", "Risk index", "Crop confidence"],
            key="sweep_metric",
        )

    with st.spinner("Scoring the response surface..."):
        surface = sweep_parameter_grid(
            bundle, values, x_feature, y_feature, grid=grid,
            region=context["region"], season=context["season"],
        )

    if metric.startswith("Expected yield"):
        z = surface.pivot(index="grid_y", columns="grid_x", values="expected_yield").to_numpy()
        unit, zmin, zmax = "t/ha", None, None
    elif metric == "Risk index":
        z = surface.pivot(index="grid_y", columns="grid_x", values="risk_index").to_numpy()
        unit, zmin, zmax = "risk index", 0.0, 2.0
    else:
        z = surface.pivot(index="grid_y", columns="grid_x", values="crop_confidence").to_numpy()
        unit, zmin, zmax = "confidence", 0.0, 1.0

    x_values = np.sort(surface["grid_x"].unique())
    y_values = np.sort(surface["grid_y"].unique())
    st.plotly_chart(
        grid_heatmap_figure(
            z, x_values, y_values,
            x_title=FEATURES[x_feature]["label"],
            y_title=FEATURES[y_feature]["label"],
            title=f"{metric} · {context['region']} · {context['season']}",
            zmin=zmin, zmax=zmax, unit=unit,
            smooth_colorscale=metric.startswith("Expected"),
        ),
        key="sweep_heatmap",
    )

    surface_columns = st.columns([1, 1])
    with surface_columns[0]:
        st.caption("Risk-class composition across the swept grid")
        st.plotly_chart(
            risk_distribution_figure(surface.rename(columns={"risk_level": "risk_level"}), "risk_level"),
            key="sweep_risk_mix",
        )
    with surface_columns[1]:
        st.caption("Crop recommendations across the swept grid")
        crop_counts = surface["recommended_crop"].value_counts().reset_index()
        crop_counts.columns = ["crop", "count"]
        st.dataframe(crop_counts, hide_index=True)

    # --- Monte Carlo -------------------------------------------------------
    st.markdown("### Monte Carlo over real field profiles")
    st.caption(
        "Scores randomly sampled profiles from the master dataset through the trained models, "
        "holding the selected region and season constant."
    )
    monte_columns = st.columns([1, 3])
    with monte_columns[0]:
        sample_size = st.number_input("Sample size", min_value=50, max_value=2000, value=600, step=50, key="mc_n")
        if st.button("Run simulation", type="primary", use_container_width=True, key="mc_run"):
            master, _ = get_master()
            sample = master[RAW_FEATURES].sample(int(sample_size), random_state=7).reset_index(drop=True)
            st.session_state["mc_result"] = predict_batch(
                bundle, sample, region=context["region"], season=context["season"]
            )

    with monte_columns[1]:
        monte = st.session_state.get("mc_result")
        if monte is None:
            st.info("Run the simulation to populate this panel.")
        else:
            cards = st.columns(4)
            cards[0].metric("Mean expected yield", f"{monte['expected_yield'].mean():.2f} t/ha")
            cards[1].metric("High-risk share", f"{(monte['risk_level'] == 'High').mean() * 100:.1f} %")
            cards[2].metric("Mean stress index", f"{monte['risk_index'].mean() / 2 * 100:.1f} %")
            cards[3].metric("Modal recommendation", str(monte["recommended_crop"].mode().iloc[0]))

            left, right = st.columns(2)
            with left:
                st.plotly_chart(risk_distribution_figure(monte, "risk_level"), key="mc_risk")
            with right:
                st.plotly_chart(
                    histogram_figure(monte["expected_yield"], "Expected yield (t/ha)", color=THEME["primary"]),
                    key="mc_yield",
                )
            st.dataframe(
                monte.groupby("recommended_crop", observed=True)
                .agg(
                    fields=("risk_level", "size"),
                    mean_yield=("expected_yield", "mean"),
                    mean_confidence=("risk_confidence", "mean"),
                    high_risk_share=("risk_level", lambda s: float((s == "High").mean())),
                )
                .round(3)
                .sort_values("fields", ascending=False)
                .reset_index(),
                hide_index=True,
            )


# ==========================================================================
# Tab 3 -- Data explorer
# ==========================================================================
def render_data_tab(master: pd.DataFrame, pipeline_report: Optional[Dict]) -> None:
    """The multi-source integration story."""
    st.markdown("### Source integration overview")
    st.caption(
        "Six independent sources are ingested, schema-validated, imputed and merged into one "
        "star-schema master table: four field-level measurements joined on `field_id`, and two "
        "regional benchmarks joined on `(region, season, crop)`."
    )

    raw, validation, issues = get_raw_previews()
    overview = []
    for name in DATASET_ORDER:
        spec = DATASET_SPECS[name]
        frame = raw[name]
        overview.append({
            "Dataset": name,
            "Grain": "field" if "field_id" in spec.column_names else "region × season × crop",
            "Merge key": ", ".join(
                ["field_id"] if "field_id" in spec.column_names else ["region", "season", "crop"]
            ),
            "Rows": len(frame),
            "Columns": frame.shape[1],
            "Description": spec.description,
        })
    st.dataframe(pd.DataFrame(overview), hide_index=True)

    st.markdown("### Schema validation")
    st.caption("Every source is checked for required columns, dtypes, value ranges and category domains before use.")
    validation_frame = pd.DataFrame(list(validation.values()))
    st.dataframe(validation_frame, hide_index=True)

    with st.expander("Validation findings", expanded=False):
        for name, messages in issues.items():
            st.markdown(f"**{name}**")
            for message in messages:
                st.markdown(f"- {message}")

    st.markdown("### Cleaning audit")
    st.caption("Missing-cell imputation, outlier detection and de-duplication per source.")
    st.dataframe(get_cleaning_audit(), hide_index=True)

    st.markdown("### Raw source preview")
    selected = st.selectbox("Source dataset", DATASET_ORDER, key="raw_preview")
    st.dataframe(raw[selected].head(300), hide_index=True)
    nulls = raw[selected].isna().sum().reset_index()
    nulls.columns = ["Column", "Missing cells"]
    st.dataframe(nulls[nulls["Missing cells"] > 0], hide_index=True)

    st.divider()
    st.markdown("### Master dataset")
    st.caption(
        f"{len(master):,} rows × {master.shape[1]} columns · "
        f"{len(RAW_FEATURES)} raw inputs · {len(ENGINEERED_FEATURES)} engineered features · 3 targets"
    )
    st.dataframe(dataset_overview(master), hide_index=True)

    with st.expander("Master dataset preview", expanded=False):
        st.dataframe(master.head(200), hide_index=True)

    # --- Correlations ------------------------------------------------------
    st.markdown("### Correlation structure")
    left, right = st.columns([2, 1])
    with left:
        st.plotly_chart(
            correlation_heatmap_figure(correlation_matrix(master)), key="data_corr"
        )
    with right:
        st.caption("Strongest absolute correlations with the risk label")
        st.dataframe(top_correlations(master, target="stress_score", top_n=12), hide_index=True)
        st.caption("Strongest absolute correlations with the yield target")
        st.dataframe(top_correlations(master, target="yield_attainment", top_n=12), hide_index=True)

    # --- Distributions -----------------------------------------------------
    st.markdown("### Distribution explorer")
    distribution_columns = st.columns([1, 1, 2])
    with distribution_columns[0]:
        column = st.selectbox("Column", FEATURE_COLUMNS, key="dist_col")
    with distribution_columns[1]:
        split_by = st.selectbox("Split by", ["None", "region", "season", "risk_level"], key="dist_split")
    with distribution_columns[2]:
        st.caption(HUMAN_LABELS.get(column, column))
        if column in ENGINEERED_FEATURE_DESCRIPTIONS:
            st.caption(ENGINEERED_FEATURE_DESCRIPTIONS[column])

    if split_by == "None":
        st.plotly_chart(histogram_figure(master[column], HUMAN_LABELS.get(column, column)), key="dist_hist")
    else:
        grouped = (
            master.groupby(split_by, observed=True)[column]
            .apply(lambda series: series.dropna().tolist())
            .to_dict()
        )
        st.dataframe(
            master.groupby(split_by, observed=True)[column]
            .agg(["count", "mean", "std", "min", "max"]).round(3).reset_index(),
            hide_index=True,
        )
        st.caption(f"{column} by {split_by}: " + ", ".join(
            f"{key} (n={len(value)})" for key, value in list(grouped.items())[:6]
        ))

    # --- Regional benchmarks ----------------------------------------------
    st.markdown("### Regional benchmarks")
    regional = (
        master.groupby("region", observed=True)
        .agg(
            fields=("stress_score", "size"),
            mean_stress=("stress_score", "mean"),
            mean_yield=("expected_yield_t_ha", "mean"),
            mean_ndvi=("ndvi", "mean"),
            mean_attainment=("yield_attainment", "mean"),
        )
        .round(3)
        .reset_index()
    )
    st.dataframe(regional, hide_index=True)
    st.plotly_chart(
        grouped_bar_figure(
            regional, "region",
            ["mean_stress", "mean_attainment"],
            title="Mean stress index and yield attainment by region",
            y_title="Value", height=420,
        ),
        key="regional_bars",
    )

    left, right = st.columns(2)
    with left:
        st.plotly_chart(risk_distribution_figure(master, "risk_level"), key="data_risk_mix")
    with right:
        st.plotly_chart(
            histogram_figure(master["expected_yield_t_ha"], "Expected yield (t/ha)"), key="data_yield_hist"
        )

    if pipeline_report:
        with st.expander("Pipeline report", expanded=False):
            st.json(pipeline_report)


# ==========================================================================
# Tab 4 -- Model insights
# ==========================================================================
def render_model_tab(bundle) -> None:
    """Benchmarks, diagnostics and the retrain control."""
    meta = bundle.metadata()

    cards = st.columns(5)
    card_specs = [
        ("Engine version", str(bundle.version), THEME["primary"]),
        ("Training samples", f"{meta['n_samples']:,}", THEME["secondary"]),
        ("Model features", f"{meta['n_features']}", THEME["accent"]),
        ("Risk accuracy", f"{meta['risk_accuracy'] * 100:.1f} %", THEME["primary_dark"]),
        ("Yield R²", f"{meta['yield_r2']:.3f}", THEME["moderate"]),
    ]
    for column, (label, value, accent) in zip(cards, card_specs):
        with column:
            st.markdown(metric_card_html(label, value, accent=accent), unsafe_allow_html=True)

    st.write("")
    st.markdown("### Headline metrics")
    metric_columns = st.columns(3)
    with metric_columns[0]:
        st.markdown("**Risk classifier**")
        st.dataframe(
            pd.DataFrame([
                {"Metric": "Accuracy", "Value": round(bundle.risk_metrics["accuracy"], 4)},
                {"Metric": "Balanced accuracy", "Value": round(bundle.risk_metrics["balanced_accuracy"], 4)},
                {"Metric": "F1 (macro)", "Value": round(bundle.risk_metrics["f1_macro"], 4)},
                {"Metric": "ROC-AUC (OvR)", "Value": round(bundle.risk_metrics["roc_auc_ovr"], 4)},
                {"Metric": "Cohen's kappa", "Value": round(bundle.risk_metrics["cohen_kappa"], 4)},
                {"Metric": "Log loss", "Value": round(bundle.risk_metrics["log_loss"], 4)},
            ]), hide_index=True,
        )
    with metric_columns[1]:
        st.markdown("**Crop recommender**")
        st.dataframe(
            pd.DataFrame([
                {"Metric": "Accuracy", "Value": round(bundle.crop_metrics["accuracy"], 4)},
                {"Metric": "F1 (macro)", "Value": round(bundle.crop_metrics["f1_macro"], 4)},
                {"Metric": "ROC-AUC (OvR)", "Value": round(bundle.crop_metrics["roc_auc_ovr"], 4)},
                {"Metric": "Cohen's kappa", "Value": round(bundle.crop_metrics["cohen_kappa"], 4)},
                {"Metric": "Rule-engine agreement", "Value": round(bundle.crop_metrics["rule_engine_agreement"], 4)},
                {"Metric": "Label ceiling", "Value": round(bundle.crop_metrics["label_ceiling"], 4)},
            ]), hide_index=True,
        )
        st.caption(
            "The label ceiling is the share of test rows where the cultivated crop matches the "
            "deterministic rule engine; the model cannot legitimately exceed it."
        )
    with metric_columns[2]:
        st.markdown("**Yield regressor**")
        st.dataframe(
            pd.DataFrame([
                {"Metric": "R²", "Value": round(bundle.yield_metrics["r2"], 4)},
                {"Metric": "MAE (attainment)", "Value": round(bundle.yield_metrics["mae"], 4)},
                {"Metric": "RMSE (attainment)", "Value": round(bundle.yield_metrics["rmse"], 4)},
                {"Metric": "MAPE", "Value": round(bundle.yield_metrics["mape"], 2)},
                {"Metric": "90 % error band", "Value": round(bundle.yield_metrics["prediction_interval"], 4)},
                {"Metric": "Residual σ", "Value": round(bundle.yield_metrics["residual_std"], 4)},
            ]), hide_index=True,
        )
        st.caption("Yield is modelled as the attainment fraction of the crop's attainable yield.")

    # --- Benchmarks --------------------------------------------------------
    st.markdown("### Algorithm benchmarks")
    head = st.radio(
        "Model head", ["risk", "crop", "yield"], horizontal=True,
        format_func=lambda value: {"risk": "Risk classifier", "crop": "Crop recommender", "yield": "Yield regressor"}[value],
        key="bench_head",
    )
    comparison = comparison_frame(bundle, head)
    st.plotly_chart(model_comparison_figure(comparison), key="bench_chart")
    st.dataframe(comparison, hide_index=True)
    st.caption(
        f"Cross-validated over {meta['cv_folds']} folds on the training split "
        f"({meta['n_train']:,} rows); the winner is refit and scored on the held-out {meta['n_test']:,} rows."
    )

    # --- Confusion + ROC ---------------------------------------------------
    classification_columns = st.columns(2)
    with classification_columns[0]:
        matrix, labels = confusion_frame(bundle, "risk")
        st.plotly_chart(confusion_matrix_figure(matrix, labels), key="cm_risk")
    with classification_columns[1]:
        st.plotly_chart(roc_figure(roc_curves(bundle, "risk")), key="roc_risk")

    with st.expander("Crop recommender diagnostics", expanded=False):
        matrix, labels = confusion_frame(bundle, "crop")
        st.plotly_chart(confusion_matrix_figure(matrix, labels, height=520), key="cm_crop")
        st.dataframe(
            pd.DataFrame(bundle.crop_metrics["per_class"]).T.reset_index(names="Crop"),
            hide_index=True,
        )

    with st.expander("Risk classifier per-class metrics", expanded=False):
        st.dataframe(
            pd.DataFrame(bundle.risk_metrics["per_class"]).T.reset_index(names="Risk class"),
            hide_index=True,
        )

    # --- Feature importance ------------------------------------------------
    st.markdown("### Feature importance")
    importance_head = st.radio(
        "Importance source", ["risk", "crop", "yield"], horizontal=True, key="imp_head",
        format_func=lambda value: {"risk": "Risk classifier", "crop": "Crop recommender", "yield": "Yield regressor"}[value],
    )
    st.plotly_chart(
        feature_importance_figure(feature_importance_frame(bundle, importance_head)), key="importance_chart"
    )

    # --- Retrain -----------------------------------------------------------
    st.divider()
    st.markdown("### Retrain")
    st.caption(
        "Retrains all three heads from the current master dataset using 5-fold cross-validated "
        "model selection. Retraining overwrites the saved bundle."
    )
    retrain_columns = st.columns([1, 3])
    with retrain_columns[0]:
        quick = st.toggle("Fast mode (3-fold CV)", value=False, key="retrain_quick")
    with retrain_columns[1]:
        if st.button("Retrain models", type="primary", key="retrain_button"):
            master, _ = get_master()
            with st.spinner("Benchmarking estimators and refitting the winners..."):
                refreshed = train_all_models(master, quick=quick)
                save_bundle(refreshed)
            refresh_data_caches()
            st.success("Retrained and saved. Reloading the app with the new bundle.")
            st.rerun()

    with st.expander("Full training metadata", expanded=False):
        st.json(meta)


# ==========================================================================
# Tab 5 -- Audit and reports
# ==========================================================================
def render_audit_tab() -> None:
    """Committed run history with PDF/CSV/JSON export."""
    history: List[DiagnosticResult] = st.session_state.get("history", [])
    st.markdown("### Audit log")
    st.caption(
        "Every committed run stores its full parameter snapshot, so any report can be "
        "reproduced or re-scored after a retrain."
    )
    if not history:
        st.info(
            "No runs committed yet. Run a diagnosis in the Live Diagnostic tab and press "
            "'Add to audit log'."
        )
        return

    summary = st.columns(4)
    summary[0].metric("Runs logged", len(history))
    summary[1].metric("High-risk runs", sum(1 for record in history if record.risk_level == "High"))
    summary[2].metric("Mean stress index", f"{np.mean([r.stress_score for r in history]) * 100:.1f} %")
    summary[3].metric("Mean expected yield", f"{np.mean([r.expected_yield for r in history]):.2f} t/ha")

    st.dataframe(pd.DataFrame([record.summary_row() for record in history]), hide_index=True)

    st.markdown("### Export the full log")
    export_columns = st.columns(3)
    with export_columns[0]:
        st.download_button(
            "Download history (CSV)", build_history_csv(history),
            "agrotech_audit_history.csv", "text/csv", use_container_width=True,
        )
    with export_columns[1]:
        st.download_button(
            "Download history (JSON)", build_history_json(history),
            "agrotech_audit_history.json", "application/json", use_container_width=True,
        )
    with export_columns[2]:
        if st.button("Clear audit log", key="clear_history", use_container_width=True):
            st.session_state["history"] = []
            st.rerun()

    st.markdown("### Individual run report")
    options = [
        f"{record.run_id} · {record.risk_level} risk · {record.recommended_crop} · {record.timestamp}"
        for record in history
    ]
    index = st.selectbox(
        "Select a run", range(len(options)), format_func=lambda value: options[value], key="audit_select"
    )
    record = history[index]

    left, right = st.columns([2, 1])
    with left:
        detail = pd.DataFrame([
            {"Field": key, "Value": str(value)} for key, value in record.as_dict().items()
        ])
        st.dataframe(detail, hide_index=True, height=440)
    with right:
        st.markdown(
            metric_card_html(
                "Risk level", record.risk_level,
                caption=f"Confidence {record.risk_confidence * 100:.1f} %",
                accent=RISK_COLORS.get(record.risk_level, THEME["primary"]),
            ),
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown(
            metric_card_html(
                "Expected yield", f"{record.expected_yield:.2f}", unit="t/ha",
                caption=f"of {record.yield_ceiling:.2f} t/ha attainable", accent=THEME["accent"],
            ),
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown(
            metric_card_html(
                "Recommended crop", record.recommended_crop,
                caption=f"{record.crop_confidence * 100:.1f} % suitability", accent=THEME["primary"],
            ),
            unsafe_allow_html=True,
        )
        st.write("")
        st.download_button(
            "Download this run (PDF)", build_pdf_report(record),
            f"agrotech_report_{record.run_id}.pdf", "application/pdf", use_container_width=True,
        )

    st.markdown("#### Recorded action plan")
    columns = st.columns(2)
    for position, recommendation in enumerate(record.recommendations):
        with columns[position % 2]:
            st.markdown(recommendation_html(recommendation), unsafe_allow_html=True)


# ==========================================================================
# Shell
# ==========================================================================
def render_hero(bundle, master: pd.DataFrame) -> None:
    """Branded header with live engine facts."""
    risk_model = bundle.risk_model_name if bundle is not None else "not trained"
    st.markdown(
        f"""
        <div class="hero">
          <h1>Precision Agriculture &amp; Environmental Diagnostic Engine</h1>
          <p>Six independent data sources merged into {len(master):,} field records ·
             {len(RAW_FEATURES)} agronomic inputs expanded to {len(FEATURE_COLUMNS)} model features ·
             three supervised heads</p>
          <span class="pill">Risk classifier · {risk_model}</span>
          <span class="pill">Crop recommender</span>
          <span class="pill">Yield regressor</span>
          <span class="pill">Rule-engine explainability</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_setup_screen(master: pd.DataFrame) -> None:
    """Shown when no trained bundle is present on disk."""
    st.error("No trained model bundle was found in `models/`.")
    st.markdown("#### One-time setup")
    st.markdown(
        "The master dataset is ready, but the three model heads have not been fitted yet. "
        "Either run `python -m scripts.train` from a terminal, or train in place below."
    )
    st.dataframe(
        pd.DataFrame([
            {"Artefact": "Master dataset", "Status": f"{len(master):,} rows", "Note": "ready"},
            {"Artefact": "Model bundle", "Status": "missing", "Note": "models/model_bundle.joblib"},
        ]),
        hide_index=True,
    )
    if st.button("Train all three heads now", type="primary"):
        with st.spinner("Benchmarking estimators, cross-validating and refitting the winners..."):
            trained = train_all_models(master)
            save_bundle(trained)
        refresh_data_caches()
        st.rerun()


def render_domain_switcher() -> str:
    """Top-level navigation between the two engines on the platform."""
    with st.sidebar:
        st.markdown("### AgroTech Platform")
        domain = st.radio(
            "Engine",
            [DOMAIN_FIELD, DOMAIN_GREENHOUSE],
            index=0,
            key="domain_switcher",
            label_visibility="collapsed",
            help="Switch between the open-field agronomy engine and the greenhouse control room.",
        )
        st.divider()
    return domain


def main() -> None:
    """Assemble the dashboard."""
    st.markdown(load_css(), unsafe_allow_html=True)

    domain = render_domain_switcher()
    if domain == DOMAIN_GREENHOUSE:
        from greenhouse.dashboard import render_app as render_greenhouse

        render_greenhouse()
        return

    bundle = get_bundle()
    context = render_sidebar(bundle)
    master, pipeline_report = get_master()
    st.session_state.setdefault("history", [])

    render_hero(bundle, master)

    if bundle is None:
        render_setup_screen(master)
        render_data_tab(master, pipeline_report)
        return

    tabs = st.tabs([
        "Live Diagnostic",
        "Simulation Studio",
        "Data Explorer",
        "Model Insights",
        "Audit & Reports",
    ])
    with tabs[0]:
        render_live_tab(bundle, context)
    with tabs[1]:
        render_simulation_tab(bundle, context)
    with tabs[2]:
        render_data_tab(master, pipeline_report)
    with tabs[3]:
        render_model_tab(bundle)
    with tabs[4]:
        render_audit_tab()

    st.markdown(
        '<div class="footer-note">'
        "AgroTech Precision Diagnostic Engine · capstone build · "
        "advisory output from a statistical model, validate with a qualified agronomist before "
        "field-scale implementation."
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        st.error("The engine hit an unexpected error while rendering.")
        st.code(traceback.format_exc())

"""Unit and integration tests for the AgroTech Precision Diagnostic Engine.

Run with::

    pytest -q
"""

from __future__ import annotations

import io
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from config import (
    CROP_PROFILES,
    CROP_YIELD_POTENTIAL,
    FEATURES,
    FEATURE_NAMES,
    RISK_CLASSES,
    RISK_THRESHOLDS,
)
from data_loader import (
    DATASET_ORDER,
    DATASET_SPECS,
    clean_dataset,
    detect_outliers_iqr,
    detect_outliers_zscore,
    impute_missing,
    validate_schema,
)
from data_processor import (
    ENGINEERED_FEATURE_DESCRIPTIONS,
    ENGINEERED_FEATURES,
    FEATURE_COLUMNS,
    RAW_FEATURES,
    build_features,
    correlation_matrix,
    derive_crop_and_risk,
    engineer_features,
)
from model import (
    RISK_LABEL_NAMES,
    build_inference_frame,
    decode_risk_labels,
    encode_risk_labels,
    predict,
    predict_batch,
    sweep_parameter_grid,
)
from utils import (
    DiagnosticResult,
    agronomic_stress_score,
    build_csv_report,
    build_history_csv,
    build_history_json,
    build_pdf_report,
    build_recommendations,
    crop_similarity_scores,
    feature_stress,
    make_run_id,
    rank_crops,
    score_to_band,
    stress_breakdown,
    stress_to_risk,
)


def build_record(bundle, notes: str = "Test note.") -> DiagnosticResult:
    """Assemble an audit record the same way the dashboard does."""
    values = {name: spec["default"] for name, spec in FEATURES.items()}
    prediction = predict(bundle, values, region="North Plains", season="Kharif")
    score = agronomic_stress_score(values)
    return DiagnosticResult(
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        region="North Plains",
        soil_type="Loamy",
        irrigation="Drip",
        season="Kharif",
        features=values,
        risk_level=prediction.risk_level,
        risk_confidence=prediction.risk_confidence,
        risk_probabilities=prediction.risk_probabilities,
        stress_score=score,
        stress_breakdown=stress_breakdown(values),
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
    )


# ==========================================================================
# Configuration integrity
# ==========================================================================
class TestConfiguration:
    def test_ten_input_parameters(self):
        assert len(FEATURE_NAMES) == 10
        assert len(FEATURES) == 10

    def test_weights_sum_to_one(self):
        assert sum(spec["weight"] for spec in FEATURES.values()) == pytest.approx(1.0, abs=1e-9)

    def test_ideal_band_inside_plausible_range(self):
        for name, spec in FEATURES.items():
            assert spec["minimum"] < spec["ideal_low"] <= spec["ideal_high"] < spec["maximum"], name
            assert spec["minimum"] <= spec["default"] <= spec["maximum"], name

    def test_every_crop_profile_covers_every_feature(self):
        for crop, profile in CROP_PROFILES.items():
            assert set(profile) == set(FEATURE_NAMES), crop

    def test_risk_thresholds_are_ordered(self):
        low, high = RISK_THRESHOLDS
        assert 0 < low < high < 1
        assert len(RISK_CLASSES) == 3

    def test_risk_label_codes_round_trip(self):
        codes = encode_risk_labels(RISK_CLASSES)
        assert list(codes) == [0, 1, 2]
        assert decode_risk_labels(codes) == RISK_CLASSES
        assert RISK_LABEL_NAMES[2] == "High"


# ==========================================================================
# Rule engine
# ==========================================================================
class TestRuleEngine:
    def test_stress_is_bounded(self):
        for name, spec in FEATURES.items():
            for value in np.linspace(spec["minimum"], spec["maximum"], 25):
                penalty = feature_stress(name, float(value))
                assert 0.0 <= penalty <= 1.0, (name, value, penalty)

    def test_stress_is_zero_at_band_midpoint_and_grows_outward(self):
        spec = FEATURES["soil_ph"]
        midpoint = (spec["ideal_low"] + spec["ideal_high"]) / 2
        assert feature_stress("soil_ph", midpoint) == pytest.approx(0.0, abs=1e-9)
        assert feature_stress("soil_ph", spec["ideal_low"]) > 0.0
        assert feature_stress("soil_ph", 4.0) > feature_stress("soil_ph", 5.5)

    def test_optimal_profile_scores_below_stressed_profile(self):
        optimal = {name: (s["ideal_low"] + s["ideal_high"]) / 2 for name, s in FEATURES.items()}
        stressed = dict(optimal)
        stressed.update({"soil_moisture": 9.0, "rainfall": 12.0, "soil_ph": 4.0, "ndvi": 0.1})

        assert agronomic_stress_score(optimal) < agronomic_stress_score(stressed)
        assert agronomic_stress_score(optimal) < RISK_THRESHOLDS[0]
        assert stress_to_risk(agronomic_stress_score(stressed)) == "High"

    def test_breakdown_is_weighted_and_additive(self):
        values = {name: spec["default"] for name, spec in FEATURES.items()}
        breakdown = stress_breakdown(values)
        assert set(breakdown) == set(FEATURE_NAMES)
        assert sum(breakdown.values()) == pytest.approx(
            agronomic_stress_score(values) * sum(FEATURES[f]["weight"] for f in FEATURE_NAMES), abs=1e-9
        )

    def test_crop_similarity_prefers_the_matching_profile(self):
        rice_profile = {name: CROP_PROFILES["Rice"][name] for name in FEATURE_NAMES}
        scores = crop_similarity_scores(rice_profile)
        assert max(scores, key=scores.get) == "Rice"
        assert all(0.0 <= score <= 1.0 for score in scores.values())

    def test_ranking_is_sorted_and_bounded(self):
        values = {name: spec["default"] for name, spec in FEATURES.items()}
        ranking = rank_crops(values, top_k=5)
        assert len(ranking) == 5
        scores = [score for _, score in ranking]
        assert scores == sorted(scores, reverse=True)

    def test_recommendations_are_never_empty_and_prioritised(self):
        assert build_recommendations({name: s["default"] for name, s in FEATURES.items()})
        stressed = {name: FEATURES[name]["minimum"] for name in FEATURE_NAMES}
        recommendations = build_recommendations(stressed)
        assert recommendations[0]["severity"] == "high"
        assert all({"severity", "title", "detail", "action"} <= set(item) for item in recommendations)

    def test_score_bands_cover_the_unit_interval(self):
        assert score_to_band(0.0) == "Optimal"
        assert score_to_band(0.25) == "Watch List"
        assert score_to_band(0.9) == "Intervention Required"


# ==========================================================================
# Data generation and schema validation
# ==========================================================================
class TestGenerators:
    def test_every_source_is_generated_with_its_declared_schema(self, raw_sources):
        assert set(raw_sources) == set(DATASET_ORDER)
        for name, frame in raw_sources.items():
            spec = DATASET_SPECS[name]
            assert not frame.empty
            assert set(spec.column_names).issubset(frame.columns)
            report = validate_schema(frame, spec)
            assert report.passed, (name, report.issues())

    def test_loading_is_reproducible_across_processes(self):
        """Guards the seed plumbing: ``hash()`` is salted per process, so a single
        in-process check cannot prove the synthetic pipeline is reproducible."""
        import subprocess
        import sys
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        script = (
            "import hashlib, sys;"
            f"sys.path.insert(0, r'{root}');"
            "from data_loader import load_raw_datasets;"
            "frames = load_raw_datasets();"
            "digest = hashlib.md5(b''.join(f.to_csv(index=False).encode() for f in frames.values()));"
            "print(digest.hexdigest())"
        )
        digests = []
        for _ in range(2):
            completed = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True, text=True, cwd=str(root), check=True,
            )
            # The engine logs to stdout, so the digest is the final line.
            digests.append(completed.stdout.strip().splitlines()[-1])
        assert len(digests[0]) == 32, digests
        assert digests[0] == digests[1], "synthetic sources are not reproducible across processes"

    def test_field_level_sources_share_one_register(self, raw_sources):
        register = raw_sources["soil_metrics"][["field_id", "region", "season"]]
        for name in ("weather_telemetry", "satellite_ndvi", "water_table"):
            other = raw_sources[name][["field_id", "region", "season"]]
            assert len(other) == len(register)
            assert set(register["field_id"]) == set(other["field_id"])

    def test_generation_is_deterministic(self, raw_sources):
        from data_loader import generate_soil_metrics

        assert generate_soil_metrics(64).equals(generate_soil_metrics(64))

    def test_measurements_respect_plausible_ranges(self, raw_sources):
        frame = raw_sources["soil_metrics"]
        for name in ("nitrogen", "phosphorus", "potassium", "soil_ph", "soil_moisture"):
            spec = FEATURES[name]
            assert frame[name].min() >= spec["minimum"] - 1e-6
            assert frame[name].max() <= spec["maximum"] + 1e-6

    def test_regional_soil_signature_is_visible(self, raw_sources):
        frame = raw_sources["soil_metrics"]
        arid = frame.loc[frame["region"] == "Western Arid", "soil_ph"].mean()
        delta = frame.loc[frame["region"] == "Coastal Delta", "soil_ph"].mean()
        assert arid > delta, "arid soils should be more alkaline than delta soils"


class TestValidation:
    def test_missing_column_fails_validation(self, raw_sources):
        broken = raw_sources["soil_metrics"].drop(columns=["nitrogen"])
        report = validate_schema(broken, DATASET_SPECS["soil_metrics"])
        assert not report.passed
        assert "nitrogen" in report.missing_columns

    def test_out_of_range_values_are_reported(self, raw_sources):
        broken = raw_sources["soil_metrics"].copy()
        broken.loc[broken.index[:5], "soil_ph"] = 42.0
        report = validate_schema(broken, DATASET_SPECS["soil_metrics"])
        assert report.range_violations.get("soil_ph") == 5

    def test_invalid_category_values_are_reported(self, raw_sources):
        broken = raw_sources["soil_metrics"].copy()
        broken.loc[broken.index[:3], "soil_type"] = "Unobtainium"
        report = validate_schema(broken, DATASET_SPECS["soil_metrics"])
        assert report.domain_violations.get("soil_type") == 3

    def test_duplicate_keys_are_reported(self, raw_sources):
        frame = raw_sources["soil_metrics"]
        doubled = pd.concat([frame, frame.head(4)], ignore_index=True)
        report = validate_schema(doubled, DATASET_SPECS["soil_metrics"])
        assert report.duplicate_keys == 4

    def test_validation_summary_is_tabular(self, raw_sources):
        from data_loader import validate_all, validation_summary

        summary = validation_summary(validate_all(raw_sources).values())
        assert len(summary) == len(DATASET_ORDER)
        assert (summary["Status"] == "PASS").all()


# ==========================================================================
# Cleaning pipeline
# ==========================================================================
class TestCleaning:
    def test_imputation_removes_every_missing_cell(self, raw_sources):
        frame = raw_sources["weather_telemetry"].copy()
        frame.loc[frame.index[:20], "rainfall"] = np.nan
        frame.loc[frame.index[:5], "station_id"] = np.nan

        filled, summary = impute_missing(frame, strategy="group_median")
        assert filled.isna().sum().sum() == 0
        assert summary["rainfall"] == 20
        assert summary["station_id"] == 5

    @pytest.mark.parametrize("strategy", ["group_median", "knn", "iterative"])
    def test_all_imputation_strategies_converge(self, raw_sources, strategy):
        frame = raw_sources["soil_metrics"].copy()
        frame.loc[frame.index[:15], "potassium"] = np.nan
        filled, _ = impute_missing(frame, strategy=strategy)
        assert filled["potassium"].isna().sum() == 0

    def test_iqr_detector_finds_injected_spikes(self):
        series = pd.Series(np.concatenate([np.full(200, 10.0), [5000.0]]))
        mask = detect_outliers_iqr(series)
        assert mask.sum() == 1
        assert bool(mask.iloc[-1]) is True

    def test_iqr_detector_flags_a_spike_on_a_constant_column(self):
        series = pd.Series([7.5] * 50 + [900.0])
        assert detect_outliers_iqr(series).sum() == 1

    def test_iqr_detector_is_quiet_on_a_normal_column(self):
        rng = np.random.default_rng(3)
        series = pd.Series(rng.normal(50, 5, 400))
        assert detect_outliers_iqr(series).mean() < 0.02

    def test_zscore_detector_finds_extreme_values(self):
        series = pd.Series(np.random.default_rng(0).normal(50, 5, 500))
        series.iloc[0] = 500.0
        mask = detect_outliers_zscore(series, threshold=3.0)
        assert bool(mask.iloc[0]) is True

    def test_cleaning_pipeline_produces_a_clean_frame(self, raw_sources):
        frame = raw_sources["soil_metrics"].copy()
        frame.loc[frame.index[:30], "nitrogen"] = np.nan
        frame.loc[frame.index[100:103], "nitrogen"] = 10_000.0

        cleaned, report = clean_dataset("soil_metrics", frame)
        assert cleaned.isna().sum().sum() == 0
        assert report.imputed_cells["nitrogen"] == 30
        assert cleaned["nitrogen"].max() < 10_000.0
        assert report.validation is not None

    def test_recleaning_leaves_declared_columns_unchanged(self, cleaned_sources):
        frame = cleaned_sources["pest_incidence"]
        declared = [c for c in DATASET_SPECS["pest_incidence"].column_names]
        again, _ = clean_dataset("pest_incidence", frame)
        pd.testing.assert_frame_equal(
            frame[declared].reset_index(drop=True), again[declared].reset_index(drop=True)
        )

    def test_duplicate_keys_are_dropped(self, raw_sources):
        frame = raw_sources["water_table"]
        doubled = pd.concat([frame, frame], ignore_index=True)
        cleaned, report = clean_dataset("water_table", doubled)
        assert report.duplicates_removed == len(frame)
        assert not cleaned["field_id"].duplicated().any()


# ==========================================================================
# Feature engineering
# ==========================================================================
class TestFeatureEngineering:
    def test_feature_block_matches_declared_columns(self, master_dataset):
        features = build_features(master_dataset)
        assert list(features.columns) == FEATURE_COLUMNS
        assert features.shape == (len(master_dataset), len(RAW_FEATURES) + len(ENGINEERED_FEATURES))
        assert features.isna().sum().sum() == 0

    def test_engineered_feature_descriptions_cover_the_block(self):
        assert set(ENGINEERED_FEATURES) == set(ENGINEERED_FEATURE_DESCRIPTIONS)

    def test_engineering_is_deterministic_and_idempotent(self, field_frame):
        once = engineer_features(field_frame.head(50))
        twice = engineer_features(once)
        pd.testing.assert_frame_equal(once, twice)

    def test_engineering_rejects_an_incomplete_input(self, raw_sources):
        with pytest.raises(KeyError, match="missing"):
            engineer_features(raw_sources["soil_metrics"].head(5))

    def test_derived_ratios_are_consistent(self, field_frame):
        frame = engineer_features(field_frame.head(40))
        assert np.allclose(frame["npk_total"], frame["nitrogen"] + frame["phosphorus"] + frame["potassium"])
        assert np.allclose(frame["canopy_moisture"], frame["ndvi"] * frame["soil_moisture"])
        assert (frame["ph_acidic"].isin([0.0, 1.0])).all()

    def test_moisture_flags_are_mutually_exclusive(self, master_dataset):
        engineered = engineer_features(master_dataset)
        assert (engineered["moisture_deficit"] * engineered["moisture_excess"] == 0).all()

    def test_correlation_matrix_is_square_symmetric(self, master_dataset):
        matrix = correlation_matrix(master_dataset)
        assert matrix.shape == (len(FEATURE_COLUMNS), len(FEATURE_COLUMNS))
        assert np.allclose(matrix.to_numpy(), matrix.to_numpy().T)
        assert np.allclose(np.diag(matrix.to_numpy()), 1.0)


# ==========================================================================
# Target derivation
# ==========================================================================
class TestTargets:
    def test_risk_labels_are_in_the_declared_domain(self, master_dataset):
        assert set(master_dataset["risk_level"].unique()) <= set(RISK_CLASSES)

    def test_crop_target_wobbles_around_the_rule_engine(self, master_dataset):
        agreement = (master_dataset["recommended_crop"] == master_dataset["rule_top_crop"]).mean()
        assert 0.75 < agreement < 1.0

    def test_labels_are_deterministic_for_a_fixed_seed(self, cleaned_sources):
        first = derive_crop_and_risk(
            pd.DataFrame([{n: FEATURES[n]["default"] for n in RAW_FEATURES}] * 20), seed=7
        )
        second = derive_crop_and_risk(
            pd.DataFrame([{n: FEATURES[n]["default"] for n in RAW_FEATURES}] * 20), seed=7
        )
        assert first["recommended_crop"].tolist() == second["recommended_crop"].tolist()

    def test_yield_attainment_is_physically_bounded(self, master_dataset):
        attainment = master_dataset["yield_attainment"]
        assert attainment.between(0.0, 1.25).all()
        expected = master_dataset["yield_attainment"] * master_dataset["yield_potential_t_ha"]
        assert np.allclose(expected, master_dataset["expected_yield_t_ha"], atol=1e-2)

    def test_expected_yield_never_exceeds_the_crop_ceiling_by_far(self, master_dataset):
        ratio = master_dataset["expected_yield_t_ha"] / master_dataset["yield_potential_t_ha"]
        assert ratio.max() <= 1.26

    def test_all_three_risk_classes_are_populated(self, master_dataset):
        counts = master_dataset["risk_level"].value_counts()
        assert set(counts.index) == set(RISK_CLASSES)


# ==========================================================================
# Merging
# ==========================================================================
class TestMerging:
    def test_master_dataset_carries_every_source(self, master_dataset):
        expected_columns = {
            "nitrogen", "phosphorus", "potassium", "soil_ph", "soil_moisture",
            "air_temperature", "humidity", "rainfall", "ndvi", "water_table_depth",
            "regional_yield_t_ha", "incidence_index", "recharge_rate", "cloud_cover",
        }
        assert expected_columns.issubset(master_dataset.columns)

    def test_one_row_per_field(self, master_dataset, raw_sources):
        assert len(master_dataset) == len(raw_sources["soil_metrics"])
        assert not master_dataset["field_id"].duplicated().any()

    def test_cross_source_consistency_is_verified(self, cleaned_sources):
        from data_processor import check_field_consistency

        mismatches = check_field_consistency(
            cleaned_sources["soil_metrics"], cleaned_sources["weather_telemetry"], "weather_telemetry"
        )
        assert mismatches == 0

    def test_consistency_check_detects_a_mismatch(self, cleaned_sources):
        from data_processor import check_field_consistency

        corrupted = cleaned_sources["weather_telemetry"].copy()
        corrupted["region"] = "Western Arid"
        assert check_field_consistency(
            cleaned_sources["soil_metrics"], corrupted, "weather_telemetry"
        ) > 0

    def test_crop_specific_benchmarks_are_not_model_inputs(self):
        """Targets and their drivers must never appear in the feature block."""
        forbidden = {
            "recommended_crop", "rule_top_crop", "risk_level", "yield_attainment",
            "expected_yield_t_ha", "yield_potential_t_ha", "stress_score",
            "regional_yield_t_ha", "regional_area_ha", "regional_production_t",
            "incidence_index", "severity", "crop",
        }
        assert forbidden.isdisjoint(FEATURE_COLUMNS)

    def test_regional_features_are_constant_within_a_region_and_season(self, master_dataset):
        grouped = (
            master_dataset.groupby(["region", "season"], observed=True)[
                ["region_season_yield_mean", "region_season_pest_mean"]
            ]
            .nunique()
            .to_numpy()
        )
        assert (grouped == 1).all()


# ==========================================================================
# Model training and evaluation
# ==========================================================================
class TestModels:
    def test_all_heads_are_trained_and_serialisable(self, trained_bundle):
        for name in ("risk_model", "crop_model", "yield_model"):
            assert hasattr(getattr(trained_bundle, name), "predict")

    def test_risk_metrics_beat_the_majority_class(self, trained_bundle, master_dataset):
        majority = master_dataset["risk_level"].value_counts(normalize=True).max()
        assert trained_bundle.risk_metrics["accuracy"] >= majority
        assert trained_bundle.risk_metrics["roc_auc_ovr"] > 0.7

    def test_confusion_matrix_uses_the_declared_labels(self, trained_bundle):
        from model import confusion_frame

        matrix, labels = confusion_frame(trained_bundle, "risk")
        assert labels == RISK_CLASSES
        assert matrix.shape == (3, 3)
        assert matrix.sum() == trained_bundle.risk_metrics["n_test"]

    def test_classifier_probabilities_are_normalised(self, trained_bundle, master_dataset):
        features = build_inference_frame(
            trained_bundle, {name: spec["default"] for name, spec in FEATURES.items()}
        )
        for model in (trained_bundle.risk_model, trained_bundle.crop_model):
            assert model.predict_proba(features).sum() == pytest.approx(1.0, abs=1e-6)

    def test_training_metadata_is_recorded(self, trained_bundle):
        metadata = trained_bundle.metadata()
        assert metadata["n_features"] == len(FEATURE_COLUMNS)
        assert metadata["raw_feature_count"] == 10
        assert metadata["n_train"] + metadata["n_test"] == metadata["n_samples"]
        assert metadata["cv_folds"] >= 3

    def test_bundle_survives_a_save_load_round_trip(self, trained_bundle, tmp_path):
        import joblib

        path = tmp_path / "bundle.joblib"
        joblib.dump(trained_bundle, path)
        restored = joblib.load(path)

        values = {name: spec["default"] for name, spec in FEATURES.items()}
        original = predict(trained_bundle, values)
        reloaded = predict(restored, values)
        assert original.risk_level == reloaded.risk_level
        assert original.recommended_crop == reloaded.recommended_crop
        assert original.expected_yield == pytest.approx(reloaded.expected_yield)

    def test_crop_model_stays_below_the_label_ceiling(self, trained_bundle):
        assert trained_bundle.crop_metrics["accuracy"] <= trained_bundle.crop_metrics["label_ceiling"] + 0.05


# ==========================================================================
# Inference
# ==========================================================================
class TestInference:
    def test_prediction_contract(self, trained_bundle):
        values = {name: spec["default"] for name, spec in FEATURES.items()}
        result = predict(trained_bundle, values, region="North Plains", season="Kharif")

        assert result.risk_level in RISK_CLASSES
        assert 0.0 <= result.risk_confidence <= 1.0
        assert set(result.risk_probabilities) == set(RISK_CLASSES)
        assert sum(result.risk_probabilities.values()) == pytest.approx(1.0, abs=1e-6)
        assert result.recommended_crop in CROP_PROFILES
        assert len(result.crop_ranking) == 5
        assert result.expected_yield >= 0.0
        assert 0.0 < result.expected_yield <= result.yield_potential * 1.3
        assert result.latency_ms >= 0.0

    def test_optimal_profile_is_not_high_risk(self, trained_bundle):
        optimal = {name: (s["ideal_low"] + s["ideal_high"]) / 2 for name, s in FEATURES.items()}
        result = predict(trained_bundle, optimal)
        assert result.risk_level in {"Low", "Moderate"}
        assert result.risk_probabilities["Low"] > result.risk_probabilities["High"]

    def test_stressed_profile_shifts_towards_high_risk(self, trained_bundle):
        optimal = {name: (s["ideal_low"] + s["ideal_high"]) / 2 for name, s in FEATURES.items()}
        stressed = dict(optimal)
        stressed.update({
            "soil_moisture": 10.0, "rainfall": 15.0, "air_temperature": 44.0,
            "soil_ph": 4.0, "ndvi": 0.1, "nitrogen": 12.0, "water_table_depth": 15.0,
        })
        baseline = predict(trained_bundle, optimal)
        damaged = predict(trained_bundle, stressed)
        assert damaged.risk_probabilities["High"] > baseline.risk_probabilities["High"]
        assert damaged.expected_yield < baseline.expected_yield

    def test_yield_potential_matches_the_recommended_crop(self, trained_bundle, master_dataset):
        values = {name: float(master_dataset[name].median()) for name in RAW_FEATURES}
        result = predict(trained_bundle, values)
        assert result.yield_potential == pytest.approx(CROP_YIELD_POTENTIAL[result.recommended_crop])

    def test_region_changes_the_regional_features(self, trained_bundle):
        values = {name: spec["default"] for name, spec in FEATURES.items()}
        delta = predict(trained_bundle, values, region="Coastal Delta")
        arid = predict(trained_bundle, values, region="Western Arid")
        assert delta.expected_yield != pytest.approx(arid.expected_yield, abs=1e-6)

    def test_batch_prediction_appends_diagnostic_columns(self, trained_bundle, master_dataset):
        sample = master_dataset[RAW_FEATURES].head(25)
        scored = predict_batch(trained_bundle, sample, region="North Plains", season="Kharif")
        assert len(scored) == 25
        assert {"risk_level", "risk_confidence", "recommended_crop", "expected_yield"} <= set(scored.columns)
        assert scored["risk_level"].isin(RISK_CLASSES).all()
        assert scored["expected_yield"].ge(0).all()

    def test_grid_sweep_returns_a_complete_surface(self, trained_bundle):
        values = {name: spec["default"] for name, spec in FEATURES.items()}
        surface = sweep_parameter_grid(
            trained_bundle, values, "soil_moisture", "air_temperature", grid=8
        )
        assert len(surface) == 64
        assert surface["grid_x"].nunique() == 8
        assert surface["risk_index"].between(0.0, 2.0).all()

    def test_z_score_profile_is_standardised(self, trained_bundle):
        from model import z_score_profile

        profile = z_score_profile(trained_bundle, {name: spec["default"] for name, spec in FEATURES.items()})
        assert len(profile) == len(FEATURE_COLUMNS)
        assert np.isfinite(profile["z_score"]).all()


# ==========================================================================
# Reporting
# ==========================================================================
class TestReporting:
    @pytest.fixture(scope="class")
    @classmethod
    def report_record(cls, trained_bundle):
        return build_record(trained_bundle)

    def test_csv_export_has_one_row_per_run(self, report_record):
        payload = build_csv_report(report_record)
        frame = pd.read_csv(io.BytesIO(payload))
        assert len(frame) == 1
        assert frame.iloc[0]["risk_level"] in RISK_CLASSES

    def test_json_export_is_well_formed(self, report_record):
        import json

        payload = json.loads(build_history_json([report_record]).decode("utf-8"))
        assert payload["record_count"] == 1
        assert payload["records"][0]["recommended_crop"] in CROP_PROFILES

    def test_history_csv_grows_with_the_log(self, report_record):
        frame = pd.read_csv(io.BytesIO(build_history_csv([report_record, report_record])))
        assert len(frame) == 2

    def test_pdf_report_is_generated(self, report_record):
        payload = build_pdf_report(report_record)
        assert payload[:4] == b"%PDF"
        assert len(payload) > 3_000

    def test_pdf_handles_unicode_analyst_notes(self, trained_bundle):
        record = build_record(
            trained_bundle,
            notes="Degraded \u2014 40 mm rain \u00b1 5 mm, re-test in 3 weeks \u2192 nitrogen.",
        )
        assert build_pdf_report(record)[:4] == b"%PDF"

    def test_empty_history_exports_safely(self):
        assert build_history_csv([]) == b""
        assert b"records" in build_history_json([])

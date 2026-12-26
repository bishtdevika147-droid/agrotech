"""Machine learning core: training, benchmarking, evaluation and inference.

Three model heads are trained on the engineered feature block:

* **Risk classifier** -- 3-class diagnostic (``Low`` / ``Moderate`` / ``High``).
* **Crop recommender** -- 10-class classifier over the supported crop catalogue.
* **Yield regressor** -- expected yield in tonnes per hectare.

Every candidate estimator is wrapped in a scikit-learn ``Pipeline`` whose first
step is a ``StandardScaler``, so feature scaling is automatic and part of the
serialised artefact. The best estimator per task is selected by stratified
cross-validated macro-F1 (classification) or R-squared (regression).
"""

from __future__ import annotations

import json
import platform
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from config import (
    CROP_LABEL_COLUMN,
    CROP_YIELD_POTENTIAL,
    CV_FOLDS,
    FEATURES,
    MODEL_BUNDLE_PATH,
    PRIMARY_METRIC,
    RANDOM_SEED,
    RISK_CLASSES,
    RISK_LABEL_COLUMN,
    TEST_SIZE,
    TRAINING_REPORT_PATH,
    YIELD_LABEL_COLUMN,
)
from data_processor import (
    ENGINEERED_FEATURES,
    FEATURE_COLUMNS,
    RAW_FEATURES,
    build_features,
    build_scaler,
)
from utils import get_logger

logger = get_logger(__name__)

try:  # pragma: no cover - optional dependency
    from xgboost import XGBClassifier, XGBRegressor

    XGBOOST_AVAILABLE = True
except Exception:  # pragma: no cover
    XGBClassifier = None  # type: ignore[assignment]
    XGBRegressor = None  # type: ignore[assignment]
    XGBOOST_AVAILABLE = False
    logger.warning("XGBoost unavailable; falling back to scikit-learn ensembles.")

ENGINE_VERSION = "1.0.0"

#: Risk labels are ordinal-encoded before training because XGBoost 3.x rejects
#: string class labels; ``RISK_LABEL_NAMES`` maps the codes back for reporting.
RISK_LABEL_CODES: Dict[str, int] = {label: index for index, label in enumerate(RISK_CLASSES)}
RISK_LABEL_NAMES: Dict[int, str] = {index: label for label, index in RISK_LABEL_CODES.items()}


def encode_risk_labels(labels: Sequence[str]) -> np.ndarray:
    """Map risk class names onto their ordinal codes."""
    return np.array([RISK_LABEL_CODES[str(label)] for label in labels], dtype=int)


def decode_risk_labels(codes: Sequence[int]) -> List[str]:
    """Map ordinal risk codes back onto class names."""
    return [RISK_LABEL_NAMES[int(code)] for code in codes]


# ==========================================================================
# Estimator factories
# ==========================================================================
def _classifier_factories(n_classes: int = 3) -> Dict[str, Any]:
    """Candidate classifiers for a classification head with ``n_classes`` labels.

    Gradient boosting fits one tree per class per round and cannot parallelise
    that loop, so the boosting budget is scaled down for many-class problems to
    keep cross-validation tractable.
    """
    boosting_rounds = max(60, int(150 * 3 / max(n_classes, 3)))
    factories: Dict[str, Any] = {
        "LogisticRegression": lambda: LogisticRegression(
            max_iter=2500, C=1.0, class_weight="balanced", random_state=RANDOM_SEED
        ),
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=320, max_depth=18, min_samples_leaf=2,
            n_jobs=-1, random_state=RANDOM_SEED,
        ),
        "GradientBoosting": lambda: GradientBoostingClassifier(
            n_estimators=boosting_rounds, learning_rate=0.12, max_depth=3, random_state=RANDOM_SEED
        ),
    }
    if XGBOOST_AVAILABLE:
        factories["XGBoost"] = lambda: XGBClassifier(
            n_estimators=420, learning_rate=0.075, max_depth=6, subsample=0.9,
            colsample_bytree=0.9, reg_lambda=1.1, tree_method="hist",
            eval_metric="mlogloss", n_jobs=-1, random_state=RANDOM_SEED,
        )
    return factories


def _regressor_factories() -> Dict[str, Any]:
    factories: Dict[str, Any] = {
        "Ridge": lambda: Ridge(alpha=1.0, random_state=RANDOM_SEED),
        "RandomForest": lambda: RandomForestRegressor(
            n_estimators=340, max_depth=20, min_samples_leaf=2,
            n_jobs=-1, random_state=RANDOM_SEED,
        ),
        "GradientBoosting": lambda: GradientBoostingRegressor(
            n_estimators=180, learning_rate=0.11, max_depth=3, random_state=RANDOM_SEED
        ),
    }
    if XGBOOST_AVAILABLE:
        factories["XGBoost"] = lambda: XGBRegressor(
            n_estimators=450, learning_rate=0.07, max_depth=6, subsample=0.9,
            colsample_bytree=0.9, reg_lambda=1.1, tree_method="hist",
            n_jobs=-1, random_state=RANDOM_SEED,
        )
    return factories


def build_pipeline(estimator) -> Pipeline:
    """Wrap an estimator in the standard scaling + model pipeline."""
    return Pipeline([("scaler", StandardScaler()), ("model", estimator)])


# ==========================================================================
# Evaluation helpers
# ==========================================================================
def evaluate_classifier(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    class_labels: Sequence[str],
    task: str = "risk",
    label_names: Optional[Dict[Any, str]] = None,
) -> Dict[str, Any]:
    """Compute the full metric suite for a fitted classifier.

    ``y_test`` carries whatever encoding the estimator was trained on; the
    optional ``label_names`` mapping converts those codes to human-readable
    labels for the confusion matrix, per-class table and ROC curves.
    """
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    codes = list(model.classes_)
    display = [str(label_names.get(code, code)) if label_names else str(code) for code in codes]
    present = sorted(set(np.unique(y_test)) | set(np.unique(predictions)))

    metrics: Dict[str, Any] = {
        "task": task,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
        "f1_macro": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
        "cohen_kappa": float(cohen_kappa_score(y_test, predictions)),
        "log_loss": float(log_loss(y_test, probabilities, labels=codes)),
        "n_test": int(len(y_test)),
    }
    try:
        if len(present) > 2:
            metrics["roc_auc_ovr"] = float(
                roc_auc_score(y_test, probabilities, multi_class="ovr", average="macro", labels=codes)
            )
        else:
            metrics["roc_auc_ovr"] = float(roc_auc_score(y_test, probabilities[:, 1]))
    except ValueError:
        metrics["roc_auc_ovr"] = float("nan")

    metrics["confusion_matrix"] = confusion_matrix(y_test, predictions, labels=codes).tolist()
    metrics["class_labels"] = display
    report = classification_report(
        y_test, predictions, output_dict=True, zero_division=0, labels=codes
    )
    metrics["per_class"] = {}
    for code, name in zip(codes, display):
        row = report.get(str(code)) or report.get(code)
        if isinstance(row, dict):
            metrics["per_class"][name] = {
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "f1-score": float(row["f1-score"]),
                "support": int(row["support"]),
            }
    metrics["roc_curves"] = _roc_curves(model, X_test, y_test, label_names)
    logger.info(
        "%s classifier | accuracy=%.4f f1_macro=%.4f roc_auc=%.4f",
        task, metrics["accuracy"], metrics["f1_macro"], metrics["roc_auc_ovr"],
    )
    return metrics


def _roc_curves(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    label_names: Optional[Dict[Any, str]] = None,
) -> Dict[str, Any]:
    """One-vs-rest ROC curve coordinates for every class."""
    curves: Dict[str, Any] = {}
    try:
        probabilities = model.predict_proba(X_test)
    except Exception:  # pragma: no cover
        return curves
    for index, code in enumerate(model.classes_):
        name = str(label_names.get(code, code)) if label_names else str(code)
        try:
            fpr, tpr, _ = roc_curve((y_test == code).astype(int), probabilities[:, index])
            step = max(len(fpr) // 200, 1)
            curves[name] = {
                "fpr": [float(v) for v in fpr[::step]],
                "tpr": [float(v) for v in tpr[::step]],
                "auc": float(roc_auc_score((y_test == code).astype(int), probabilities[:, index])),
            }
        except ValueError:
            continue
    return curves


def evaluate_regressor(model: Pipeline, X_test: pd.DataFrame, y_test: np.ndarray) -> Dict[str, Any]:
    """Compute the standard regression metric suite."""
    predictions = model.predict(X_test)
    metrics = {
        "task": "yield",
        "r2": float(r2_score(y_test, predictions)),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "mape": float(np.mean(np.abs((y_test - predictions) / np.clip(np.abs(y_test), 1e-6, None))) * 100),
        "n_test": int(len(y_test)),
    }
    residuals = y_test - predictions
    metrics["residual_std"] = float(residuals.std())
    metrics["prediction_interval"] = float(np.percentile(np.abs(residuals), 90))
    logger.info(
        "yield regressor | r2=%.4f mae=%.4f rmse=%.4f", metrics["r2"], metrics["mae"], metrics["rmse"]
    )
    return metrics


def benchmark_estimators(
    X: pd.DataFrame,
    y: np.ndarray,
    task: str = "classification",
    folds: int = CV_FOLDS,
    n_classes: int = 3,
) -> pd.DataFrame:
    """Cross-validate every candidate estimator and return a comparison table."""
    factories = (
        _classifier_factories(n_classes) if task == "classification" else _regressor_factories()
    )
    scoring = PRIMARY_METRIC if task == "classification" else "r2"
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_SEED) if task == "classification" else folds

    rows = []
    for name, factory in factories.items():
        start = time.perf_counter()
        pipeline = build_pipeline(factory())
        try:
            scores = cross_val_score(pipeline, X, y, cv=splitter, scoring=scoring, n_jobs=-1)
            rows.append({
                "model": name,
                PRIMARY_METRIC if task == "classification" else "r2": float(np.mean(scores)),
                "std": float(np.std(scores)),
                "train_seconds": round(time.perf_counter() - start, 2),
            })
            logger.info("%s | cv(%s)=%.4f (+/- %.4f)", name, scoring, np.mean(scores), np.std(scores))
        except Exception as error:  # pragma: no cover
            logger.warning("Skipping %s: %s", name, error)
    return pd.DataFrame(rows).sort_values(
        PRIMARY_METRIC if task == "classification" else "r2", ascending=False
    ).reset_index(drop=True)


def select_best(comparison: pd.DataFrame, factories: Dict[str, Any]) -> Tuple[str, Pipeline]:
    """Fit the top-ranked estimator on the training split."""
    metric = PRIMARY_METRIC if PRIMARY_METRIC in comparison.columns else "r2"
    best_name = str(comparison.iloc[0]["model"])
    model = build_pipeline(factories[best_name]())
    logger.info("Selected best estimator: %s (%s=%.4f)", best_name, metric, comparison.iloc[0][metric])
    return best_name, model


# ==========================================================================
# Feature importance
# ==========================================================================
def global_feature_importance(
    model: Pipeline, feature_names: Sequence[str], X_sample: pd.DataFrame, y_sample: np.ndarray, top_n: int = 25
) -> pd.DataFrame:
    """Extract native or permutation-based feature importance."""
    estimator = model.named_steps["model"]
    values: Optional[np.ndarray] = None

    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        coefficients = np.atleast_2d(estimator.coef_)
        values = np.abs(coefficients).mean(axis=0)

    if values is None or len(values) != len(feature_names):
        try:
            result = permutation_importance(
                model, X_sample, y_sample, n_repeats=6, random_state=RANDOM_SEED, n_jobs=-1
            )
            values = np.clip(result.importances_mean, 0, None)
        except Exception:  # pragma: no cover
            values = np.zeros(len(feature_names), dtype=float)

    frame = pd.DataFrame({"feature": list(feature_names), "importance": values})
    total = frame["importance"].sum()
    frame["relative"] = frame["importance"] / total if total > 0 else 0.0
    frame["kind"] = ["Engineered" if f in ENGINEERED_FEATURES else "Raw input" for f in frame["feature"]]
    return frame.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)


# ==========================================================================
# Model bundle
# ==========================================================================
@dataclass
class RegionalContext:
    """Region/season aggregates needed to reconstruct external features at inference.

    These are averaged across all crops in a region and season, so they carry
    regional context without revealing which crop the model should recommend.
    """

    region_season: pd.DataFrame

    def extras(self, region: str, season: str, crop: str = "") -> Dict[str, float]:
        """Look up the regional context signals for one diagnostic scenario."""
        row = self.region_season
        match = row[(row["region"] == region) & (row["season"] == season)]
        if match.empty:
            match = row[row["region"] == region]
        base = match.iloc[0].to_dict() if not match.empty else {}
        return {
            "region_season_pest_mean": float(base.get("region_season_pest_mean", 45.0)),
            "region_season_yield_mean": float(base.get("region_season_yield_mean", 5.0)),
            "cloud_cover": float(base.get("cloud_cover", 18.0)),
            "acquisition_count": float(base.get("acquisition_count", 20.0)),
            "recharge_rate": float(base.get("recharge_rate", 95.0)),
        }


@dataclass
class PredictionResult:
    """Output of a single inference call."""

    risk_level: str
    risk_confidence: float
    risk_probabilities: Dict[str, float]
    recommended_crop: str
    crop_confidence: float
    crop_ranking: List[Tuple[str, float]]
    expected_yield: float
    yield_potential: float
    yield_interval: float
    feature_contributions: Dict[str, float]
    model_name: str
    model_version: str
    latency_ms: float

    @property
    def yield_gap(self) -> float:
        """Tonnes/hectare still attainable above the current expectation."""
        return max(self.yield_potential - self.expected_yield, 0.0)


@dataclass
class ModelBundle:
    """Serialised collection of trained models plus everything needed to serve them."""

    risk_model: Pipeline
    crop_model: Pipeline
    yield_model: Pipeline
    crop_encoder: LabelEncoder
    scaler: StandardScaler
    feature_columns: List[str]
    risk_metrics: Dict[str, Any]
    crop_metrics: Dict[str, Any]
    yield_metrics: Dict[str, Any]
    risk_comparison: List[Dict[str, Any]]
    crop_comparison: List[Dict[str, Any]]
    yield_comparison: List[Dict[str, Any]]
    risk_importance: List[Dict[str, Any]]
    crop_importance: List[Dict[str, Any]]
    yield_importance: List[Dict[str, Any]]
    risk_model_name: str
    crop_model_name: str
    yield_model_name: str
    regional_context: RegionalContext
    risk_label_names: Dict[int, str] = field(default_factory=dict)
    training_metadata: Dict[str, Any] = field(default_factory=dict)
    version: str = ENGINE_VERSION
    trained_at: str = ""

    def metadata(self) -> Dict[str, Any]:
        """Human-readable summary for the Model Insights tab."""
        payload = dict(self.training_metadata)
        payload.update({
            "version": self.version,
            "trained_at": self.trained_at,
            "feature_count": len(self.feature_columns),
            "risk_model": self.risk_model_name,
            "crop_model": self.crop_model_name,
            "yield_model": self.yield_model_name,
            "risk_accuracy": round(self.risk_metrics.get("accuracy", float("nan")), 4),
            "risk_f1_macro": round(self.risk_metrics.get("f1_macro", float("nan")), 4),
            "crop_accuracy": round(self.crop_metrics.get("accuracy", float("nan")), 4),
            "crop_f1_macro": round(self.crop_metrics.get("f1_macro", float("nan")), 4),
            "crop_rule_engine_agreement": round(
                self.crop_metrics.get("rule_engine_agreement", float("nan")), 4
            ),
            "yield_r2": round(self.yield_metrics.get("r2", float("nan")), 4),
            "yield_mae_attainment": round(self.yield_metrics.get("mae", float("nan")), 4),
            "xgboost_available": XGBOOST_AVAILABLE,
        })
        return payload


# ==========================================================================
# Training orchestration
# ==========================================================================
def _build_regional_context(master: pd.DataFrame) -> RegionalContext:
    """Precompute the region/season aggregate lookup from the master dataset."""
    aggregations = [
        "region_season_pest_mean",
        "region_season_yield_mean",
        "cloud_cover",
        "acquisition_count",
        "recharge_rate",
    ]
    available = [c for c in aggregations if c in master.columns]
    region_season = (
        master.groupby(["region", "season"], observed=True)[available].mean().reset_index()
        if available else pd.DataFrame(columns=["region", "season", *aggregations])
    )
    return RegionalContext(region_season=region_season)


def train_all_models(
    master: pd.DataFrame,
    test_size: float = TEST_SIZE,
    seed: int = RANDOM_SEED,
    quick: bool = False,
) -> ModelBundle:
    """Train the risk, crop and yield models and return a serialisable bundle."""
    started = time.perf_counter()
    logger.info("Training started on %s rows x %s features", *master.shape)

    X = build_features(master)
    y_risk_raw = master[RISK_LABEL_COLUMN].astype(str).to_numpy()
    y_crop_raw = master[CROP_LABEL_COLUMN].astype(str).to_numpy()
    y_rule = master["rule_top_crop"].astype(str).to_numpy()
    y_yield = master[YIELD_LABEL_COLUMN].astype(float).to_numpy()

    crop_encoder = LabelEncoder().fit(y_crop_raw)

    split = train_test_split(
        X, y_risk_raw, y_crop_raw, y_yield, y_rule,
        test_size=test_size, random_state=seed,
        stratify=y_risk_raw,
    )
    (
        X_train, X_test,
        y_risk_train_raw, y_risk_test_raw,
        y_crop_train_raw, y_crop_test_raw,
        y_yield_train, y_yield_test,
        y_rule_train, y_rule_test,
    ) = split

    # Risk labels are ordinal-encoded so XGBoost accepts them.
    y_risk_train = encode_risk_labels(y_risk_train_raw)
    y_risk_test = encode_risk_labels(y_risk_test_raw)
    y_crop_train = crop_encoder.transform(y_crop_train_raw)
    y_crop_test = crop_encoder.transform(y_crop_test_raw)

    folds = 3 if quick else CV_FOLDS

    # ---- Risk classifier --------------------------------------------------
    risk_comparison = benchmark_estimators(
        X_train, y_risk_train, "classification", folds=folds, n_classes=len(RISK_CLASSES)
    )
    risk_name, risk_model = select_best(risk_comparison, _classifier_factories(len(RISK_CLASSES)))
    risk_model.fit(X_train, y_risk_train)
    risk_metrics = evaluate_classifier(
        risk_model, X_test, y_risk_test, RISK_CLASSES, task="risk", label_names=RISK_LABEL_NAMES
    )
    risk_importance = global_feature_importance(
        risk_model, FEATURE_COLUMNS, X_test, y_risk_test
    )

    # ---- Crop recommender -------------------------------------------------
    crop_comparison = benchmark_estimators(
        X_train, y_crop_train, "classification", folds=folds, n_classes=len(crop_encoder.classes_)
    )
    crop_name, crop_model = select_best(crop_comparison, _classifier_factories(len(crop_encoder.classes_)))
    crop_model.fit(X_train, y_crop_train)
    crop_metrics = evaluate_classifier(
        crop_model, X_test, y_crop_test, list(crop_encoder.classes_), task="crop"
    )
    crop_predictions = crop_encoder.inverse_transform(crop_model.predict(X_test))
    crop_metrics["rule_engine_agreement"] = float((crop_predictions == y_rule_test).mean())
    crop_metrics["label_ceiling"] = float((y_crop_test_raw == y_rule_test).mean())
    crop_importance = global_feature_importance(crop_model, FEATURE_COLUMNS, X_test, y_crop_test)

    # ---- Yield regressor (attainment of the recommended crop's potential) --
    yield_comparison = benchmark_estimators(X_train, y_yield_train, "regression", folds=folds)
    yield_name, yield_model = select_best(yield_comparison, _regressor_factories())
    yield_model.fit(X_train, y_yield_train)
    yield_metrics = evaluate_regressor(yield_model, X_test, y_yield_test)
    yield_importance = global_feature_importance(yield_model, FEATURE_COLUMNS, X_test, y_yield_test)

    scaler = build_scaler("standard").fit(X)

    elapsed = time.perf_counter() - started
    bundle = ModelBundle(
        risk_model=risk_model,
        crop_model=crop_model,
        yield_model=yield_model,
        crop_encoder=crop_encoder,
        scaler=scaler,
        feature_columns=list(FEATURE_COLUMNS),
        risk_metrics=risk_metrics,
        crop_metrics=crop_metrics,
        yield_metrics=yield_metrics,
        risk_comparison=risk_comparison.to_dict(orient="records"),
        crop_comparison=crop_comparison.to_dict(orient="records"),
        yield_comparison=yield_comparison.to_dict(orient="records"),
        risk_importance=risk_importance.to_dict(orient="records"),
        crop_importance=crop_importance.to_dict(orient="records"),
        yield_importance=yield_importance.to_dict(orient="records"),
        risk_model_name=risk_name,
        crop_model_name=crop_name,
        yield_model_name=yield_name,
        regional_context=_build_regional_context(master),
        risk_label_names=dict(RISK_LABEL_NAMES),
        training_metadata={
            "n_samples": int(len(master)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "n_features": len(FEATURE_COLUMNS),
            "raw_feature_count": len(RAW_FEATURES),
            "engineered_feature_count": len(ENGINEERED_FEATURES),
            "cv_folds": folds,
            "test_size": test_size,
            "random_seed": seed,
            "training_seconds": round(elapsed, 2),
            "risk_class_balance": pd.Series(y_risk_raw).value_counts().to_dict(),
            "crop_class_balance": pd.Series(y_crop_raw).value_counts().to_dict(),
            "rule_engine_agreement_test": round(crop_metrics["rule_engine_agreement"], 4),
            "python_version": platform.python_version(),
            "sklearn_version": sklearn.__version__,
            "xgboost_available": XGBOOST_AVAILABLE,
        },
        trained_at=datetime.now().isoformat(timespec="seconds"),
    )
    logger.info("Training finished in %.2fs | risk=%s crop=%s yield=%s", elapsed, risk_name, crop_name, yield_name)
    return bundle


# ==========================================================================
# Persistence
# ==========================================================================
def save_bundle(bundle: ModelBundle, path=MODEL_BUNDLE_PATH, report_path=TRAINING_REPORT_PATH) -> None:
    """Persist the bundle with joblib and write a companion JSON report."""
    joblib.dump(bundle, path, compress=3)
    payload = {
        "metadata": bundle.metadata(),
        "risk_metrics": {k: v for k, v in bundle.risk_metrics.items() if k != "roc_curves"},
        "crop_metrics": {k: v for k, v in bundle.crop_metrics.items() if k != "roc_curves"},
        "yield_metrics": bundle.yield_metrics,
        "risk_comparison": bundle.risk_comparison,
        "crop_comparison": bundle.crop_comparison,
        "yield_comparison": bundle.yield_comparison,
        "top_features": bundle.risk_importance[:10],
    }
    report_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    logger.info("Saved model bundle -> %s", path)


def load_bundle(path=MODEL_BUNDLE_PATH) -> Optional[ModelBundle]:
    """Load a previously persisted bundle, or ``None`` when absent."""
    if not path.exists():
        return None
    bundle = joblib.load(path)
    logger.info("Loaded model bundle from %s (trained %s)", path, bundle.trained_at)
    return bundle


def bundle_exists(path=MODEL_BUNDLE_PATH) -> bool:
    """Whether a trained bundle is present on disk."""
    return path.exists()


# ==========================================================================
# Inference
# ==========================================================================
def build_inference_frame(
    bundle: ModelBundle,
    values: Dict[str, float],
    region: str = "North Plains",
    season: str = "Kharif",
) -> pd.DataFrame:
    """Assemble a one-row engineered feature frame from a raw 10-parameter input."""
    row: Dict[str, Any] = {feature: float(values[feature]) for feature in RAW_FEATURES}
    row.update(bundle.regional_context.extras(region, season))
    return build_features(pd.DataFrame([row]))


def build_inference_frame_batch(
    bundle: ModelBundle,
    frame: pd.DataFrame,
    region: str = "North Plains",
    season: str = "Kharif",
) -> pd.DataFrame:
    """Assemble a multi-row engineered feature frame with one region's context."""
    work = frame.copy()
    for key, value in bundle.regional_context.extras(region, season).items():
        work[key] = value
    return build_features(work)


def expected_yield_from_attainment(attainment: float, crop: str) -> Tuple[float, float]:
    """Convert a predicted yield attainment into tonnes/hectare and its ceiling."""
    potential = float(CROP_YIELD_POTENTIAL.get(crop, 4.0))
    return max(attainment, 0.0) * potential, potential


def predict(
    bundle: ModelBundle,
    values: Dict[str, float],
    region: str = "North Plains",
    season: str = "Kharif",
) -> PredictionResult:
    """Run the full diagnostic inference for one field profile."""
    started = time.perf_counter()
    frame = build_inference_frame(bundle, values, region, season)

    risk_probabilities = bundle.risk_model.predict_proba(frame)[0]
    names = bundle.risk_label_names or RISK_LABEL_NAMES
    probability_map = {
        str(names.get(code, code)): float(p)
        for code, p in zip(bundle.risk_model.classes_, risk_probabilities)
    }
    for label in RISK_CLASSES:
        probability_map.setdefault(label, 0.0)
    risk_level = max(probability_map, key=probability_map.get)

    crop_probabilities = bundle.crop_model.predict_proba(frame)[0]
    crop_labels = bundle.crop_encoder.inverse_transform(bundle.crop_model.classes_)
    ranked = sorted(
        zip(crop_labels, crop_probabilities), key=lambda item: item[1], reverse=True
    )
    recommended_crop = str(ranked[0][0])

    attainment = float(bundle.yield_model.predict(frame)[0])
    expected_yield, potential = expected_yield_from_attainment(attainment, recommended_crop)

    scaled = bundle.scaler.transform(frame[bundle.feature_columns])[0]
    contributions = {
        column: float(value) for column, value in zip(bundle.feature_columns, scaled)
    }

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return PredictionResult(
        risk_level=risk_level,
        risk_confidence=float(probability_map[risk_level]),
        risk_probabilities=probability_map,
        recommended_crop=recommended_crop,
        crop_confidence=float(ranked[0][1]),
        crop_ranking=[(str(c), float(p)) for c, p in ranked[:5]],
        expected_yield=expected_yield,
        yield_potential=potential,
        yield_interval=float(bundle.yield_metrics.get("prediction_interval", 0.0)) * potential,
        feature_contributions=contributions,
        model_name=f"{bundle.risk_model_name} / {bundle.crop_model_name} / {bundle.yield_model_name}",
        model_version=bundle.version,
        latency_ms=round(elapsed_ms, 2),
    )


def predict_batch(
    bundle: ModelBundle,
    frame: pd.DataFrame,
    region: str = "North Plains",
    season: str = "Kharif",
) -> pd.DataFrame:
    """Vectorised scoring for a batch of raw parameter rows.

    Returns the input frame with the diagnostic columns appended, and is the
    workhorse behind the simulation studio's grid sweeps and Monte Carlo runs.
    """
    features = build_inference_frame_batch(bundle, frame, region, season)
    names = bundle.risk_label_names or RISK_LABEL_NAMES
    codes = list(bundle.risk_model.classes_)
    labels = [str(names.get(code, code)) for code in codes]

    risk_probabilities = bundle.risk_model.predict_proba(features)
    output = pd.DataFrame(index=range(len(frame)))
    output["risk_level"] = [labels[i] for i in risk_probabilities.argmax(axis=1)]
    output["risk_confidence"] = risk_probabilities.max(axis=1)
    for position, label in enumerate(labels):
        output[f"p_{label}"] = risk_probabilities[:, position]
    output["risk_index"] = risk_probabilities @ np.array([float(code) for code in codes])

    crop_probabilities = bundle.crop_model.predict_proba(features)
    crop_labels = bundle.crop_encoder.inverse_transform(bundle.crop_model.classes_)
    output["recommended_crop"] = [str(crop_labels[i]) for i in crop_probabilities.argmax(axis=1)]
    output["crop_confidence"] = crop_probabilities.max(axis=1)

    attainment = bundle.yield_model.predict(features)
    output["yield_attainment"] = attainment
    output["expected_yield"] = attainment * np.array(
        [CROP_YIELD_POTENTIAL.get(crop, 4.0) for crop in output["recommended_crop"]]
    )
    return pd.concat([frame.reset_index(drop=True), output.reset_index(drop=True)], axis=1)


def sweep_parameter_grid(
    bundle: ModelBundle,
    base_values: Dict[str, float],
    x_feature: str,
    y_feature: str,
    grid: int = 18,
    region: str = "North Plains",
    season: str = "Kharif",
) -> pd.DataFrame:
    """Score a two-parameter response surface around a base field profile."""
    x_spec, y_spec = FEATURES[x_feature], FEATURES[y_feature]
    x_values = np.linspace(x_spec["minimum"], x_spec["maximum"], grid)
    y_values = np.linspace(y_spec["minimum"], y_spec["maximum"], grid)

    records = []
    for y_value in y_values:
        for x_value in x_values:
            row = {feature: float(base_values[feature]) for feature in RAW_FEATURES}
            row[x_feature] = float(x_value)
            row[y_feature] = float(y_value)
            row["grid_x"] = float(x_value)
            row["grid_y"] = float(y_value)
            records.append(row)

    scored = predict_batch(bundle, pd.DataFrame(records), region=region, season=season)
    return scored[["grid_x", "grid_y", "risk_index", "risk_level", "expected_yield",
                   "yield_attainment", "recommended_crop", "crop_confidence"]]


def feature_importance_frame(bundle: ModelBundle, head: str = "risk") -> pd.DataFrame:
    """Return one head's importance table as a dataframe."""
    mapping = {
        "risk": bundle.risk_importance,
        "crop": bundle.crop_importance,
        "yield": bundle.yield_importance,
    }
    return pd.DataFrame(mapping.get(head, bundle.risk_importance))


def comparison_frame(bundle: ModelBundle, head: str = "risk") -> pd.DataFrame:
    """Return one head's cross-validated algorithm benchmark as a dataframe."""
    mapping = {
        "risk": bundle.risk_comparison,
        "crop": bundle.crop_comparison,
        "yield": bundle.yield_comparison,
    }
    return pd.DataFrame(mapping.get(head, bundle.risk_comparison))


def z_score_profile(bundle: ModelBundle, values: Dict[str, float]) -> pd.DataFrame:
    """Standardised deviation of a profile from the training population."""
    frame = build_inference_frame(bundle, values)
    scaled = bundle.scaler.transform(frame[bundle.feature_columns])[0]
    return pd.DataFrame({
        "feature": bundle.feature_columns,
        "z_score": scaled,
        "direction": np.where(scaled > 0, "above mean", "below mean"),
    })


def confusion_frame(bundle: ModelBundle, head: str = "risk") -> Tuple[np.ndarray, List[str]]:
    """Confusion matrix and labels for a classification head."""
    metrics = bundle.risk_metrics if head == "risk" else bundle.crop_metrics
    return np.array(metrics["confusion_matrix"]), list(metrics["class_labels"])


def roc_curves(bundle: ModelBundle, head: str = "risk") -> Dict[str, Any]:
    """Stored one-vs-rest ROC coordinates for a classification head."""
    metrics = bundle.risk_metrics if head == "risk" else bundle.crop_metrics
    return metrics.get("roc_curves", {})


__all__ = [
    "ModelBundle",
    "PredictionResult",
    "RegionalContext",
    "train_all_models",
    "save_bundle",
    "load_bundle",
    "bundle_exists",
    "predict",
    "predict_batch",
    "sweep_parameter_grid",
    "build_inference_frame",
    "build_inference_frame_batch",
    "expected_yield_from_attainment",
    "global_feature_importance",
    "feature_importance_frame",
    "comparison_frame",
    "z_score_profile",
    "confusion_frame",
    "roc_curves",
    "benchmark_estimators",
    "build_pipeline",
    "encode_risk_labels",
    "decode_risk_labels",
    "RISK_LABEL_NAMES",
    "XGBOOST_AVAILABLE",
    "ENGINE_VERSION",
]

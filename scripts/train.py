"""Command-line entry point for the full build: data pipeline + model training.

Usage
-----
    python -m scripts.train                 # build data if needed, then train
    python -m scripts.train --rebuild-data  # regenerate raw sources and master table
    python -m scripts.train --quick         # 3-fold CV for a fast smoke run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

if __package__ in {None, ""}:  # allow `python scripts/train.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import MASTER_DATASET_PATH, MODEL_BUNDLE_PATH, RAW_DATA_DIR
from data_loader import ensure_raw_datasets
from data_processor import build_master_dataset, load_master_dataset
from model import save_bundle, train_all_models
from utils import get_logger

logger = get_logger("agrotech.train")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the multi-source master dataset and train the diagnostic models."
    )
    parser.add_argument("--rebuild-data", action="store_true", help="Regenerate raw CSVs and the master dataset.")
    parser.add_argument("--rebuild-raw", action="store_true", help="Regenerate only the raw synthetic CSVs.")
    parser.add_argument("--quick", action="store_true", help="Use 3-fold cross-validation instead of 5.")
    parser.add_argument("--imputation", choices=["group_median", "knn", "iterative", "none"], default="group_median")
    parser.add_argument("--outliers", choices=["winsorize", "clip_range", "none"], default="winsorize")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.perf_counter()

    if args.rebuild_raw or args.rebuild_data:
        ensure_raw_datasets(RAW_DATA_DIR, overwrite=True)
        logger.info("Regenerated raw synthetic datasets.")

    if args.rebuild_data or not MASTER_DATASET_PATH.exists():
        logger.info("Building master dataset from six sources...")
        master, report = build_master_dataset(
            imputation=args.imputation,
            outlier_strategy=args.outliers,
            save=True,
            seed=args.seed,
        )
        if report:
            logger.info("Pipeline summary: %s", json.dumps(report.to_dict(), indent=2, default=str))
    else:
        master, _ = load_master_dataset()

    logger.info("Training models on %s rows...", len(master))
    bundle = train_all_models(master, seed=args.seed, quick=args.quick)
    save_bundle(bundle)

    print("\n" + "=" * 78)
    print("  TRAINING COMPLETE")
    print("=" * 78)
    print(f"  Master dataset      : {len(master):,} rows x {master.shape[1]} columns")
    print(f"  Model features      : {len(bundle.feature_columns)} "
          f"({len(bundle.feature_columns) - 10} engineered + 10 raw agronomic inputs)")
    print(f"  Risk classifier     : {bundle.risk_model_name:<18} accuracy={bundle.risk_metrics['accuracy']:.4f}  "
          f"f1_macro={bundle.risk_metrics['f1_macro']:.4f}  roc_auc={bundle.risk_metrics['roc_auc_ovr']:.4f}")
    print(f"  Crop recommender    : {bundle.crop_model_name:<18} accuracy={bundle.crop_metrics['accuracy']:.4f}  "
          f"f1_macro={bundle.crop_metrics['f1_macro']:.4f}  "
          f"(rule-engine ceiling={bundle.crop_metrics['label_ceiling']:.4f})")
    print(f"  Yield regressor     : {bundle.yield_model_name:<18} r2={bundle.yield_metrics['r2']:.4f}  "
          f"mae={bundle.yield_metrics['mae']:.4f} attainment  rmse={bundle.yield_metrics['rmse']:.4f}")
    print(f"  Artefact            : {MODEL_BUNDLE_PATH}")
    print(f"  Total time          : {time.perf_counter() - started:.2f}s")
    print("=" * 78 + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

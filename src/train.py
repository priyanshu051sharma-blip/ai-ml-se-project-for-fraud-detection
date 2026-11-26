"""Train, validate, and persist the primary fraud classifier."""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timezone
from math import ceil, sqrt
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as parquet
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from src.data_analysis import validate_target
from src.evaluate import (
    calculate_metrics,
    select_f1_threshold,
    select_precision_threshold,
)
from src.preprocessing import FeatureEngineer, make_dense_preprocessor, make_preprocessor

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "raw" / "fraud_sample.parquet"
DEFAULT_MODEL = ROOT / "models" / "fraud_pipeline.joblib"
DEFAULT_REPORT = ROOT / "reports" / "model_evaluation.json"
PUBLISHER_STATED_DATASET_ROWS = 21_000_000
LOGGER = logging.getLogger(__name__)


def logistic_class_weight_options(
    labels: pd.Series,
) -> list[tuple[str, dict[int, float] | None]]:
    """Compare natural prevalence, moderate weighting, and balanced weighting."""
    fraud_count = int((labels == 1).sum())
    non_fraud_count = int((labels == 0).sum())
    if fraud_count == 0 or non_fraud_count == 0:
        raise ValueError("Class-weight comparison requires examples of both classes.")
    imbalance_ratio = non_fraud_count / fraud_count
    return [
        ("unweighted baseline", None),
        ("sqrt inverse-frequency weighting", {0: 1.0, 1: sqrt(imbalance_ratio)}),
        ("balanced inverse-frequency weighting", {0: 1.0, 1: imbalance_ratio}),
    ]


def augment_minority_training_data(
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    maximum_negative_to_positive_ratio: int = 20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series, int]:
    """Add lightly perturbed copies of training fraud rows only."""
    if maximum_negative_to_positive_ratio < 1:
        raise ValueError("maximum_negative_to_positive_ratio must be at least 1.")
    if not features.index.equals(labels.index):
        raise ValueError("Training features and labels must have aligned indexes.")
    fraud_indices = labels.index[labels == 1].to_numpy()
    non_fraud_count = int((labels == 0).sum())
    if not len(fraud_indices) or not non_fraud_count:
        raise ValueError("Training augmentation requires examples of both classes.")

    target_fraud_count = int(
        ceil(non_fraud_count / maximum_negative_to_positive_ratio)
    )
    generated_count = max(0, target_fraud_count - len(fraud_indices))
    if not generated_count:
        return features.copy(), labels.copy(), 0

    rng = np.random.default_rng(random_state)
    selected_indices = rng.choice(fraud_indices, size=generated_count, replace=True)
    augmented = features.loc[selected_indices].copy().reset_index(drop=True)
    for column in ("amount", "oldbalanceOrg", "oldbalanceDest"):
        values = pd.to_numeric(augmented[column], errors="coerce").to_numpy(dtype=float)
        noise = rng.normal(loc=0.0, scale=0.02, size=len(values))
        augmented[column] = np.maximum(0.0, values * np.exp(noise))

    augmented_labels = pd.Series(1, index=augmented.index, name=labels.name)
    combined_features = pd.concat([features.reset_index(drop=True), augmented], ignore_index=True)
    combined_labels = pd.concat(
        [labels.reset_index(drop=True), augmented_labels],
        ignore_index=True,
    )
    return combined_features, combined_labels, generated_count


def chronological_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    """Split by unique step into 70/15/15 chronological partitions."""
    steps = pd.to_numeric(frame["step"], errors="coerce")
    if steps.isna().any() or steps.nunique() < 3:
        raise ValueError("Chronological split requires at least three valid step values.")
    cut_train, cut_validation = steps.quantile([0.70, 0.85]).tolist()
    train = frame.loc[steps <= cut_train].copy()
    validation = frame.loc[(steps > cut_train) & (steps <= cut_validation)].copy()
    test = frame.loc[steps > cut_validation].copy()
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("Chronological split produced an empty partition.")
    return train, validation, test


def _read_sample_manifest(data_path: Path, row_count: int) -> dict:
    manifest_path = Path(f"{data_path}.manifest.json")
    if not manifest_path.exists():
        return {}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read dataset sample manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"Dataset sample manifest must contain a JSON object: {manifest_path}")
    if manifest.get("rows_saved") != row_count:
        raise ValueError(
            f"Dataset sample manifest row count does not match {data_path}; "
            "re-import the dataset or remove the stale manifest."
        )
    return manifest


def train_model(
    data_path: Path = DEFAULT_DATA,
    model_path: Path = DEFAULT_MODEL,
    report_path: Path = DEFAULT_REPORT,
) -> dict:
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset sample not found: {data_path}")
    feature_columns = [
        "step",
        "type",
        "amount",
        "oldbalanceOrg",
        "oldbalanceDest",
    ]
    required_columns = [*feature_columns, "isFraud"]
    available_columns = set(parquet.read_schema(data_path).names)
    missing_columns = sorted(set(required_columns) - available_columns)
    if missing_columns:
        raise ValueError(f"Training dataset is missing required columns: {missing_columns}")
    frame = pd.read_parquet(data_path, columns=required_columns)
    sample_manifest = _read_sample_manifest(data_path, len(frame))
    target = validate_target(frame)
    frame["isFraud"] = target
    train, validation, test = chronological_split(frame)
    y_train = train["isFraud"]
    y_validation = validation["isFraud"]
    y_test = test["isFraud"]
    if y_train.nunique() != 2 or y_validation.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError(
            "Each chronological partition must contain both fraud classes. "
            "Use a larger sample or inspect the time distribution; random splitting "
            "is intentionally not used as a fallback."
        )

    X_train = train[feature_columns]
    X_validation = validation[feature_columns]
    X_test = test[feature_columns]
    preprocessor = make_preprocessor()
    logistic_pipeline = Pipeline(
        steps=[
            ("features", FeatureEngineer()),
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    solver="liblinear",
                    random_state=42,
                ),
            ),
        ]
    )

    LOGGER.info(
        "Training chronologically: train=%d (%d fraud), validation=%d (%d fraud), "
        "test=%d (%d fraud)",
        len(train),
        int(y_train.sum()),
        len(validation),
        int(y_validation.sum()),
        len(test),
        int(y_test.sum()),
    )
    candidates: list[
        tuple[
            str,
            str,
            Pipeline,
            pd.DataFrame,
            pd.Series,
            dict[str, int | str] | None,
        ]
    ] = [
        (
            f"LogisticRegression ({weight_name})",
            weight_name,
            clone(logistic_pipeline).set_params(classifier__class_weight=class_weight),
            X_train,
            y_train,
            None,
        )
        for weight_name, class_weight in logistic_class_weight_options(y_train)
    ]
    for ratio in (20, 10):
        augmented_features, augmented_labels, generated_count = (
            augment_minority_training_data(
                X_train,
                y_train,
                maximum_negative_to_positive_ratio=ratio,
                random_state=42,
            )
        )
        candidates.append(
            (
                f"LogisticRegression (train-only jittered fraud augmentation 1:{ratio})",
                f"no class weights; train-only jittered fraud augmentation to 1:{ratio}",
                clone(logistic_pipeline),
                augmented_features,
                augmented_labels,
                {
                    "maximum_negative_to_positive_ratio": ratio,
                    "generated_fraud_rows": generated_count,
                    "seed": 42,
                    "method": (
                        "2% multiplicative log-normal jitter on nonnegative "
                        "amount and pre-transaction balances, applied only to "
                        "training fraud rows"
                    ),
                },
            )
        )
    try:
        from xgboost import XGBClassifier
    except ImportError:
        LOGGER.warning("XGBoost is unavailable; training the logistic-regression baseline only.")
    else:
        xgb_pipeline = Pipeline(
            steps=[
                ("features", FeatureEngineer()),
                ("preprocessor", clone(preprocessor)),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=300,
                        max_depth=6,
                        learning_rate=0.03,
                        min_child_weight=20,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        reg_alpha=0.1,
                        reg_lambda=5,
                        scale_pos_weight=float((y_train == 0).sum() / (y_train == 1).sum()),
                        eval_metric="aucpr",
                        n_jobs=4,
                        random_state=42,
                    ),
                ),
            ]
        )
        candidates.append(
            (
                "XGBoost",
                "balanced inverse-frequency weighting",
                xgb_pipeline,
                X_train,
                y_train,
                None,
            )
        )

    hist_pipeline = Pipeline(
        steps=[
            ("features", FeatureEngineer()),
            ("preprocessor", make_dense_preprocessor()),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    max_iter=150,
                    learning_rate=0.08,
                    max_leaf_nodes=15,
                    min_samples_leaf=50,
                    l2_regularization=5.0,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    candidates.append(
        (
            "HistGradientBoosting",
            "balanced inverse-frequency weighting",
            hist_pipeline,
            X_train,
            y_train,
            None,
        )
    )

    validation_results: list[
        tuple[float, str, str, Pipeline, object, dict[str, int | str] | None]
    ] = []
    validation_summary: list[dict[str, float | str]] = []
    for (
        candidate_name,
        imbalance_strategy,
        candidate_pipeline,
        candidate_train_features,
        candidate_train_labels,
        augmentation,
    ) in candidates:
        candidate_pipeline.fit(candidate_train_features, candidate_train_labels)
        candidate_probabilities = candidate_pipeline.predict_proba(X_validation)[:, 1]
        candidate_pr_auc = float(average_precision_score(y_validation, candidate_probabilities))
        LOGGER.info("%s validation PR-AUC: %.6f", candidate_name, candidate_pr_auc)
        validation_summary.append(
            {
                "model_type": candidate_name,
                "validation_pr_auc": candidate_pr_auc,
                "imbalance_strategy": imbalance_strategy,
                "training_augmentation": augmentation,
            }
        )
        validation_results.append(
            (
                candidate_pr_auc,
                candidate_name,
                imbalance_strategy,
                candidate_pipeline,
                candidate_probabilities,
                augmentation,
            )
        )
    (
        validation_pr_auc,
        model_type,
        imbalance_strategy,
        pipeline,
        validation_probabilities,
        training_augmentation,
    ) = max(
        validation_results, key=lambda result: result[0]
    )
    f1_threshold, validation_f1 = select_f1_threshold(
        y_validation, validation_probabilities
    )
    threshold, validation_precision, validation_precision_recall = (
        select_precision_threshold(
            y_validation,
            validation_probabilities,
            minimum_recall=0.02,
        )
    )
    test_probabilities = pipeline.predict_proba(X_test)[:, 1]
    metrics = calculate_metrics(y_test, test_probabilities, threshold)
    explanation_reference = {
        column: (
            str(X_train[column].mode(dropna=True).iloc[0])
            if column == "type"
            else float(pd.to_numeric(X_train[column], errors="coerce").median())
        )
        for column in feature_columns
    }
    feature_importance = None
    if model_type == "HistGradientBoosting":
        permutation = permutation_importance(
            pipeline,
            X_validation,
            y_validation,
            scoring="average_precision",
            n_repeats=3,
            random_state=42,
            n_jobs=1,
        )
        feature_importance = {
            "method": "Validation permutation importance (PR-AUC decrease)",
            "features": [
                {
                    "feature": column,
                    "importance": float(value),
                }
                for column, value in sorted(
                    zip(feature_columns, permutation.importances_mean),
                    key=lambda item: item[1],
                    reverse=True,
                )
            ],
        }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    model_version = datetime.now(timezone.utc).strftime("fraud-%Y%m%dT%H%M%SZ")
    metadata = {
        "model_version": model_version,
        "model_type": model_type,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(data_path.name),
        "dataset_rows": int(len(frame)),
        "dataset_fraud_count": int(target.sum()),
        "sampling_strategy": sample_manifest.get(
            "sampling_strategy", "Not recorded for this dataset sample."
        ),
        "source_shard_count": sample_manifest.get("source_shard_count"),
        "sample_manifest": (
            f"{data_path.name}.manifest.json" if sample_manifest else None
        ),
        "publisher_stated_full_dataset_rows": PUBLISHER_STATED_DATASET_ROWS,
        "dataset_sample_fraction_percent": float(
            len(frame) / PUBLISHER_STATED_DATASET_ROWS * 100
        ),
        "dataset_characterization": (
            "Publisher describes this as a fully synthetic dataset. "
            "This evaluation is not validation on real financial transactions."
        ),
        "split_strategy": "chronological by step: 70% train, 15% validation, 15% test",
        "partition_rows": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "partition_fraud_counts": {
            "train": int(y_train.sum()),
            "validation": int(y_validation.sum()),
            "test": int(y_test.sum()),
        },
        "class_distribution": {
            name: {
                "fraud": int(labels.sum()),
                "non_fraud": int(len(labels) - labels.sum()),
                "fraud_percent": float(labels.mean() * 100),
            }
            for name, labels in (
                ("train", y_train),
                ("validation", y_validation),
                ("test", y_test),
            )
        },
        "features": feature_columns,
        "explanation_reference": explanation_reference,
        "candidate_validation_results": validation_summary,
        "feature_importance": feature_importance,
        "excluded_columns": [
            "nameOrig",
            "nameDest",
            "newbalanceOrg",
            "newbalanceDest",
            "isFlaggedFraud",
        ],
        "feature_policy": (
            "Account IDs are excluded; isFlaggedFraud and post-transaction balances "
            "are excluded to reduce leakage. Derived features use pre-transaction balances."
        ),
        "imbalance_strategy": imbalance_strategy,
        "training_augmentation": training_augmentation or {
            "method": "none; class weighting only",
            "generated_fraud_rows": 0,
            "seed": None,
        },
        "imbalance_strategy_selection": (
            "Selected among unweighted, square-root and balanced inverse-frequency "
            "Logistic Regression, two training-only jittered fraud augmentation "
            "ratios, and tuned class-weighted gradient-boosted models using "
            "validation PR-AUC. Validation and test rows were not augmented."
        ),
        "threshold_selection": {
            "metric": "precision with validation recall floor >= 2%",
            "validation_f1": validation_f1,
            "validation_threshold": threshold,
            "f1_threshold": f1_threshold,
            "validation_precision": validation_precision,
            "validation_precision_recall": validation_precision_recall,
            "selected_model_validation_pr_auc": validation_pr_auc,
            "selection_rule": (
                "Highest validation PR-AUC among Logistic Regression class-weight "
                "and training-augmentation variants, XGBoost, and HistGradientBoosting"
            ),
        },
        "test_metrics": metrics,
        "sample_size_warning": (
            f"Trained on {len(frame):,} of the publisher-stated "
            f"{PUBLISHER_STATED_DATASET_ROWS:,} synthetic rows; test contains "
            f"{int(y_test.sum()):,} fraud examples. Results are not validation on "
            "real financial transactions and may not generalize."
        ),
    }
    temporary_model_path = model_path.with_name(
        f".{model_path.name}.{model_version}.tmp"
    )
    temporary_report_path = report_path.with_name(
        f".{report_path.name}.{model_version}.tmp"
    )
    try:
        joblib.dump({"pipeline": pipeline, "metadata": metadata}, temporary_model_path)
        os.replace(temporary_model_path, model_path)
        temporary_report_path.write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        os.replace(temporary_report_path, report_path)
    finally:
        temporary_model_path.unlink(missing_ok=True)
        temporary_report_path.unlink(missing_ok=True)
    LOGGER.info("Saved model to %s", model_path)
    LOGGER.info("Saved evaluation report to %s", report_path)
    print(json.dumps(metadata, indent=2))
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the fraud-detection model.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train_model(args.data, args.model, args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

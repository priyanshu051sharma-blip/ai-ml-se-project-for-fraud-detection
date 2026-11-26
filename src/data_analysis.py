"""Generate descriptive and data-quality reports for the fraud sample."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_loader import DEFAULT_OUTPUT, PROJECT_ROOT

DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports"
LOGGER = logging.getLogger(__name__)


class DatasetAnalysisError(ValueError):
    """Raised when the input sample cannot support the requested analysis."""


def validate_target(frame: pd.DataFrame) -> pd.Series:
    if frame.empty:
        raise DatasetAnalysisError("The dataset is empty; no analysis was performed.")
    if "isFraud" not in frame.columns:
        raise DatasetAnalysisError(
            "Required target column 'isFraud' is missing; check the dataset schema."
        )
    target = frame["isFraud"]
    if target.isna().any():
        raise DatasetAnalysisError(
            "Target column 'isFraud' contains missing values; resolve the schema "
            "or data issue before analysis."
        )
    if not pd.api.types.is_numeric_dtype(target.dtype) and not pd.api.types.is_bool_dtype(target.dtype):
        raise DatasetAnalysisError(
            "Target column 'isFraud' must contain numeric 0/1 or boolean values."
        )
    values = set(target.unique().tolist())
    if not values.issubset({0, 1, False, True}):
        raise DatasetAnalysisError(
            f"Target column 'isFraud' must be binary 0/1; found values {sorted(values, key=str)}."
        )
    return target.astype("int64")


def _write_report(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    LOGGER.info("Wrote %s", path)


def analyze_frame(frame: pd.DataFrame, report_dir: Path) -> dict[str, Any]:
    target = validate_target(frame)
    report_dir.mkdir(parents=True, exist_ok=True)

    missing = pd.DataFrame(
        {
            "column": frame.columns,
            "missing_count": [int(frame[column].isna().sum()) for column in frame.columns],
        }
    )
    missing["missing_percent"] = missing["missing_count"] / len(frame) * 100
    duplicate_count = int(frame.duplicated().sum())

    class_counts = target.value_counts().reindex([0, 1], fill_value=0)
    class_report = pd.DataFrame(
        {
            "class_value": [0, 1],
            "class_label": ["not_fraud", "fraud"],
            "count": [int(class_counts[0]), int(class_counts[1])],
            "percent": [float(class_counts[0] / len(frame) * 100), float(class_counts[1] / len(frame) * 100)],
        }
    )

    type_report = (
        frame["type"].value_counts(dropna=False)
        .rename_axis("transaction_type")
        .reset_index(name="count")
        if "type" in frame.columns
        else pd.DataFrame(columns=["transaction_type", "count"])
    )
    if not type_report.empty:
        type_report["percent"] = type_report["count"] / len(frame) * 100

    numeric_columns = frame.select_dtypes(include=[np.number]).columns
    numeric_report = (
        frame[numeric_columns].describe().transpose().reset_index(names="column")
        if len(numeric_columns)
        else pd.DataFrame(columns=["column"])
    )

    quality_rows: list[dict[str, Any]] = []
    for column in frame.columns:
        normalized = column.lower()
        if normalized == "isflaggedfraud":
            quality_rows.append(
                {
                    "category": "potential_target_leakage",
                    "column": column,
                    "finding": "Exclude from the primary model: it is a fraud flag that may encode a rule or information closely tied to the target; verify its provenance.",
                    "count": "",
                }
            )
        elif normalized in {"nameorig", "namedest"}:
            quality_rows.append(
                {
                    "category": "feature_handling",
                    "column": column,
                    "finding": "Account identifier; do not treat as an ordinary numerical quantity.",
                    "count": "",
                }
            )
        if pd.api.types.is_numeric_dtype(frame[column].dtype):
            if normalized == "amount" or "balance" in normalized or normalized == "step":
                invalid_count = int((frame[column] < 0).sum())
                if invalid_count:
                    quality_rows.append(
                        {
                            "category": "potential_invalid_values",
                            "column": column,
                            "finding": "Negative value observed; confirm whether it is valid for this field.",
                            "count": invalid_count,
                        }
                    )
    quality_report = pd.DataFrame(
        quality_rows, columns=["category", "column", "finding", "count"]
    )

    summary_rows = [
        {"metric": "rows", "value": len(frame)},
        {"metric": "columns", "value": len(frame.columns)},
        {"metric": "column_names", "value": json.dumps(list(frame.columns))},
        {
            "metric": "column_data_types",
            "value": json.dumps({name: str(dtype) for name, dtype in frame.dtypes.items()}),
        },
        {"metric": "duplicate_rows", "value": duplicate_count},
        {"metric": "fraud_count", "value": int(class_counts[1])},
        {"metric": "non_fraud_count", "value": int(class_counts[0])},
        {"metric": "fraud_percent", "value": float(class_counts[1] / len(frame) * 100)},
        {
            "metric": "transaction_type_distribution",
            "value": json.dumps(
                {str(row.transaction_type): int(row.count) for row in type_report.itertuples()}
            ),
        },
    ]
    summary_report = pd.DataFrame(summary_rows)

    _write_report(summary_report, report_dir / "dataset_summary.csv")
    _write_report(missing, report_dir / "missing_values.csv")
    _write_report(class_report, report_dir / "class_distribution.csv")
    _write_report(type_report, report_dir / "transaction_type_distribution.csv")
    _write_report(numeric_report, report_dir / "numerical_statistics.csv")
    _write_report(quality_report, report_dir / "data_quality_report.csv")

    print(f"Dataset dimensions: {len(frame):,} rows x {len(frame.columns):,} columns")
    print(f"Columns: {list(frame.columns)}")
    print(f"Duplicate rows: {duplicate_count:,}")
    print(f"Fraud percentage: {class_counts[1] / len(frame) * 100:.4f}%")
    print(f"Reports saved to: {report_dir}")
    return {
        "summary": summary_report,
        "missing_values": missing,
        "class_distribution": class_report,
        "transaction_type_distribution": type_report,
        "numerical_statistics": numeric_report,
        "data_quality": quality_report,
    }


def analyze_file(input_path: Path, report_dir: Path = DEFAULT_REPORT_DIR) -> dict[str, Any]:
    if not input_path.exists():
        raise FileNotFoundError(
            f"Sample file not found: {input_path}. Run `python -m src.data_loader` first."
        )
    try:
        frame = pd.read_parquet(input_path)
    except ImportError as exc:
        raise DatasetAnalysisError(
            "Reading Parquet requires pyarrow or fastparquet; install project "
            "dependencies with `python -m pip install -r requirements.txt`."
        ) from exc
    return analyze_frame(frame, report_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze the saved fraud sample.")
    parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORT_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        analyze_file(args.input, args.reports)
    except (DatasetAnalysisError, OSError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

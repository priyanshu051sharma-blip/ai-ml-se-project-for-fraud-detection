from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data_analysis import DatasetAnalysisError, analyze_frame, validate_target
from src.evaluate import (
    calculate_metrics,
    select_balanced_accuracy_threshold,
    select_f1_threshold,
    select_precision_threshold,
)
from src.train import augment_minority_training_data, logistic_class_weight_options
from src.data_loader import (
    MAX_SAMPLE_SIZE,
    DatasetLoadError,
    LoaderConfig,
    load_sample,
)


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "step": [1, 2, 3, 4],
            "type": ["PAYMENT", "TRANSFER", "CASH_OUT", "PAYMENT"],
            "amount": [10.0, 20.0, 30.0, 40.0],
            "isFraud": [0, 1, 0, 0],
            "isFlaggedFraud": [0, 0, 0, 0],
        }
    )


def test_schema_validation_rejects_missing_and_malformed_target() -> None:
    with pytest.raises(DatasetAnalysisError, match="isFraud.*missing"):
        validate_target(pd.DataFrame({"amount": [1.0]}))
    with pytest.raises(DatasetAnalysisError, match="binary"):
        validate_target(pd.DataFrame({"isFraud": [0, 2]}))


def test_missing_value_report(tmp_path: Path) -> None:
    frame = sample_frame()
    frame.loc[0, "amount"] = None

    reports = analyze_frame(frame, tmp_path)

    amount_row = reports["missing_values"].set_index("column").loc["amount"]
    assert amount_row["missing_count"] == 1
    assert amount_row["missing_percent"] == pytest.approx(25.0)
    assert (tmp_path / "missing_values.csv").exists()


def test_target_class_distribution_and_fraud_percentage(tmp_path: Path) -> None:
    reports = analyze_frame(sample_frame(), tmp_path)

    distribution = reports["class_distribution"].set_index("class_value")
    assert distribution.loc[0, "count"] == 3
    assert distribution.loc[1, "count"] == 1
    assert distribution.loc[1, "percent"] == pytest.approx(25.0)


def test_evaluation_reports_prevalence_baseline_and_pr_auc_lift() -> None:
    metrics = calculate_metrics(
        [0, 0, 0, 1, 1, 1],
        [0.1, 0.2, 0.3, 0.4, 0.6, 0.8],
        threshold=0.5,
    )
    assert metrics["fraud_prevalence_baseline_pr_auc"] == pytest.approx(0.5)
    assert metrics["pr_auc_lift_over_prevalence"] >= 1.0
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["balanced_accuracy"] <= 1
    assert -1 <= metrics["matthews_correlation"] <= 1


def test_validation_threshold_search_scales_to_many_unique_scores() -> None:
    labels = [0, 1] * 50_000
    probabilities = [value / 100_000 for value in range(100_000)]
    threshold, score = select_f1_threshold(labels, probabilities)
    assert 0 <= threshold <= 1
    assert 0 <= score <= 1


def test_precision_threshold_honors_validation_recall_floor() -> None:
    labels = [0, 0, 0, 0, 1, 1]
    probabilities = [0.1, 0.2, 0.3, 0.4, 0.8, 0.9]

    threshold, precision, recall = select_precision_threshold(
        labels,
        probabilities,
        minimum_recall=0.5,
    )

    assert 0 <= threshold <= 1
    assert precision >= 0.5
    assert recall >= 0.5


def test_balanced_accuracy_threshold_reports_balanced_metric() -> None:
    labels = [0, 0, 0, 0, 1, 1]
    probabilities = [0.1, 0.2, 0.3, 0.4, 0.8, 0.9]

    threshold, balanced_accuracy = select_balanced_accuracy_threshold(
        labels,
        probabilities,
    )

    assert 0 <= threshold <= 1
    assert 0 <= balanced_accuracy <= 1


def test_logistic_class_weight_options_compare_imbalance_levels() -> None:
    options = logistic_class_weight_options(pd.Series([0] * 100 + [1]))

    assert [name for name, _ in options] == [
        "unweighted baseline",
        "sqrt inverse-frequency weighting",
        "balanced inverse-frequency weighting",
    ]
    assert options[0][1] is None
    assert options[1][1] == {0: 1.0, 1: 10.0}
    assert options[2][1] == {0: 1.0, 1: 100.0}


def test_fraud_augmentation_is_deterministic_and_training_only() -> None:
    features = pd.DataFrame(
        {
            "step": [1, 2, 3, 4],
            "type": ["PAYMENT", "TRANSFER", "PAYMENT", "CASH_OUT"],
            "amount": [10.0, 20.0, 30.0, 40.0],
            "oldbalanceOrg": [0.0, 100.0, 200.0, 300.0],
            "oldbalanceDest": [50.0, 60.0, 70.0, 80.0],
        }
    )
    labels = pd.Series([0, 0, 0, 1], name="isFraud")

    augmented_x, augmented_y, generated = augment_minority_training_data(
        features,
        labels,
        maximum_negative_to_positive_ratio=1,
    )
    repeated_x, repeated_y, repeated_generated = augment_minority_training_data(
        features,
        labels,
        maximum_negative_to_positive_ratio=1,
    )

    assert generated == 2
    assert len(augmented_x) == len(features) + generated
    assert int(augmented_y.sum()) == 3
    assert (augmented_y == 0).sum() == 3
    assert augmented_x.iloc[-generated:]["type"].tolist() == ["CASH_OUT"] * generated
    assert (augmented_x.iloc[-generated:]["amount"] > 0).all()
    assert (augmented_x.iloc[-generated:]["oldbalanceOrg"] >= 0).all()
    pd.testing.assert_frame_equal(augmented_x, repeated_x)
    pd.testing.assert_series_equal(augmented_y, repeated_y)
    assert generated == repeated_generated


def test_empty_dataset_is_rejected() -> None:
    with pytest.raises(DatasetAnalysisError, match="empty"):
        validate_target(pd.DataFrame(columns=["isFraud"]))


def test_sample_size_validation_and_bounded_stream(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="sample_size"):
        LoaderConfig(sample_size=0, output_path=tmp_path / "never.parquet")
    with pytest.raises(ValueError, match="sample_size"):
        LoaderConfig(sample_size=MAX_SAMPLE_SIZE + 1, output_path=tmp_path / "never.parquet")
    with pytest.raises(ValueError, match="start_offset"):
        LoaderConfig(start_offset=-1, output_path=tmp_path / "never.parquet")

    consumed: list[int] = []

    def rows():
        for value in range(10):
            consumed.append(value)
            yield {"amount": float(value), "isFraud": value % 2}

    def fake_loader(_dataset_id: str, *, streaming: bool):
        assert streaming is True
        return {"train": rows()}

    frame = load_sample(
        LoaderConfig(sample_size=3, output_path=tmp_path / "sample.parquet"),
        dataset_loader=fake_loader,
    )

    assert len(frame) == 3
    assert consumed == [0, 1, 2, 3]
    manifest = json.loads((tmp_path / "sample.parquet.manifest.json").read_text())
    assert manifest["sampling_strategy"] == "stream order"
    assert manifest["rows_saved"] == 3


def test_sample_balances_rows_across_source_shards(tmp_path: Path) -> None:
    class ShardedSplit:
        n_shards = 3

        def shard(self, *, num_shards: int, index: int):
            assert num_shards == 3
            return iter(
                {"amount": index * 10 + value, "isFraud": 0}
                for value in range(4)
            )

    def fake_loader(_dataset_id: str, *, streaming: bool):
        assert streaming is True
        return {"train": ShardedSplit()}

    frame = load_sample(
        LoaderConfig(sample_size=7, output_path=tmp_path / "sharded.parquet"),
        dataset_loader=fake_loader,
    )

    assert frame["amount"].tolist() == [0, 10, 20, 1, 11, 21, 2]
    manifest = json.loads(
        (tmp_path / "sharded.parquet.manifest.json").read_text()
    )
    assert manifest["source_shard_count"] == 3
    assert manifest["sampling_strategy"] == "round-robin across source shards"


def test_sharded_sample_can_skip_existing_source_rows(tmp_path: Path) -> None:
    class ShardedSplit:
        n_shards = 2

        def shard(self, *, num_shards: int, index: int):
            assert num_shards == 2
            return iter(
                {"amount": index * 10 + value, "isFraud": 0}
                for value in range(6)
            )

    def fake_loader(_dataset_id: str, *, streaming: bool):
        assert streaming is True
        return {"train": ShardedSplit()}

    frame = load_sample(
        LoaderConfig(
            sample_size=5,
            start_offset=2,
            output_path=tmp_path / "offset.parquet",
        ),
        dataset_loader=fake_loader,
    )

    assert frame["amount"].tolist() == [2, 12, 3, 13, 4]
    manifest = json.loads((tmp_path / "offset.parquet.manifest.json").read_text())
    assert manifest["start_offset_per_shard"] == 2


def test_short_stream_does_not_save_partial_sample(tmp_path: Path) -> None:
    output = tmp_path / "incomplete.parquet"

    def fake_loader(_dataset_id: str, *, streaming: bool):
        return {"train": iter([{"isFraud": 0}, {"isFraud": 1}])}

    with pytest.raises(DatasetLoadError, match="ended after 2 rows"):
        load_sample(
            LoaderConfig(sample_size=3, output_path=output),
            dataset_loader=fake_loader,
        )
    assert not output.exists()


def test_parquet_sample_can_be_saved_and_loaded(tmp_path: Path) -> None:
    output = tmp_path / "raw" / "fraud_sample.parquet"

    def fake_loader(_dataset_id: str, *, streaming: bool):
        return {"train": iter(sample_frame().to_dict(orient="records"))}

    saved = load_sample(
        LoaderConfig(sample_size=4, output_path=output),
        dataset_loader=fake_loader,
    )
    loaded = pd.read_parquet(output)

    pd.testing.assert_frame_equal(saved, loaded)

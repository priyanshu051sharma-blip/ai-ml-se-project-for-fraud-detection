"""Stream a bounded sample of the Hugging Face fraud dataset to Parquet."""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

DATASET_ID = "CiferAI/Cifer-Fraud-Detection-Dataset-AF"
DEFAULT_SAMPLE_SIZE = 100_000
MAX_SAMPLE_SIZE = 2_000_000
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "raw" / "fraud_sample.parquet"
LOGGER = logging.getLogger(__name__)
_REMOTE_ERRORS: tuple[type[BaseException], ...] = (
    OSError,
    TimeoutError,
    ConnectionError,
)

try:
    from requests.exceptions import RequestException
except ImportError:
    pass
else:
    _REMOTE_ERRORS += (RequestException,)

try:
    from huggingface_hub.errors import (
        HfHubHTTPError,
        LocalEntryNotFoundError,
        OfflineModeIsEnabled,
    )
except ImportError:
    pass
else:
    _REMOTE_ERRORS += (
        HfHubHTTPError,
        LocalEntryNotFoundError,
        OfflineModeIsEnabled,
    )


class DatasetLoadError(RuntimeError):
    """Raised when a complete, usable dataset sample cannot be produced."""


@dataclass(frozen=True)
class LoaderConfig:
    sample_size: int = DEFAULT_SAMPLE_SIZE
    split: str | None = None
    output_path: Path = DEFAULT_OUTPUT
    start_offset: int = 0

    def __post_init__(self) -> None:
        if not 1 <= self.sample_size <= MAX_SAMPLE_SIZE:
            raise ValueError(
                f"sample_size must be between 1 and {MAX_SAMPLE_SIZE:,}; "
                f"received {self.sample_size!r}."
            )
        if (
            not isinstance(self.start_offset, int)
            or isinstance(self.start_offset, bool)
            or self.start_offset < 0
        ):
            raise ValueError(
                f"start_offset must be non-negative; received {self.start_offset!r}."
            )


def _load_dataset_function() -> Callable[..., Any]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise DatasetLoadError(
            "The 'datasets' package is required. Install project dependencies "
            "with `python -m pip install -r requirements.txt`."
        ) from exc
    return load_dataset


def _select_split(dataset: Any, requested_split: str | None) -> tuple[str, Any]:
    if hasattr(dataset, "keys"):
        available_splits = list(dataset.keys())
        if not available_splits:
            raise DatasetLoadError("The dataset contains no available splits.")
        if requested_split is not None:
            if requested_split not in dataset:
                raise DatasetLoadError(
                    f"Split {requested_split!r} is unavailable. "
                    f"Available splits: {available_splits}."
                )
            return requested_split, dataset[requested_split]
        selected = "train" if "train" in dataset else sorted(available_splits)[0]
        return selected, dataset[selected]
    if requested_split not in (None, "train"):
        raise DatasetLoadError(
            f"The dataset loader returned a single split; requested "
            f"{requested_split!r} cannot be selected."
        )
    return "train", dataset


def _write_parquet(frame: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{output_path.stem}.",
            suffix=".parquet",
            dir=output_path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        frame.to_parquet(temporary_path, index=False)
        os.replace(temporary_path, output_path)
    except ImportError as exc:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise DatasetLoadError(
            "A Parquet engine is required. Install project dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from exc
    except (OSError, ValueError) as exc:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise DatasetLoadError(
            f"Could not save the dataset sample to {output_path}: {exc}"
        ) from exc


def _sample_rows(
    split: Any, sample_size: int, start_offset: int
) -> tuple[list[dict], int | None, str]:
    shard_count = getattr(split, "n_shards", None)
    shard_method = getattr(split, "shard", None)
    if isinstance(shard_count, int) and not isinstance(shard_count, bool) and shard_count > 1 and callable(shard_method):
        shard_streams = [
            iter(
                itertools.islice(
                    shard_method(num_shards=shard_count, index=index),
                    start_offset,
                    None,
                )
            )
            for index in range(shard_count)
        ]
        sentinel = object()
        rows = list(
            itertools.islice(
                (
                    row
                    for group in itertools.zip_longest(
                        *shard_streams, fillvalue=sentinel
                    )
                    for row in group
                    if row is not sentinel
                ),
                sample_size + 1,
            )
        )
        return rows, shard_count, "round-robin across source shards"

    return (
        list(
            itertools.islice(
                iter(split), start_offset, start_offset + sample_size + 1
            )
        ),
        shard_count,
        "stream order",
    )


def load_sample(
    config: LoaderConfig,
    *,
    dataset_loader: Callable[..., Any] | None = None,
) -> pd.DataFrame:
    """Load exactly ``config.sample_size`` rows without materializing a full split."""
    loader = dataset_loader or _load_dataset_function()
    try:
        streamed_dataset = loader(DATASET_ID, streaming=True)
    except _REMOTE_ERRORS as exc:
        raise DatasetLoadError(
            f"Could not reach Hugging Face while loading {DATASET_ID}: {exc}"
        ) from exc

    available_splits = (
        list(streamed_dataset.keys())
        if hasattr(streamed_dataset, "keys")
        else ["train"]
    )
    split_name, split = _select_split(streamed_dataset, config.split)
    try:
        rows, source_shard_count, sampling_strategy = _sample_rows(
            split, config.sample_size, config.start_offset
        )
    except _REMOTE_ERRORS as exc:
        raise DatasetLoadError(
            f"Network error while streaming split {split_name!r}: {exc}"
        ) from exc

    if len(rows) < config.sample_size:
        raise DatasetLoadError(
            f"Split {split_name!r} ended after {len(rows):,} rows; "
            f"{config.sample_size:,} were requested. No sample was saved."
        )
    frame = pd.DataFrame(rows[: config.sample_size])
    if frame.empty or len(frame) != config.sample_size:
        raise DatasetLoadError(
            f"The streamed sample was incomplete ({len(frame):,}/"
            f"{config.sample_size:,} rows). No sample was saved."
        )

    _write_parquet(frame, config.output_path)
    manifest = {
        "dataset": DATASET_ID,
        "split": split_name,
        "rows_saved": len(frame),
        "fraud_count": (
            int(frame["isFraud"].sum()) if "isFraud" in frame.columns else None
        ),
        "source_shard_count": source_shard_count,
        "sampling_strategy": sampling_strategy,
        "start_offset_per_shard": (
            config.start_offset
            if source_shard_count and source_shard_count > 1
            else None
        ),
        "start_offset": (
            config.start_offset
            if not source_shard_count or source_shard_count <= 1
            else None
        ),
        "sampled_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = Path(f"{config.output_path}.manifest.json")
    temporary_manifest_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{manifest_path.name}.",
            suffix=".tmp",
            dir=manifest_path.parent,
            delete=False,
        ) as temporary_file:
            temporary_manifest_path = Path(temporary_file.name)
            json.dump(manifest, temporary_file, indent=2)
        os.replace(temporary_manifest_path, manifest_path)
    except OSError as exc:
        if temporary_manifest_path is not None:
            temporary_manifest_path.unlink(missing_ok=True)
        raise DatasetLoadError(
            f"Could not save sample provenance to {manifest_path}: {exc}"
        ) from exc
    LOGGER.info(
        "Saved %s rows from split %r using %s to %s",
        f"{len(frame):,}",
        split_name,
        sampling_strategy,
        config.output_path,
    )
    print(f"Dataset: {DATASET_ID}")
    print(f"Available splits: {available_splits}")
    print(f"Split: {split_name}")
    print(f"Sampling strategy: {sampling_strategy}")
    if config.start_offset:
        offset_label = (
            "rows per source shard"
            if source_shard_count and source_shard_count > 1
            else "rows in stream order"
        )
        print(f"Start offset: {config.start_offset:,} {offset_label}")
    print(f"Rows saved: {len(frame):,}")
    print(f"Columns: {list(frame.columns)}")
    print("Data types:")
    print(frame.dtypes.to_string())
    if "isFraud" in frame.columns:
        print("isFraud distribution:")
        print(frame["isFraud"].value_counts(dropna=False).sort_index().to_string())
    else:
        LOGGER.warning(
            "The streamed split has no 'isFraud' column; analysis will reject it."
        )
    return frame


def _parse_args() -> LoaderConfig:
    parser = argparse.ArgumentParser(
        description="Stream a bounded sample from the Hugging Face fraud dataset."
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=int(os.getenv("FRAUD_SAMPLE_SIZE", DEFAULT_SAMPLE_SIZE)),
        help=f"Rows to save (1-{MAX_SAMPLE_SIZE:,}; default: {DEFAULT_SAMPLE_SIZE:,}).",
    )
    parser.add_argument(
        "--split",
        default=os.getenv("FRAUD_DATASET_SPLIT"),
        help="Dataset split; defaults to train, or the first available split.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Parquet output path (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--start-offset",
        type=int,
        default=int(os.getenv("FRAUD_DATASET_START_OFFSET", "0")),
        help="Rows to skip per source shard (or in stream order for an unsharded dataset).",
    )
    args = parser.parse_args()
    return LoaderConfig(
        sample_size=args.sample_size,
        split=args.split,
        output_path=args.output,
        start_offset=args.start_offset,
    )


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        load_sample(_parse_args())
    except (DatasetLoadError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

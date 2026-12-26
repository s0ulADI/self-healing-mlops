"""Load, validate and split the fraud dataset, and save the splits as the baseline."""

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)

FEATURE_COLUMNS: list[str] = ["Time", *(f"V{i}" for i in range(1, 29)), "Amount"]
TARGET_COLUMN: str = "Class"
ALL_COLUMNS: list[str] = [*FEATURE_COLUMNS, TARGET_COLUMN]

DataSource = Literal["creditcard_csv", "synthetic"]


@dataclass(frozen=True)
class PreparedData:
    """The splits (features + target) and where the rows came from.

    The replay split is never trained or tested on; the simulator sends it as live traffic.
    """

    train: pd.DataFrame
    test: pd.DataFrame
    replay: pd.DataFrame
    source: DataSource


def generate_synthetic_data(settings: Settings) -> pd.DataFrame:
    """Generate a reproducible, imbalanced dataset with the creditcard.csv schema."""
    rng = np.random.default_rng(settings.RANDOM_SEED)
    n_rows = settings.SYNTHETIC_N_ROWS
    n_fraud = round(n_rows * settings.SYNTHETIC_FRAUD_RATE)

    target = np.zeros(n_rows, dtype=np.int64)
    target[rng.choice(n_rows, size=n_fraud, replace=False)] = 1

    data: dict[str, np.ndarray] = {
        column: rng.standard_normal(n_rows) for column in FEATURE_COLUMNS if column.startswith("V")
    }
    for column, shift in settings.SYNTHETIC_FRAUD_SHIFTS.items():
        data[column] = data[column] + shift * target
    data["Time"] = np.sort(rng.uniform(0, settings.SYNTHETIC_TIME_WINDOW_SECONDS, n_rows))
    data["Amount"] = rng.lognormal(
        settings.SYNTHETIC_AMOUNT_LOG_MEAN, settings.SYNTHETIC_AMOUNT_LOG_SIGMA, n_rows
    ).round(2)
    data[TARGET_COLUMN] = target

    return pd.DataFrame(data)[ALL_COLUMNS]


def validate_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` with exactly the expected columns, in order.

    Raises:
        ValueError: If columns are missing or unexpected, values are missing, or the
            target is not binary.
    """
    missing = [column for column in ALL_COLUMNS if column not in df.columns]
    unexpected = [column for column in df.columns if column not in ALL_COLUMNS]
    if missing or unexpected:
        raise ValueError(f"Schema mismatch: missing={missing}, unexpected={unexpected}")

    ordered = df[ALL_COLUMNS]
    null_columns = ordered.columns[ordered.isna().any()].tolist()
    if null_columns:
        raise ValueError(f"Missing values in columns: {null_columns}")
    if set(ordered[TARGET_COLUMN].unique()) != {0, 1}:
        raise ValueError(f"{TARGET_COLUMN} must contain both classes, 0 and 1, and nothing else")
    return ordered


def load_data(settings: Settings) -> tuple[pd.DataFrame, DataSource]:
    """Load creditcard.csv, or generate synthetic data if the file does not exist.

    Duplicate rows are dropped, so that no row can end up in more than one split.
    """
    source: DataSource
    if settings.RAW_DATA_PATH.exists():
        logger.info("Loading raw data from %s", settings.RAW_DATA_PATH)
        df, source = pd.read_csv(settings.RAW_DATA_PATH), "creditcard_csv"
    else:
        logger.warning("%s not found; generating synthetic data", settings.RAW_DATA_PATH)
        df, source = generate_synthetic_data(settings), "synthetic"
    unique = validate_schema(df).drop_duplicates(ignore_index=True)
    if len(unique) < len(df):
        logger.info("Dropped %d duplicate rows", len(df) - len(unique))
    return unique, source


def split_data(
    df: pd.DataFrame, settings: Settings
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into train, test and replay sets with the same fraud rate."""
    held_out = settings.TEST_SIZE + settings.REPLAY_SIZE
    train, rest = train_test_split(
        df, test_size=held_out, random_state=settings.RANDOM_SEED, stratify=df[TARGET_COLUMN]
    )
    test, replay = train_test_split(
        rest,
        test_size=settings.REPLAY_SIZE / held_out,
        random_state=settings.RANDOM_SEED,
        stratify=rest[TARGET_COLUMN],
    )
    return (
        train.reset_index(drop=True),
        test.reset_index(drop=True),
        replay.reset_index(drop=True),
    )


def write_parquet(data: pd.DataFrame, path: Path) -> None:
    """Save through a temporary file, so that no reader or crash is left with a partial one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    data.to_parquet(temporary, index=False)
    temporary.replace(path)


def copy_file(source: Path, target: Path) -> None:
    """Copy through a temporary file, so that the target is never partial."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(target)


def back_up_data(settings: Settings) -> None:
    """Copy the reference and training history, for a rollback of the next promotion."""
    if settings.TRAINING_HISTORY_PATH.exists():
        copy_file(settings.TRAINING_HISTORY_PATH, settings.PREVIOUS_TRAINING_HISTORY_PATH)
    else:
        settings.PREVIOUS_TRAINING_HISTORY_PATH.unlink(missing_ok=True)
    copy_file(settings.REFERENCE_DATA_PATH, settings.PREVIOUS_REFERENCE_DATA_PATH)


def remove_backups(settings: Settings) -> None:
    """Delete the copies made by back_up_data, if there are any."""
    settings.PREVIOUS_REFERENCE_DATA_PATH.unlink(missing_ok=True)
    settings.PREVIOUS_TRAINING_HISTORY_PATH.unlink(missing_ok=True)


def prepare_data(settings: Settings | None = None) -> PreparedData:
    """Load and split the data, and save the splits as a fresh baseline.

    The training split becomes the drift reference. The training history and backups of
    earlier retraining runs are deleted.
    """
    settings = settings or get_settings()
    settings.ensure_directories()

    df, source = load_data(settings)
    train, test, replay = split_data(df, settings)

    # Written last: without it, bootstrap treats the baseline as incomplete.
    settings.BASELINE_SOURCE_PATH.unlink(missing_ok=True)
    remove_backups(settings)
    write_parquet(train, settings.REFERENCE_DATA_PATH)
    write_parquet(test, settings.TEST_DATA_PATH)
    write_parquet(replay, settings.REPLAY_DATA_PATH)
    settings.TRAINING_HISTORY_PATH.unlink(missing_ok=True)
    settings.BASELINE_SOURCE_PATH.write_text(source, encoding="utf-8")
    logger.info(
        "Saved a %s baseline: %d train, %d test and %d replay rows",
        source,
        len(train),
        len(test),
        len(replay),
    )
    return PreparedData(train=train, test=test, replay=replay, source=source)


def baseline_is_current(settings: Settings) -> bool:
    """Return whether the baseline is complete and uses the real data if it is available.

    Without creditcard.csv, a baseline made from it earlier stays valid.
    """
    paths = (settings.REFERENCE_DATA_PATH, settings.TEST_DATA_PATH, settings.REPLAY_DATA_PATH)
    if not all(path.exists() for path in (*paths, settings.BASELINE_SOURCE_PATH)):
        return False
    source = settings.BASELINE_SOURCE_PATH.read_text(encoding="utf-8")
    return source == "creditcard_csv" or not settings.RAW_DATA_PATH.exists()

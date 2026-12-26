"""Load, validate and split the fraud dataset, and save the drift reference data."""

import logging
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
    """Train and test splits (features + target) and where the rows came from."""

    train: pd.DataFrame
    test: pd.DataFrame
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
    """Load creditcard.csv, or generate synthetic data if the file does not exist."""
    source: DataSource
    if settings.RAW_DATA_PATH.exists():
        logger.info("Loading raw data from %s", settings.RAW_DATA_PATH)
        df, source = pd.read_csv(settings.RAW_DATA_PATH), "creditcard_csv"
    else:
        logger.warning("%s not found; generating synthetic data", settings.RAW_DATA_PATH)
        df, source = generate_synthetic_data(settings), "synthetic"
    return validate_schema(df), source


def split_data(df: pd.DataFrame, settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into train and test sets with the same fraud rate."""
    train, test = train_test_split(
        df,
        test_size=settings.TEST_SIZE,
        random_state=settings.RANDOM_SEED,
        stratify=df[TARGET_COLUMN],
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def write_parquet(data: pd.DataFrame, path: Path) -> None:
    """Save through a temporary file, so that no reader or crash is left with a partial one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    data.to_parquet(temporary, index=False)
    temporary.replace(path)


def prepare_data(settings: Settings | None = None) -> PreparedData:
    """Load and split the data, and save the training split as the drift reference.

    Deletes the training history of earlier retraining runs: this is a fresh baseline.
    """
    settings = settings or get_settings()
    settings.ensure_directories()

    df, source = load_data(settings)
    train, test = split_data(df, settings)

    write_parquet(train, settings.REFERENCE_DATA_PATH)
    settings.TRAINING_HISTORY_PATH.unlink(missing_ok=True)
    logger.info("Saved %d reference rows to %s", len(train), settings.REFERENCE_DATA_PATH)
    return PreparedData(train=train, test=test, source=source)

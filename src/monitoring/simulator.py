"""Send simulated normal or drifted traffic to the prediction API.

Run with ``python -m src.monitoring.simulator --mode normal|drifted``.
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import roc_auc_score

from src.api.schemas import NON_NEGATIVE_FEATURES
from src.config import Settings, get_settings
from src.data.preprocess import (
    ALL_COLUMNS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    generate_synthetic_data,
    validate_schema,
    write_parquet,
)

logger = logging.getLogger(__name__)

Mode = Literal["normal", "drifted"]


class SimulationError(RuntimeError):
    """The simulated traffic could not be sent."""


@dataclass(frozen=True)
class SimulationResult:
    """What was sent, and how much of the fraud the served model caught."""

    sent: int
    accepted: int
    fraud_rows: int
    fraud_caught: int
    labeled_batch_path: Path


def load_source_rows(settings: Settings) -> pd.DataFrame:
    """Load the replay split, or generate synthetic rows if there is no baseline yet.

    No model is trained or tested on the replay split before the simulator sends it. Unlike
    the reference, it does not change after a promotion.
    """
    if settings.REPLAY_DATA_PATH.exists():
        return validate_schema(pd.read_parquet(settings.REPLAY_DATA_PATH))
    logger.warning("%s not found; using synthetic data", settings.REPLAY_DATA_PATH)
    return validate_schema(generate_synthetic_data(settings))


def sample_rows(rows: pd.DataFrame, n_samples: int, rng: np.random.Generator) -> pd.DataFrame:
    """Sample without repeats, which could put copies of a row in both training and holdout."""
    if n_samples > len(rows):
        raise SimulationError(f"Cannot send {n_samples} rows; only {len(rows)} are available")
    return rows.sample(n_samples, random_state=rng).reset_index(drop=True)


def find_new_fraud_columns(source: pd.DataFrame, settings: Settings) -> list[str]:
    """Return the V columns that separate known fraud from legitimate rows the least.

    A model trained on known fraud has little reason to look at them. Columns with a
    covariate shift are left out.
    """
    strength = {
        column: abs(roc_auc_score(source[TARGET_COLUMN], source[column]) - 0.5)
        for column in FEATURE_COLUMNS
        if column.startswith("V") and column not in settings.SIMULATOR_DRIFT_COLUMNS
    }
    return sorted(strength, key=strength.__getitem__)[: settings.SIMULATOR_DRIFT_FRAUD_COLUMNS]


def sample_drifted(
    source: pd.DataFrame, n_samples: int, settings: Settings, rng: np.random.Generator
) -> pd.DataFrame:
    """Sample legitimate rows, shift some columns, and turn some rows into a new fraud pattern."""
    drifted = sample_rows(source[source[TARGET_COLUMN] == 0], n_samples, rng)
    for column in settings.SIMULATOR_DRIFT_COLUMNS:
        mean, std = source[column].mean(), source[column].std()
        drifted[column] = (
            mean
            + (drifted[column] - mean) * settings.SIMULATOR_DRIFT_SCALE
            + settings.SIMULATOR_DRIFT_SHIFT * std
        )

    # The rows are in random order, so the first ones are as good as any.
    n_fraud = max(1, round(n_samples * settings.SIMULATOR_DRIFT_FRAUD_RATE))
    is_fraud = drifted.index < n_fraud
    drifted.loc[is_fraud, TARGET_COLUMN] = 1
    for column in find_new_fraud_columns(source, settings):
        drifted.loc[is_fraud, column] += settings.SIMULATOR_DRIFT_FRAUD_SHIFT * source[column].std()

    for column in NON_NEGATIVE_FEATURES:
        drifted[column] = drifted[column].clip(lower=0)
    return drifted[ALL_COLUMNS].sample(frac=1, random_state=rng).reset_index(drop=True)


def build_batch(
    mode: Mode, n_samples: int, settings: Settings, seed: int | None = None
) -> pd.DataFrame:
    """Build a labeled batch. Without a seed, every call gives different rows."""
    rng = np.random.default_rng(seed)
    source = load_source_rows(settings)
    if mode == "drifted":
        return sample_drifted(source, n_samples, settings, rng)
    return sample_rows(source, n_samples, rng)


def check_api(session: requests.Session, api_url: str, timeout: float) -> None:
    """Raise SimulationError unless the API is reachable and serving a model."""
    try:
        response = session.get(f"{api_url}/health", timeout=timeout)
        response.raise_for_status()
        status = response.json()["status"]
    except (requests.RequestException, ValueError, KeyError) as error:
        raise SimulationError(f"No healthy API at {api_url}: {error}") from error
    if status != "ok":
        raise SimulationError(f"The API at {api_url} is {status}: no model is loaded")


def send_batch(
    batch: pd.DataFrame, session: requests.Session, api_url: str, timeout: float
) -> pd.Series:
    """POST each row to /predict.

    Returns the predicted ``is_fraud`` of the accepted rows, indexed like ``batch``.
    """
    predictions: dict[int, bool] = {}
    for index, features in enumerate(batch[FEATURE_COLUMNS].to_dict(orient="records")):
        try:
            response = session.post(f"{api_url}/predict", json=features, timeout=timeout)
        except requests.RequestException as error:
            raise SimulationError(f"Lost the API after {index} rows: {error}") from error
        if response.ok:
            predictions[index] = bool(response.json()["is_fraud"])
        else:
            logger.warning("Row %d rejected with status %d", index, response.status_code)
    return pd.Series(predictions, dtype=bool)


def simulate(
    mode: Mode,
    n_samples: int,
    settings: Settings,
    api_url: str | None = None,
    clear_log: bool = False,
    seed: int | None = None,
    swap_labels: bool = False,
) -> SimulationResult:
    """Send a batch to the API and save the accepted rows with their labels.

    ``swap_labels`` saves fraud as legitimate and the reverse, to simulate a labeling bug.

    The prediction log is cleared only once the API is known to be up.
    """
    api_url = (api_url or settings.API_URL).rstrip("/")
    timeout = settings.API_TIMEOUT_SECONDS
    batch = build_batch(mode, n_samples, settings, seed)

    with requests.Session() as session:
        check_api(session, api_url, timeout)
        if clear_log:
            settings.PREDICTIONS_LOG_PATH.unlink(missing_ok=True)
            logger.info("Cleared %s", settings.PREDICTIONS_LOG_PATH)
        predictions = send_batch(batch, session, api_url, timeout)
    if predictions.empty:
        raise SimulationError("The API rejected every row")

    accepted = batch.loc[predictions.index]
    is_fraud = accepted[TARGET_COLUMN] == 1
    labeled = accepted.reset_index(drop=True)
    if swap_labels:
        logger.warning("Saving swapped labels")
        labeled[TARGET_COLUMN] = 1 - labeled[TARGET_COLUMN]
    write_parquet(labeled, settings.LABELED_BATCH_PATH)

    result = SimulationResult(
        sent=len(batch),
        accepted=len(accepted),
        fraud_rows=int(is_fraud.sum()),
        fraud_caught=int((predictions & is_fraud).sum()),
        labeled_batch_path=settings.LABELED_BATCH_PATH,
    )
    logger.info(
        "Sent %d %s rows, %d accepted; the model caught %d of %d frauds; labels saved to %s",
        result.sent,
        mode,
        result.accepted,
        result.fraud_caught,
        result.fraud_rows,
        result.labeled_batch_path,
    )
    return result


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line interface and return the exit status."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Send simulated traffic to the prediction API.")
    parser.add_argument("--mode", choices=get_args(Mode), default="normal")
    parser.add_argument("--n-samples", type=_positive_int, default=settings.SIMULATOR_N_SAMPLES)
    parser.add_argument("--api-url", default=settings.API_URL)
    parser.add_argument("--clear-log", action="store_true", help="delete the prediction log first")
    parser.add_argument("--seed", type=int, help="make the batch reproducible")
    parser.add_argument(
        "--swap-labels", action="store_true", help="save wrong labels, to demonstrate a rollback"
    )
    args = parser.parse_args(argv)
    try:
        simulate(
            args.mode,
            args.n_samples,
            settings,
            args.api_url,
            args.clear_log,
            args.seed,
            args.swap_labels,
        )
    except SimulationError as error:
        logger.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    sys.exit(main())

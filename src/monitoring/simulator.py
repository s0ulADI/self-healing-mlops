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

from src.api.schemas import NON_NEGATIVE_FEATURES
from src.config import Settings, get_settings
from src.data.preprocess import (
    ALL_COLUMNS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    generate_synthetic_data,
    validate_schema,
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
    """Load the labeled reference data, or generate synthetic rows if it does not exist."""
    if settings.REFERENCE_DATA_PATH.exists():
        return validate_schema(pd.read_parquet(settings.REFERENCE_DATA_PATH))
    logger.warning("%s not found; using synthetic data", settings.REFERENCE_DATA_PATH)
    return validate_schema(generate_synthetic_data(settings))


def add_noise(batch: pd.DataFrame, scale: float, rng: np.random.Generator) -> pd.DataFrame:
    """Return a copy with light Gaussian noise on the features.

    Noise on non-negative features is proportional to the value, which keeps skewed
    distributions such as Amount intact.
    """
    noisy = batch.copy()
    for column in FEATURE_COLUMNS:
        noise = rng.normal(0, scale, len(noisy))
        if column in NON_NEGATIVE_FEATURES:
            noisy[column] = (noisy[column] * (1 + noise)).clip(lower=0)
        else:
            noisy[column] = noisy[column] + noise * batch[column].std(ddof=0)
    return noisy


def sample_normal(
    source: pd.DataFrame, n_samples: int, settings: Settings, rng: np.random.Generator
) -> pd.DataFrame:
    """Sample labeled rows and add light noise."""
    batch = source.sample(n_samples, replace=n_samples > len(source), random_state=rng)
    return add_noise(batch.reset_index(drop=True), settings.SIMULATOR_NOISE_SCALE, rng)


def apply_drift(
    batch: pd.DataFrame, source: pd.DataFrame, settings: Settings, rng: np.random.Generator
) -> pd.DataFrame:
    """Return a copy with covariate shift and a changed fraud pattern.

    ``source`` provides the reference mean and standard deviation of each column, and the
    legitimate values that replace the known fraud signal.
    """
    drifted = batch.copy()
    for column in settings.SIMULATOR_DRIFT_COLUMNS:
        mean, std = source[column].mean(), source[column].std()
        drifted[column] = (
            mean
            + (drifted[column] - mean) * settings.SIMULATOR_DRIFT_SCALE
            + settings.SIMULATOR_DRIFT_SHIFT * std
        )

    is_fraud = drifted[TARGET_COLUMN] == 1
    legitimate = source[source[TARGET_COLUMN] == 0]
    for column in settings.SYNTHETIC_FRAUD_SHIFTS:
        drifted.loc[is_fraud, column] = rng.choice(legitimate[column], size=int(is_fraud.sum()))
    for column, shift in settings.SIMULATOR_DRIFT_FRAUD_SHIFTS.items():
        drifted.loc[is_fraud, column] += shift * source[column].std()

    for column in NON_NEGATIVE_FEATURES:
        drifted[column] = drifted[column].clip(lower=0)
    return drifted[ALL_COLUMNS]


def sample_drifted(
    source: pd.DataFrame, n_samples: int, settings: Settings, rng: np.random.Generator
) -> pd.DataFrame:
    """Sample rows at the drifted fraud rate, then add noise and drift."""
    n_fraud = max(1, round(n_samples * settings.SIMULATOR_DRIFT_FRAUD_RATE))
    parts = []
    for label, size in ((0, n_samples - n_fraud), (1, n_fraud)):
        rows = source[source[TARGET_COLUMN] == label]
        parts.append(rows.sample(size, replace=size > len(rows), random_state=rng))
    batch = pd.concat(parts).sample(frac=1, random_state=rng).reset_index(drop=True)
    noisy = add_noise(batch, settings.SIMULATOR_NOISE_SCALE, rng)
    return apply_drift(noisy, source, settings, rng)


def build_batch(
    mode: Mode, n_samples: int, settings: Settings, seed: int | None = None
) -> pd.DataFrame:
    """Build a labeled batch. Without a seed, every call gives different rows."""
    rng = np.random.default_rng(seed)
    source = load_source_rows(settings)
    sample = sample_drifted if mode == "drifted" else sample_normal
    return sample(source, n_samples, settings, rng)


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
) -> SimulationResult:
    """Send a batch to the API and save the accepted rows with their labels.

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
    settings.LABELED_BATCH_PATH.parent.mkdir(parents=True, exist_ok=True)
    accepted.reset_index(drop=True).to_parquet(settings.LABELED_BATCH_PATH, index=False)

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
    args = parser.parse_args(argv)
    try:
        simulate(args.mode, args.n_samples, settings, args.api_url, args.clear_log, args.seed)
    except SimulationError as error:
        logger.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    sys.exit(main())
